"""
Prediction service with a live A/B test between two models.

Local:  python serve.py            (http://127.0.0.1:8000)
Cloud:  gunicorn serve:app

GET  /         web form
GET  /health   service and model status
GET  /metrics  live A/B results since the process started
POST /predict  JSON in, JSON out

"risk" is the exact rule from connection_rules.py. "model" is the estimate of
whichever model this caller was assigned to, and is what the A/B test measures.
"""

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from wsgiref.simple_server import make_server

import joblib
import pandas as pd

import connection_rules as rules
from mlops.train import MODEL_DIR, load_params
from predict import resolve_terminal_input


MAX_BODY_BYTES = 10_000
LOG_PATH = os.environ.get("PREDICTION_LOG", os.path.join(rules.BASE_DIR, "logs", "predictions.jsonl"))
PAGE_PATH = os.path.join(rules.BASE_DIR, "web", "index.html")

AB = load_params()["ab_test"]
GRAPHS = rules.load_terminal_graphs()
with open(os.path.join(MODEL_DIR, "registry.json"), encoding="utf-8") as handle:
    REGISTRY = json.load(handle)
# Only load model files produced by this project's own training run.
MODELS = {role: joblib.load(os.path.join(MODEL_DIR, f"{role}.joblib"))
          for role in ("champion", "challenger")}

STATS = {role: {"requests": 0, "matched_rule": 0} for role in MODELS}
LOCK = threading.Lock()


def assign_variant(unit_id, share=AB["challenger_share"], experiment=AB["experiment"]):
    """Same caller, same model: a stable hash decides the arm."""
    digest = hashlib.sha256(f"{experiment}:{unit_id}".encode()).hexdigest()
    return "challenger" if int(digest[:8], 16) / 0xFFFFFFFF < share else "champion"


def integer(payload, name, low, high):
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"'{name}' must be a whole number from {low} to {high}")
    return value


def predict_one(payload):
    if not isinstance(payload, dict):
        raise ValueError("Body must be a JSON object")
    airport = str(payload.get("airport", "")).strip().upper()
    if airport not in GRAPHS:
        raise ValueError("Unknown 'airport' code")
    graph = GRAPHS[airport]

    terminals = {}
    for name in ("arrival_terminal", "departure_terminal"):
        terminals[name] = resolve_terminal_input(str(payload.get(name, "")), sorted(graph))
        if not terminals[name]:
            raise ValueError(f"Unknown or ambiguous '{name}'. Options: {', '.join(sorted(graph))}")
    walk = rules.transfer_walk(graph, terminals["arrival_terminal"], terminals["departure_terminal"])
    if walk is None:
        raise ValueError("No route between these terminals in the distance table")

    international = payload.get("is_international")
    if not isinstance(international, bool):
        raise ValueError("'is_international' must be true or false")

    features = {
        "connection_time_min": integer(payload, "connection_time_min", 0, 1440),
        "arrival_delay_min": integer(payload, "arrival_delay_min", 0, 1440),
        "walk_time_min": walk[0],
        "is_international": int(international),
        "departure_hour": integer(payload, "departure_hour", 0, 23),
        "day_of_week": integer(payload, "day_of_week", 0, 6),
        "is_major_airport": int(airport in rules.MAJOR_AIRPORTS),
    }
    breakdown = rules.time_breakdown(
        walk[0], international, features["departure_hour"],
        features["day_of_week"], features["is_major_airport"],
    )
    margin = rules.time_margin(
        features["connection_time_min"], features["arrival_delay_min"], breakdown
    )
    truth = rules.risk_label(margin)

    request_id = str(uuid.uuid4())
    unit_id = str(payload.get("unit_id") or request_id)[:100]
    variant = assign_variant(unit_id)
    model = MODELS[variant]
    row = pd.DataFrame([features], columns=rules.FEATURES)
    probabilities = model.predict_proba(row)[0]
    estimate = int(model.classes_[probabilities.argmax()])

    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id,
        "experiment": AB["experiment"],
        "variant": variant,
        "family": REGISTRY[variant],
        "airport": airport,
        **features,
        "model_label": estimate,
        "rule_label": truth,
    }
    log(record, variant, estimate == truth)

    return {
        "request_id": request_id,
        "risk": rules.RISK_LABELS[truth],
        "possible": margin >= 0,
        "margin_min": margin,
        "breakdown_min": breakdown,
        "model": {
            "variant": variant,
            "family": REGISTRY[variant],
            "risk": rules.RISK_LABELS[estimate],
            "probabilities": {
                rules.RISK_LABELS[int(c)]: round(float(p), 4)
                for c, p in zip(model.classes_, probabilities)
            },
        },
    }


def log(record, variant, matched):
    line = json.dumps(record)
    with LOCK:
        STATS[variant]["requests"] += 1
        STATS[variant]["matched_rule"] += int(matched)
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    print(line, flush=True)  # cloud hosts keep stdout; their disks may be wiped


def respond(start_response, status, body, content_type="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    start_response(status, [
        ("Content-Type", content_type),
        ("Content-Length", str(len(data))),
        ("X-Content-Type-Options", "nosniff"),
    ])
    return [data]


def app(environ, start_response):
    method, path = environ["REQUEST_METHOD"], environ.get("PATH_INFO", "/")

    if method == "GET" and path == "/":
        with open(PAGE_PATH, "rb") as handle:
            return respond(start_response, "200 OK", handle.read(), "text/html; charset=utf-8")
    if method == "GET" and path == "/airports":
        return respond(start_response, "200 OK", {a: sorted(g) for a, g in sorted(GRAPHS.items())})
    if method == "GET" and path == "/health":
        return respond(start_response, "200 OK", {"status": "ok", "models": REGISTRY})
    if method == "GET" and path == "/metrics":
        with LOCK:
            snapshot = {k: dict(v) for k, v in STATS.items()}
        return respond(start_response, "200 OK", {"experiment": AB["experiment"], "arms": snapshot})

    if method == "POST" and path == "/predict":
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Body is empty or too large")
            payload = json.loads(environ["wsgi.input"].read(length))
            return respond(start_response, "200 OK", predict_one(payload))
        except ValueError as error:  # includes invalid JSON
            return respond(start_response, "400 Bad Request", {"error": str(error)})

    return respond(start_response, "404 Not Found", {"error": "Not found"})


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Serving on http://{host}:{port}")
    with make_server(host, port, app) as server:
        server.serve_forever()
