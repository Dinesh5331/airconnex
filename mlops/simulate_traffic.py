"""
Send simulated requests to a running service, to exercise the A/B test.

    python -m mlops.simulate_traffic [base-url] [count]

Only point this at your own service.
"""

import json
import sys
import urllib.request

from generate_dataset import generate


def main():
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    rows = generate(rows_per_airport=max(1, count // 50 + 1), seed=2024)
    rows = rows.sample(count, random_state=1).to_dict("records")
    for number, row in enumerate(rows):
        body = {name: row[name] for name in (
            "airport", "arrival_terminal", "departure_terminal", "connection_time_min",
            "arrival_delay_min", "departure_hour", "day_of_week")}
        body["is_international"] = bool(row["is_international"])
        body["unit_id"] = f"sim-{number}"
        request = urllib.request.Request(
            f"{base}/predict", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()

    with urllib.request.urlopen(f"{base}/metrics", timeout=60) as response:
        print(response.read().decode())


if __name__ == "__main__":
    main()
