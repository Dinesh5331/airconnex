"""
Training pipeline: validate data, tune with cross-validation, test once,
apply the release gate and save champion and challenger models.

    python -m mlops.train
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import connection_rules as rules
from generate_dataset import generate
from mlops import evaluate
from mlops.features import build_pipeline


PARAMS_PATH = os.path.join(rules.BASE_DIR, "params.json")
MODEL_DIR = os.path.join(rules.BASE_DIR, "models")
REPORT_DIR = os.path.join(rules.BASE_DIR, "reports")


def load_params():
    with open(PARAMS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def validate_data(df):
    """Stop the run if the dataset is not what the pipeline expects."""
    needed = rules.FEATURES + ["time_margin_min", "risk_label"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df[needed].isna().any().any():
        raise ValueError("Dataset has missing values")
    if (df["time_margin_min"].map(rules.risk_label) != df["risk_label"]).any():
        raise ValueError("Labels disagree with the rule; regenerate the dataset")
    if set(df["risk_label"]) != {0, 1, 2}:
        raise ValueError("All three classes must be present")


def make_estimator(family, params, seed):
    if family == "logistic_regression":
        return LogisticRegression(max_iter=5000, random_state=seed, **params)  # L2 penalty
    if family == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    return XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss", random_state=seed,
        n_jobs=1, **params,
    )


def fit(family, params, strategy, X, y, seed):
    """Fit one pipeline. Imbalance handling only ever touches training rows."""
    weights = None
    if strategy == "class_weight":
        weights = compute_sample_weight("balanced", y)
    elif strategy == "oversample":
        rng = np.random.default_rng(seed)
        largest = y.value_counts().max()
        index = []
        for label in sorted(y.unique()):
            rows = y.index[y == label].to_numpy()
            index.extend(rows)
            index.extend(rng.choice(rows, largest - len(rows), replace=True))
        X, y = X.loc[index], y.loc[index]
    pipeline = build_pipeline(make_estimator(family, params, seed))
    return pipeline.fit(X, y, model__sample_weight=weights)


def cross_validate(family, params, strategy, X, y, config):
    folds = StratifiedKFold(config["cv_folds"], shuffle=True, random_state=config["seed"])
    scores = []
    for train_rows, valid_rows in folds.split(X, y):
        model = fit(family, params, strategy, X.iloc[train_rows], y.iloc[train_rows],
                    config["seed"])
        predicted = model.predict(X.iloc[valid_rows])
        scores.append(f1_score(y.iloc[valid_rows], predicted, average="macro"))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    config = load_params()
    df = pd.read_csv(rules.DATASET_PATH)
    validate_data(df)

    X, y = df[rules.FEATURES], df["risk_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["test_size"], random_state=config["seed"], stratify=y
    )

    # Everything is chosen from cross-validation on the training split only.
    tasks = [
        (family, params, strategy)
        for family, grid in config["grids"].items()
        for strategy in config["imbalance_strategies"]
        for params in ParameterGrid(grid)
    ]
    # Each combination is independent and seeded, so they can run in parallel.
    scores = Parallel(n_jobs=-1)(
        delayed(cross_validate)(family, params, strategy, X_train, y_train, config)
        for family, params, strategy in tasks
    )
    runs = [
        {"family": family, "imbalance": strategy, "params": params,
         "cv_macro_f1": mean, "cv_std": std}
        for (family, params, strategy), (mean, std) in zip(tasks, scores)
    ]
    print(f"tuned {len(runs)} combinations")

    best = {}
    for run in sorted(runs, key=lambda r: r["cv_macro_f1"], reverse=True):
        best.setdefault(run["family"], run)
    ranked = sorted(best.values(), key=lambda r: r["cv_macro_f1"], reverse=True)
    champion, challenger = ranked[0], ranked[1]

    models, results, predictions = {}, {}, {}
    for run in ranked:
        family = run["family"]
        models[family] = fit(family, run["params"], run["imbalance"], X_train, y_train,
                             config["seed"])
        predictions[family] = models[family].predict(X_test)
        results[family] = {**run, "test": evaluate.metrics(y_test, predictions[family])}

    # Fresh rows from another seed, never used for fitting or model selection,
    # to see how the models behave close to the 10 and 30 minute boundaries.
    stress = generate(rows_per_airport=400, seed=config["seed"] + 1)
    margin = stress["time_margin_min"]
    near = ((margin - rules.TIGHT_MARGIN).abs() <= 5) | ((margin - rules.SAFE_MARGIN).abs() <= 5)
    boundary = {"rows": len(stress), "near_boundary_rows": int(near.sum())}
    for family, model in models.items():
        correct = model.predict(stress[rules.FEATURES]) == stress["risk_label"].to_numpy()
        boundary[family] = {"accuracy": float(correct.mean()),
                            "near_boundary_accuracy": float(correct[near.to_numpy()].mean())}

    cases = evaluate.case_table()
    for role, run in (("champion", champion), ("challenger", challenger)):
        cases[role] = models[run["family"]].predict(cases[rules.FEATURES])

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_sha256": hashlib.sha256(
            df.to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest(),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "champion": champion["family"],
        "challenger": challenger["family"],
        "models": results,
        "ab_offline": evaluate.compare(
            y_test, predictions[champion["family"]], predictions[challenger["family"]],
            seed=config["seed"],
        ),
        "imbalance_comparison": {
            family: {
                strategy: max(r["cv_macro_f1"] for r in runs
                              if r["family"] == family and r["imbalance"] == strategy)
                for strategy in config["imbalance_strategies"]
            }
            for family in config["grids"]
        },
        "boundary_check": boundary,
        "cases": cases[["case", "margin", "expected", "champion", "challenger"]].to_dict("records"),
        "gate_passed": evaluate.passes_gate(results[champion["family"]]["test"], config["gate"]),
    }

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    pd.DataFrame(runs).sort_values("cv_macro_f1", ascending=False).to_csv(
        os.path.join(REPORT_DIR, "experiments.csv"), index=False
    )

    print(json.dumps({k: report[k] for k in
                      ("champion", "challenger", "imbalance_comparison", "ab_offline")}, indent=2))
    for family, result in results.items():
        test = result["test"]
        print(f"\n{family}: {result['imbalance']} {result['params']}")
        print(f"  cv macro F1 {result['cv_macro_f1']:.3f}  test macro F1 {test['macro_f1']:.3f}"
              f"  weighted {test['weighted_f1']:.3f}  accuracy {test['accuracy']:.3f}")
        for name, row in test["per_class"].items():
            print(f"    {name:5s} P {row['precision']:.3f} R {row['recall']:.3f} F1 {row['f1']:.3f}")
    print("\nboundary check:", json.dumps(boundary, indent=2))
    print()
    print(cases[["case", "margin", "expected", "champion", "challenger"]].to_string(index=False))

    if not report["gate_passed"]:
        print("\nGATE FAILED: models were not saved.")
        return 1

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(models[champion["family"]], os.path.join(MODEL_DIR, "champion.joblib"))
    joblib.dump(models[challenger["family"]], os.path.join(MODEL_DIR, "challenger.joblib"))
    with open(os.path.join(MODEL_DIR, "registry.json"), "w", encoding="utf-8") as handle:
        json.dump({"champion": champion["family"], "challenger": challenger["family"],
                   "created_utc": report["created_utc"],
                   "data_sha256": report["data_sha256"]}, handle, indent=2)
    print("\nGATE PASSED: champion and challenger saved to models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
