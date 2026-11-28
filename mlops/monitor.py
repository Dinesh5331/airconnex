"""
Read the prediction log: live A/B result and input drift.

    python -m mlops.monitor [path-to-predictions.jsonl]
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import connection_rules as rules


MIN_PER_ARM = 200  # fewer requests than this and no winner is called
DRIFT_ALERT = 0.2  # common rule of thumb for the population stability index
DRIFT_COLUMNS = ["connection_time_min", "arrival_delay_min", "walk_time_min", "departure_hour"]


def psi(expected, actual, bins=10):
    """Population stability index of `actual` against the training values."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))[1:-1]
    share = lambda values: np.clip(
        np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        / len(values),
        1e-4, None,
    )
    e, a = share(expected), share(actual)
    return float(((a - e) * np.log(a / e)).sum())


def ab_result(log):
    log = log.assign(correct=log["model_label"] == log["rule_label"])
    arms = log.groupby("variant")["correct"].agg(["count", "sum", "mean"])
    result = {name: {"requests": int(r["count"]), "agreement_with_rule": float(r["mean"])}
              for name, r in arms.iterrows()}
    if len(arms) < 2 or arms["count"].min() < MIN_PER_ARM:
        result["decision"] = f"Not enough traffic: need {MIN_PER_ARM} requests per arm"
        return result

    a, b = arms.loc["champion"], arms.loc["challenger"]
    p_value = fisher_exact([[a["sum"], a["count"] - a["sum"]],
                            [b["sum"], b["count"] - b["sum"]]]).pvalue
    result["p_value"] = float(p_value)
    if p_value >= 0.05:
        result["decision"] = "No significant difference: keep the champion"
    elif b["mean"] > a["mean"]:
        result["decision"] = "Challenger is better: consider promoting it"
    else:
        result["decision"] = "Champion is better: keep it"
    return result


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "logs/predictions.jsonl"
    with open(path, encoding="utf-8") as handle:
        # Skip other lines, so a downloaded host log can be passed in as it is.
        log = pd.DataFrame(
            [json.loads(line[line.index('{"time"'):]) for line in handle if '{"time"' in line]
        )
    log = log[log["experiment"] == log["experiment"].iloc[-1]]

    print("A/B test")
    print(json.dumps(ab_result(log), indent=2))

    reference = pd.read_csv(rules.DATASET_PATH)
    print(f"\nInput drift over {len(log)} requests (PSI, alert above {DRIFT_ALERT})")
    if len(log) < MIN_PER_ARM:
        print("  Not enough traffic to judge drift")
        return
    for column in DRIFT_COLUMNS:
        value = psi(reference[column], log[column])
        print(f"  {column:22s} {value:.3f}{'  ALERT' if value > DRIFT_ALERT else ''}")


if __name__ == "__main__":
    main()
