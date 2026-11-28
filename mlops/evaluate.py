"""Metrics, the offline A/B comparison, the release gate and the fixed cases."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

import connection_rules as rules


CLASSES = [0, 1, 2]


def metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            rules.RISK_LABELS[c]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(CLASSES)
        },
    }


def compare(y_true, pred_a, pred_b, seed=42, samples=2000):
    """
    Paired offline A/B test of two models on the same rows: an exact McNemar
    test on the disagreements and a bootstrap interval for macro F1 (B - A).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    only_a = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    only_b = int(((pred_b == y_true) & (pred_a != y_true)).sum())
    p_value = binomtest(only_b, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        rows = rng.integers(0, len(y_true), len(y_true))
        differences.append(
            f1_score(y_true[rows], pred_b[rows], average="macro", zero_division=0)
            - f1_score(y_true[rows], pred_a[rows], average="macro", zero_division=0)
        )
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "mcnemar_p_value": float(p_value),
        "macro_f1_diff_b_minus_a": float(
            f1_score(y_true, pred_b, average="macro") - f1_score(y_true, pred_a, average="macro")
        ),
        "macro_f1_diff_95ci": [float(low), float(high)],
    }


def passes_gate(result, gate):
    return (
        result["macro_f1"] >= gate["min_macro_f1"]
        and result["per_class"]["TIGHT"]["recall"] >= gate["min_tight_recall"]
    )


# Fixed demonstration cases: clear ones and ones close to a class boundary.
# Each is (name, airport, from, to, window, delay, international, hour, weekday).
CASES = [
    ("Clearly impossible", "DXB", "Terminal 1", "Terminal 2", 45, 0, 1, 12, 5),
    ("Long delay eats the window", "DXB", "Terminal 1", "Terminal 2", 180, 120, 1, 12, 5),
    ("Just short", "DXB", "Terminal 1", "Terminal 2", 100, 0, 1, 14, 5),
    ("Tight, low end", "DXB", "Terminal 1", "Terminal 2", 120, 0, 1, 14, 5),
    ("Tight, middle", "DXB", "Terminal 1", "Terminal 2", 128, 0, 1, 14, 5),
    ("Tight, high end", "DXB", "Terminal 1", "Terminal 2", 135, 0, 1, 14, 5),
    ("Just safe", "DXB", "Terminal 1", "Terminal 2", 140, 0, 1, 14, 5),
    ("Comfortably safe", "DXB", "Terminal 1", "Terminal 2", 220, 0, 1, 14, 5),
]


def case_table():
    """The raw model inputs and the rule's answer for every fixed case."""
    graphs = rules.load_terminal_graphs()
    rows = []
    for name, airport, start, end, window, delay, intl, hour, day in CASES:
        walk = rules.transfer_walk(graphs[airport], start, end)[0]
        major = int(airport in rules.MAJOR_AIRPORTS)
        margin = rules.time_margin(
            window, delay, rules.time_breakdown(walk, intl, hour, day, major)
        )
        rows.append(
            {
                "case": name,
                "connection_time_min": window,
                "arrival_delay_min": delay,
                "walk_time_min": walk,
                "is_international": intl,
                "departure_hour": hour,
                "day_of_week": day,
                "is_major_airport": major,
                "margin": margin,
                "expected": rules.risk_label(margin),
            }
        )
    return pd.DataFrame(rows)
