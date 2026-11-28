"""
Preprocessing shared by training and serving.

The engineered columns use knowledge of how the labelling rule is shaped (crowd
levels, peak hours, Friday-Sunday), so scores are higher than they would be on real data.
The margin and the per-step times are never used: they would give away the label.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from connection_rules import FEATURES, crowd_level, is_peak_hour


def engineer(raw):
    """Turn the raw request columns into model features."""
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if raw[FEATURES].isna().any().any():
        raise ValueError("Input contains missing values")

    hour = raw["departure_hour"]
    # Crowd levels are something an airport would publish, so the models get
    # them directly instead of inferring them from hour, weekday and hub.
    levels = {"low": 0, "medium": 1, "high": 2}
    flights = list(zip(hour, raw["day_of_week"], raw["is_major_airport"]))
    security = np.array([levels[crowd_level(h, d, m)] for h, d, m in flights])
    immigration = np.array(
        [levels[crowd_level(h, d, m, immigration=True)] for h, d, m in flights]
    )
    usable = raw["connection_time_min"] - raw["arrival_delay_min"]
    return pd.DataFrame(
        {
            "usable_window_min": usable,
            "slack_after_walk_min": usable - raw["walk_time_min"],
            "walk_time_min": raw["walk_time_min"],
            "is_international": raw["is_international"],
            "is_major_airport": raw["is_major_airport"],
            "security_crowd": security,
            "immigration_crowd": immigration * raw["is_international"].to_numpy(),
            "is_peak": hour.map(is_peak_hour).astype(int),
            "is_midday": ((hour > 10) & (hour < 17)).astype(int),
            "is_fri_to_sun": raw["day_of_week"].isin([4, 5, 6]).astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=raw.index,
    )


def build_pipeline(estimator):
    return Pipeline(
        [
            ("engineer", FunctionTransformer(engineer)),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )
