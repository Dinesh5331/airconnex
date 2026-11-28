"""
Train XGBoost to approximate the labelling rule in connection_rules.py.

The data is simulated, so the score measures how closely the model copies the
rule. It says nothing about accuracy on real flights.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from connection_rules import BASE_DIR, DATASET_PATH, FEATURES


PLOT_PATH = os.path.join(BASE_DIR, "xgb_feature_importance.png")


def main():
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURES]
    y = df["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("=== XGBoost (simulated data) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )
    print(importances.to_string())

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(importances.index[::-1], importances.values[::-1], color="#9b59b6")
    ax.set_xlabel("Relative gain")
    ax.set_title("Feature Importances - XGBoost")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {PLOT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
