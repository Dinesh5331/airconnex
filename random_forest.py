"""
Train a Random Forest to approximate the labelling rule in connection_rules.py.

The data is simulated, so the score measures how closely the model copies the
rule. It says nothing about accuracy on real flights.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from connection_rules import BASE_DIR, DATASET_PATH, FEATURES


DEFAULT_PLOT_PATH = os.path.join(BASE_DIR, "rf_feature_importance.png")


def train_random_forest(data_path=DATASET_PATH, test_size=0.2, random_state=42):
    df = pd.read_csv(data_path)

    # time_margin_min is deliberately not a feature: the label is read off it.
    X = df[FEATURES]
    y = df["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "feature_importances": pd.Series(
            model.feature_importances_, index=FEATURES
        ).sort_values(ascending=False),
    }


def plot_feature_importances(importances, output_path=DEFAULT_PLOT_PATH):
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(importances.index[::-1], importances.values[::-1], color="#3498db")
    ax.set_xlabel("Mean Decrease in Impurity (Gini)")
    ax.set_title("Feature Importances - Random Forest")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {output_path}")
    plt.show()


def main():
    result = train_random_forest()

    print("=== Random Forest (simulated data) ===")
    print("Accuracy:", result["accuracy"])
    print(result["classification_report"])
    print(result["feature_importances"].to_string())

    plot_feature_importances(result["feature_importances"])


if __name__ == "__main__":
    main()
