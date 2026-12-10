
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Configuration

SEED = 4266457447
META = ["id", "path", "label", "dataset"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_ROOT
    / "handcrafted_features"
    / "outputs"
    / "combined_features.csv"
)

CONFIG_PATH = Path(__file__).resolve().parent / "run_config.json"

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "independent_test_results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load data and finalized feature configuration

df = pd.read_csv(FEATURE_PATH)

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

feature_cols = config["feature_groups"]["All_handcrafted"]

assert len(feature_cols) == 162
assert set(META).issubset(df.columns)
assert set(feature_cols).issubset(df.columns)
assert not df[META].isna().any().any()
assert not df.duplicated(["dataset", "id"]).any()
assert np.isfinite(df[feature_cols].to_numpy()).all()

assert set(df["dataset"]) == {
    "NCT-CRC-HE-100K",
    "CRC-VAL-HE-7K"
}

# 3. Separate development and independent test datasets

dev = df[df["dataset"] == "NCT-CRC-HE-100K"].copy()

test = df[df["dataset"] == "CRC-VAL-HE-7K"].copy()

assert len(dev) == 100000
assert len(test) == 7180

assert dev["label"].nunique() == 9
assert set(dev["label"]) == set(test["label"])

X_dev = dev[feature_cols]
y_dev = dev["label"]

X_test = test[feature_cols]
y_test = test["label"]

print("Development samples:", len(dev))
print("Independent test samples:", len(test))
print("Number of features:", len(feature_cols))

# 4. Refit the selected Random Forest model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=SEED,
    n_jobs=4
)

print("Training Random Forest...")

model.fit(X_dev, y_dev)

print("Training completed.")

# 5. Independent test prediction

y_pred = model.predict(X_test)

# 6. Overall evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted"
)

print("\nIndependent Test Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

metrics = pd.DataFrame([{
    "model": "Random Forest",
    "dataset": "CRC-VAL-HE-7K",
    "n_features": len(feature_cols),
    "train_samples": len(dev),
    "test_samples": len(test),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}])

metrics.to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

# 7. Per-class evaluation

labels = sorted(y_dev.unique())

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

report_df.to_csv(
    OUTPUT_DIR / "per_class_metrics.csv"
)

print("\nPer-class Results")
print(report_df.round(4))

# 8. Confusion matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title(
    "Independent Test: Random Forest (All Handcrafted Features)"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close(fig)

# 9. Save individual predictions

predictions = test[META].copy()
predictions["prediction"] = y_pred

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

print("\nAll results saved to:")
print(OUTPUT_DIR)