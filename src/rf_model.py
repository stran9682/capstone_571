"""
Random forest model for Team 2's capstone: What combination of factors causes the most stress?

Target: stress_level (0 = low, 1 = medium, 2 = high)
Features: the 20 other columns in StressLevelDataset.csv

Outputs
  results/rf_metrics.csv                 - accuracy + macro F1 (same columns as svm_metrics.csv)
  results/rf_best_params.csv             - best hyperparameters from the grid search
  results/rf_classification_report.txt
  results/rf_shap_importance.csv         - mean |SHAP| per feature, overall and per stress level
  figures/rf_confusion_matrix.png
  figures/rf_shap_summary.png            - SHAP beeswarm: how the top 5 factors push High stress predictions
"""

import os
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)

RANDOM_STATE = 42

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# Load data
data = pd.read_csv("data/StressLevelDataset.csv")
con = sqlite3.connect(":memory:")
data.to_sql("data", con, index=False, if_exists="replace")


def q(sql):
    return pd.read_sql(sql, con)

TARGET = "stress_level"
FEATURES = [
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "headache",
    "blood_pressure",
    "sleep_quality",
    "breathing_problem",
    "noise_level",
    "living_conditions",
    "safety",
    "basic_needs",
    "academic_performance",
    "study_load",
    "teacher_student_relationship",
    "future_career_concerns",
    "social_support",
    "peer_pressure",
    "extracurricular_activities",
    "bullying",
]

df = q(f"""
    SELECT      {", ".join(FEATURES)},
                {TARGET}
    FROM        data
""")

print("Original rows:", len(df))

df = df.dropna()

print("Rows after filtering missing values:", len(df))
print("Class balance:\n", df[TARGET].value_counts().sort_index(), "\n")

X = df[FEATURES]
y = df[TARGET].astype(int)

# Train / test split (stratified so each stress level is represented evenly)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Random forest + grid search
rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 15, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(rf, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best params:", grid.best_params_)
print(f"Best CV macro F1: {grid.best_score_:.3f}\n")

pd.DataFrame([{**grid.best_params_, "cv_macro_f1": grid.best_score_}]).to_csv(
    "results/rf_best_params.csv", index=False
)

# Evaluate on the held-out test set
y_pred = best_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

report = classification_report(
    y_test, y_pred, target_names=["Low (0)", "Medium (1)", "High (2)"]
)

print(f"Test accuracy: {acc:.3f}")
print(f"Test macro F1: {macro_f1:.3f}")
print(report)

pd.DataFrame([{"model": "Random Forest", "accuracy": acc, "macro_f1": macro_f1}]).to_csv(
    "results/rf_metrics.csv", index=False
)

with open("results/rf_classification_report.txt", "w") as f:
    f.write(f"Best params: {grid.best_params_}\n\n{report}")

# Styling for figures
BLUE = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4.5))
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Low", "Medium", "High"]).plot(
    ax=ax, cmap=BLUE_RAMP, colorbar=False
)

ax.set_title("Random forest confusion matrix (test set)", color=TEXT)
ax.set_xlabel("Predicted stress level")
ax.set_ylabel("Actual stress level")

fig.tight_layout()
fig.savefig("figures/rf_confusion_matrix.png", dpi=200)

plt.close(fig)

# SHAP: which factors drive each stress level, and by how much?
explainer = shap.TreeExplainer(best_model)
sv = explainer.shap_values(X_test)

sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)

class_names = ["Low", "Medium", "High"]
mean_abs = np.abs(sv).mean(axis=0)

shap_df = pd.DataFrame(mean_abs, columns=[f"mean_abs_shap_{c.lower()}" for c in class_names])
shap_df.insert(0, "feature", FEATURES)
shap_df["mean_abs_shap_total"] = mean_abs.sum(axis=1)
shap_df = shap_df.sort_values("mean_abs_shap_total", ascending=False).reset_index(drop=True)
shap_df.to_csv("results/rf_shap_importance.csv", index=False)

print("SHAP importance:\n", shap_df, "\n")

# Beeswarm for the top 5 features, showing how they push predictions toward HIGH stress
HIGH = 2
plt.figure(figsize=(9, 4.5))
shap.summary_plot(sv[:, :, HIGH], X_test, max_display=5, show=False)

plt.title("How the Top 5 Features Push High Stress Predictions")
plt.xlabel("SHAP value (impact on model output)")
plt.tight_layout()
plt.savefig("figures/rf_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

print("Done. Results in results/, figures in figures/.")