"""
Decision tree model for Team 2's capstone: What combination of factors causes the most stress?

Target: stress_level (0 = low, 1 = medium, 2 = high)
Features: the 20 other columns in StressLevelDataset.csv

Outputs
  results/decision_tree_metrics.csv                  - accuracy + macro F1 (same columns as rf/svm)
  results/decision_tree_best_params.csv              - best hyperparameters from the grid search
  results/decision_tree_classification_report.txt
  results/decision_tree_permutation_importance.csv   - drop in macro F1 when each feature is shuffled
  figures/decision_tree_confusion_matrix.png
  figures/decision_tree_depth_curve.png              - train vs. CV macro F1 across max_depth
  figures/decision_tree_diagram.png                  - top 3 levels of the fitted decision tree
  figures/decision_tree_permutation_importance.png
"""

import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    learning_curve,
    train_test_split,
    validation_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier, plot_tree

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

dt = DecisionTreeClassifier(random_state=RANDOM_STATE)

param_grid = {
    "splitter": ['best', 'random'],
    "max_depth": [None, 10, 15, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [None, 'sqrt', 'log2'],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(dt, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best params:", grid.best_params_)
print(f"Best CV macro F1: {grid.best_score_:.3f}\n")

pd.DataFrame([{**grid.best_params_, "cv_macro_f1": grid.best_score_}]).to_csv(
    "results/decision_tree_best_params.csv", index=False
)

# 4. Evaluate on the held-out test set
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)
acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
report = classification_report(
    y_test, y_pred, target_names=["Low (0)", "Medium (1)", "High (2)"]
)

print(f"Test accuracy: {acc:.3f}")
print(f"Test macro F1: {macro_f1:.3f}")
print(report)

pd.DataFrame([{"model": "Decision Tree", "accuracy": acc, "macro_f1": macro_f1}]).to_csv(
    "results/decision_tree_metrics.csv", index=False
)
with open("results/decision_tree_classification_report.txt", "w") as f:
    f.write(f"Best params: {grid.best_params_}\n\n{report}")

# Shared styling (matches rf_model.py and svm_model.py)
BLUE = "#257de0"
BLUE_LIGHT = "#84b9f3"
BLUE_DARK = "#0e3d7e"
ORANGE = "#e07a25"
TEXT = "#191919"
TEXT_2 = "#666666"
CLASS_NAMES = ["Low", "Medium", "High"]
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


def plot_train_cv_band(x_vals, train_scores, val_scores, xlabel, title, out_path, ylim, vline_x=None):
    """Plot mean +/- 1 std bands for training and CV scores."""
    tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(x_vals, tr_mean, marker="o", markersize=4, color=ORANGE, label="Training macro F1")
    ax.fill_between(x_vals, tr_mean - tr_std, tr_mean + tr_std, color=ORANGE, alpha=0.12)
    ax.plot(x_vals, va_mean, marker="o", markersize=4, color=BLUE, label="5-fold CV macro F1")
    ax.fill_between(x_vals, va_mean - va_std, va_mean + va_std, color=BLUE, alpha=0.15)
    if vline_x is not None:
        best_val = va_mean[list(x_vals).index(vline_x)]
        ax.axvline(
            vline_x, color=TEXT_2, linestyle="--", linewidth=1,
            label=f"Peak CV depth = {vline_x} ({best_val:.3f})",
        )
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Macro F1")
    ax.set_title(title, color=TEXT, loc="left")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# 5. Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4.5))
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
    ax=ax, cmap=BLUE_RAMP, colorbar=False
)
ax.set_title("Decision tree confusion matrix (test set)", color=TEXT)
ax.set_xlabel("Predicted stress level")
ax.set_ylabel("Actual stress level")
fig.tight_layout()
fig.savefig("figures/decision_tree_confusion_matrix.png", dpi=200)
plt.close(fig)

# 7. Validation curve: max_depth vs. Train & CV macro F1 (overfitting check)
depths = list(range(1, 16))
depth_estimator = DecisionTreeClassifier(
    splitter=grid.best_params_["splitter"],
    min_samples_split=grid.best_params_["min_samples_split"],
    min_samples_leaf=grid.best_params_["min_samples_leaf"],
    max_features=grid.best_params_["max_features"],
    random_state=RANDOM_STATE,
)
train_scores, val_scores = validation_curve(
    depth_estimator, X_train, y_train,
    param_name="max_depth", param_range=depths,
    cv=cv, scoring="f1_macro", n_jobs=-1,
)
best_cv_depth = depths[int(np.argmax(val_scores.mean(axis=1)))]
plot_train_cv_band(
    depths, train_scores, val_scores,
    xlabel="Max tree depth",
    title="Decision tree: complexity curve by max depth",
    out_path="figures/decision_tree_depth_curve.png",
    ylim=(0.5, 1.03),
    vline_x=best_cv_depth,
)

# 10. Top-level decision tree diagram (first 3 levels for readability)
fig, ax = plt.subplots(figsize=(24, 10))
plot_tree(
    best_model,
    max_depth=3,
    feature_names=FEATURES,
    class_names=CLASS_NAMES,
    filled=True,
    rounded=True,
    fontsize=8,
    impurity=False,
    proportion=True,
    ax=ax,
)
ax.set_title("Decision tree: top 3 levels of decision rules", color=TEXT, fontsize=14, pad=12)
fig.tight_layout()
fig.savefig("figures/decision_tree_diagram.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 11. Permutation importance on the held-out test set
perm = permutation_importance(
    best_model, X_test, y_test,
    scoring="f1_macro", n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1,
)
importance = (
    pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    })
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)
importance.to_csv("results/decision_tree_permutation_importance.csv", index=False)
print("Permutation importance:\n", importance.head(10), "\n")

plot_df = importance.iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 6.5))
ax.barh(
    plot_df["feature"], plot_df["importance_mean"],
    xerr=plot_df["importance_std"], color=BLUE, height=0.6,
    error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2},
)
ax.axvline(0, color=TEXT_2, linewidth=0.8)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
ax.set_title("Decision tree: which factors matter most", color=TEXT, loc="left")
fig.tight_layout()
fig.savefig("figures/decision_tree_permutation_importance.png", dpi=200)
plt.close(fig)

print("Done. Results in results/, figures in figures/.")

