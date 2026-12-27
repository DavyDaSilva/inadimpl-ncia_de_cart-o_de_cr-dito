"""Evaluation metrics, threshold/business-cost analysis and all report charts.

Run from the project root (after ``python src/train.py``):  python src/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve, average_precision_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing import PROJECT_ROOT, TARGET, engineer_features, load_data, split_data  # noqa: E402

IMAGES_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

FN_COST = 5000  # R$ lost when a defaulter is approved (missed default)
FP_COST = 200   # R$ lost when a good client is wrongly denied credit
DPI = 120
PALETTE = {"No default": "#4C72B0", "Default": "#DD5555"}

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, filename: str) -> Path:
    IMAGES_DIR.mkdir(exist_ok=True)
    path = IMAGES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def threshold_metrics(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    """Precision, recall, F1 and business cost for each threshold."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "fp": fp, "fn": fn, "tp": tp, "tn": tn,
            "cost": fn * FN_COST + fp * FP_COST,
        })
    return pd.DataFrame(rows)


def evaluate_model(y_true, y_proba, threshold: float) -> dict:
    """Core test-set metrics at a given decision threshold."""
    pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "threshold": threshold,
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "cost": int(fn * FN_COST + fp * FP_COST),
    }


# --------------------------------------------------------------------------- #
# EDA plots
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame) -> Path:
    counts = df[TARGET].map({0: "No default", 1: "Default"}).value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[k] for k in counts.index])
    for bar, v in zip(bars, counts.values):
        ax.annotate(f"{v:,}\n({v / counts.sum():.1%})", (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Class Balance: Default Payment Next Month", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of clients")
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, "01_target_distribution.png")


def plot_age_distribution(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, val in [("No default", 0), ("Default", 1)]:
        ax.hist(df.loc[df[TARGET] == val, "AGE"], bins=range(20, 80, 2), alpha=0.6,
                density=True, label=label, color=PALETTE[label], edgecolor="white")
    ax.set_title("Age Distribution by Default Status (normalized)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, "02_age_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 15) -> Path:
    corr = df.select_dtypes("number").corr()
    top = corr[TARGET].abs().sort_values(ascending=False).head(top_n).index
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones((len(top), len(top)), dtype=bool), k=1)
    sns.heatmap(corr.loc[top, top], mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.75}, annot_kws={"size": 8}, ax=ax)
    ax.set_title(f"Correlation Heatmap — Top {top_n} Features by |corr| with Target",
                 fontsize=14, fontweight="bold")
    return _save(fig, "03_correlation_heatmap.png")


# --------------------------------------------------------------------------- #
# Model evaluation plots
# --------------------------------------------------------------------------- #
def plot_roc_curves(y_true, probas: dict[str, np.ndarray]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.set_title("ROC Curves — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    return _save(fig, "04_roc_curves.png")


def plot_confusion_matrix(y_true, y_proba, threshold: float, model_name: str) -> Path:
    cm = confusion_matrix(y_true, (y_proba >= threshold).astype(int))
    pct = cm / cm.sum()
    labels = np.array([[f"{c:,}\n({p:.1%})" for c, p in zip(r1, r2)] for r1, r2 in zip(cm, pct)])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, annot_kws={"size": 13},
                xticklabels=["No default", "Default"], yticklabels=["No default", "Default"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name} (threshold = {threshold:.2f})",
                 fontsize=13, fontweight="bold")
    return _save(fig, "05_confusion_matrix.png")


def plot_precision_recall_curve(y_true, y_proba, threshold: float, model_name: str) -> Path:
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    idx = int(np.argmin(np.abs(thr - threshold)))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(rec, prec, lw=2, color="#4C72B0",
            label=f"{model_name} (AP = {average_precision_score(y_true, y_proba):.3f})")
    ax.axhline(y_true.mean(), ls="--", color="gray", label=f"Baseline (prevalence = {y_true.mean():.3f})")
    ax.scatter(rec[idx], prec[idx], s=140, color="#DD5555", zorder=5, edgecolor="black",
               label=f"Optimal threshold = {threshold:.2f}\nP = {prec[idx]:.3f}, R = {rec[idx]:.3f}")
    ax.set_title("Precision-Recall Curve — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    return _save(fig, "06_precision_recall_curve.png")


def _transformed(pipe, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(pipe.named_steps["scaler"].transform(X), columns=X.columns, index=X.index)


def plot_feature_importance(pipe, feature_names, model_name: str, top_n: int = 15) -> Path:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=feature_names)
        xlabel = "Feature importance (gain-based)"
    else:
        imp = pd.Series(np.abs(clf.coef_[0]), index=feature_names)
        xlabel = "|Standardized coefficient|"
    imp = imp.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(imp.index, imp.values, color=sns.color_palette("viridis", len(imp)))
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    return _save(fig, "07_feature_importance.png")


def plot_shap_summary(pipe, X: pd.DataFrame, sample_size: int = 2000) -> Path:
    """SHAP beeswarm on a random sample of the test set."""
    Xs = _transformed(pipe, X.sample(min(sample_size, len(X)), random_state=42))
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values = shap.TreeExplainer(clf).shap_values(Xs)
        if isinstance(values, list):
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
    else:
        values = shap.LinearExplainer(clf, Xs).shap_values(Xs)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(values, Xs, max_display=15, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP Summary — Impact on Default Probability", fontsize=14, fontweight="bold", y=1.0)
    return _save(fig, "08_shap_summary.png")


def plot_threshold_analysis(tm: pd.DataFrame, optimal: float) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, color in [("precision", "#4C72B0"), ("recall", "#DD5555"), ("f1", "#55A868")]:
        ax.plot(tm["threshold"], tm[col], marker="o", lw=2, color=color, label=col.capitalize() if col != "f1" else "F1")
    ax.axvline(optimal, ls="--", color="black", label=f"Optimal F1 threshold = {optimal:.2f}")
    ax.axvline(0.5, ls=":", color="gray", label="Default threshold = 0.50")
    ax.set_title("Precision / Recall / F1 vs. Decision Threshold — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend()
    return _save(fig, "09_threshold_analysis.png")


def plot_business_cost(tm: pd.DataFrame) -> Path:
    best = tm.loc[tm["cost"].idxmin()]
    colors = ["#55A868" if t == best["threshold"] else "#8DA0CB" for t in tm["threshold"]]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(tm["threshold"].map(lambda t: f"{t:.2f}"), tm["cost"] / 1e6, color=colors, edgecolor="white")
    ax.set_title(f"Expected Business Cost by Threshold — Test Set (FN = R${FN_COST:,}, FP = R${FP_COST:,})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Total expected cost (R$ millions)")
    ax.annotate(f"Minimum: R$ {best['cost'] / 1e6:.2f}M\n@ threshold {best['threshold']:.2f}",
                xy=(list(tm["threshold"]).index(best["threshold"]), best["cost"] / 1e6),
                xytext=(0, 40), textcoords="offset points", ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black"))
    return _save(fig, "10_business_cost_analysis.png")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def main() -> dict:
    df = engineer_features(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    training = json.loads((MODELS_DIR / "training_results.json").read_text())
    best_name = training["best_model"]

    plot_target_distribution(df)
    plot_age_distribution(df)
    plot_correlation_heatmap(df)

    probas, test_metrics = {}, {}
    for name, info in training["models"].items():
        pipe = joblib.load(MODELS_DIR / info["model_file"])
        probas[name] = pipe.predict_proba(X_test)[:, 1]
        test_metrics[name] = {**evaluate_model(y_test, probas[name], info["optimal_threshold"]),
                              "cv_auc_mean": info["cv_auc_mean"], "cv_auc_std": info["cv_auc_std"]}

    best = joblib.load(MODELS_DIR / "best_model.pkl")
    pipe, thr, p_best = best["model"], best["threshold"], probas[best_name]

    plot_roc_curves(y_test, probas)
    plot_confusion_matrix(y_test, p_best, thr, best_name)
    plot_precision_recall_curve(y_test, p_best, thr, best_name)
    plot_feature_importance(pipe, X_test.columns, best_name)
    plot_shap_summary(pipe, X_test)

    tm = threshold_metrics(y_test, p_best)
    plot_threshold_analysis(tm, thr)
    plot_business_cost(tm)

    default_05 = evaluate_model(y_test, p_best, 0.5)
    cost_row = tm.loc[tm["cost"].idxmin()]
    report = {
        "best_model": best_name,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "test_default_rate": float(y_test.mean()),
        "models": test_metrics,
        "best_at_threshold_0.5": default_05,
        "cost_optimal_threshold": float(cost_row["threshold"]),
        "cost_optimal_metrics": evaluate_model(y_test, p_best, float(cost_row["threshold"])),
        "threshold_table": tm.round(4).to_dict(orient="records"),
    }
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2, default=float))

    print(f"{'Model':<20}{'CV AUC':>14}{'Test AUC':>10}{'Thr':>6}{'F1':>8}{'Prec':>8}{'Recall':>8}")
    for name, m in test_metrics.items():
        print(f"{name:<20}{m['cv_auc_mean']:.4f}±{m['cv_auc_std']:.4f}{m['roc_auc']:>10.4f}"
              f"{m['threshold']:>6.2f}{m['f1']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}")
    print(f"\nBest model: {best_name} | F1@0.50 = {default_05['f1']:.4f} (recall {default_05['recall']:.4f})")
    print(f"Cost @0.50 = R$ {default_05['cost']:,} | Cost @F1-opt {thr:.2f} = R$ {test_metrics[best_name]['cost']:,}"
          f" | Min cost @ {cost_row['threshold']:.2f} = R$ {int(cost_row['cost']):,}")
    print(f"Images saved to {IMAGES_DIR}")
    return report


if __name__ == "__main__":
    main()
