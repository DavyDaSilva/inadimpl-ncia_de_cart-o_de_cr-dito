"""Model training with stratified cross-validation and threshold selection.

Run from the project root:  python src/train.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing import PROJECT_ROOT, get_processed_splits  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = MODELS_DIR / "training_results.json"
RANDOM_STATE = 42


def build_models() -> dict[str, Pipeline]:
    """Return the three candidate pipelines (scaler + classifier)."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1)),
        ]),
    }


def find_optimal_threshold(y_true, y_proba, thresholds=None) -> tuple[float, float]:
    """Return (threshold, f1) maximizing F1 over thresholds 0.10-0.90."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0) for t in thresholds]
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def train_all(X_train, y_train) -> dict:
    """Cross-validate, select thresholds on out-of-fold predictions, and fit all models.

    The decision threshold is tuned on out-of-fold (validation) probabilities from
    the training set only, so the test set stays untouched until final evaluation.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    MODELS_DIR.mkdir(exist_ok=True)
    results = {}

    for name, pipe in build_models().items():
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        thr, f1 = find_optimal_threshold(y_train, oof)
        pipe.fit(X_train, y_train)

        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS_DIR / f"{slug}.pkl")
        results[name] = {
            "cv_auc_mean": float(auc.mean()),
            "cv_auc_std": float(auc.std()),
            "optimal_threshold": thr,
            "oof_f1": f1,
            "model_file": f"{slug}.pkl",
        }
        print(f"{name:<20} CV ROC-AUC = {auc.mean():.4f} ± {auc.std():.4f} | "
              f"opt. threshold = {thr:.2f} (OOF F1 = {f1:.4f})")

    best_name = max(results, key=lambda k: results[k]["cv_auc_mean"])
    best_pipe = joblib.load(MODELS_DIR / results[best_name]["model_file"])
    joblib.dump(
        {"name": best_name, "model": best_pipe,
         "threshold": results[best_name]["optimal_threshold"],
         "features": list(X_train.columns)},
        MODELS_DIR / "best_model.pkl",
    )
    summary = {"best_model": best_name, "models": results}
    RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nBest model (by CV ROC-AUC): {best_name} -> saved to models/best_model.pkl")
    return summary


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = get_processed_splits()
    print(f"Train: {X_tr.shape} | Test: {X_te.shape} | Default rate: {y_tr.mean():.3f}\n")
    train_all(X_tr, y_tr)
