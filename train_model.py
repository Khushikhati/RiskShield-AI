"""
train_model.py
--------------
Trains, compares, and saves the best fraud-detection classifier.

Models compared:
  1. Logistic Regression  (baseline, fast, interpretable)
  2. Random Forest        (ensemble, handles imbalance well)

Handles class imbalance using class_weight='balanced' (and optionally SMOTE).
Selects best model based on F1-score on the test set.
Saves: best model, scaler, feature names, evaluation metrics.
"""

import os
import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")           # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

MODEL_PATH      = os.path.join(MODELS_DIR, "best_model.pkl")
METRICS_PATH    = os.path.join(MODELS_DIR, "metrics.json")
CM_PLOT_PATH    = os.path.join(ASSETS_DIR, "confusion_matrix.png")
ROC_PLOT_PATH   = os.path.join(ASSETS_DIR, "roc_curve.png")
FEAT_PLOT_PATH  = os.path.join(ASSETS_DIR, "feature_importance.png")

RANDOM_STATE = 42


# ── evaluation ─────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Compute all evaluation metrics for a fitted model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model":     model_name,
        "accuracy":  round(accuracy_score(y_test, y_pred),      4),
        "precision": round(precision_score(y_test, y_pred,       zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred,          zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred,              zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba),       4),
    }
    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    logger.info(f"\n{'='*50}")
    logger.info(f"  {model_name}")
    logger.info(f"{'='*50}")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            logger.info(f"  {k:10s}: {v}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")

    return metrics


# ── plotting helpers ───────────────────────────────────────────────────────────

def _style():
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor":   "#1e293b",
        "axes.edgecolor":   "#334155",
        "axes.labelcolor":  "#cbd5e1",
        "xtick.color":      "#94a3b8",
        "ytick.color":      "#94a3b8",
        "text.color":       "#f1f5f9",
        "grid.color":       "#334155",
        "grid.linestyle":   "--",
        "grid.alpha":       0.5,
        "font.family":      "sans-serif",
    })


def plot_confusion_matrix(cm: np.ndarray, model_name: str):
    _style()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legit", "Fraud"], fontsize=12)
    ax.set_yticklabels(["Legit", "Fraud"], fontsize=12)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual",    fontsize=13)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=14, pad=12)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "#64748b")

    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix plot saved to {CM_PLOT_PATH}")


def plot_roc_curves(models_data: list, X_test, y_test):
    """Plot ROC curves for all models on one chart."""
    _style()
    colors = ["#38bdf8", "#f472b6", "#34d399"]
    fig, ax = plt.subplots(figsize=(7, 6))

    for idx, (name, model) in enumerate(models_data):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, color=colors[idx % len(colors)],
                lw=2.5, label=f"{name}  (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], color="#475569", lw=1.5, linestyle="--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curve Comparison", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11, framealpha=0.2)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(ROC_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curve plot saved to {ROC_PLOT_PATH}")


def plot_feature_importance(model, feature_names: list, model_name: str, top_n: int = 20):
    """
    Plot top-N feature importances.
    - For RandomForest: uses feature_importances_
    - For LogisticRegression: uses absolute coefficient values
    """
    _style()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title_suffix = "Random Forest"
        x_label = "Feature Importance"
    else:
        # Logistic Regression: use absolute coefficient values
        importances = np.abs(model.coef_[0])
        title_suffix = "Logistic Regression (|coefficients|)"
        x_label = "Absolute Coefficient Value"

    indices   = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(top_n), top_vals[::-1],
            color="#38bdf8", edgecolor="#0ea5e9", alpha=0.9)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=11)
    ax.set_xlabel(x_label, fontsize=13)
    ax.set_title(f"Top {top_n} Feature Signals – {title_suffix}",
                 fontsize=14, fontweight="bold")
    ax.grid(axis="x")

    plt.tight_layout()
    plt.savefig(FEAT_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Feature importance plot saved to {FEAT_PLOT_PATH}")


# ── training ───────────────────────────────────────────────────────────────────

def train_and_select(X_train, X_test, y_train, y_test):
    """
    Train both models, compare on F1-score, save the best one.
    Returns: best_model, all_metrics list
    """
    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=0.1,
                solver="lbfgs",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]

    all_metrics   = []
    trained_models = []

    for name, model in models:
        logger.info(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)
        trained_models.append((name, model))

    # Select best model by F1-score (most appropriate for imbalanced data)
    best_idx    = max(range(len(all_metrics)), key=lambda i: all_metrics[i]["f1"])
    best_name   = all_metrics[best_idx]["model"]
    best_model  = trained_models[best_idx][1]

    logger.info(f"\n{'='*50}")
    logger.info(f"  Best model: {best_name} (F1 = {all_metrics[best_idx]['f1']})")
    logger.info(f"{'='*50}")

    # ── Save model + metrics ────────────────────────────────────────────────
    joblib.dump(best_model, MODEL_PATH)
    logger.info(f"Model saved to {MODEL_PATH}")

    metrics_out = {
        "best_model": best_name,
        "all_models": all_metrics,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    logger.info(f"Metrics saved to {METRICS_PATH}")

    # ── Plots ───────────────────────────────────────────────────────────────
    best_cm = np.array(all_metrics[best_idx]["confusion_matrix"])
    plot_confusion_matrix(best_cm, best_name)
    plot_roc_curves(trained_models, X_test, y_test)

    feature_names = list(X_train.columns)
    # Generate feature importance for any model type
    plot_feature_importance(best_model, feature_names, best_name)

    return best_model, all_metrics


# ── entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Import here to allow running as standalone script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import load_raw_data, preprocess, load_processed_data
    import src.data_preprocessing as dp

    # Preprocess if needed
    if not os.path.exists(dp.PROCESSED_TRAIN):
        logger.info("Processed data not found – running preprocessing...")
        df = load_raw_data()
        X_train, X_test, y_train, y_test = preprocess(df)
    else:
        logger.info("Loading existing processed data...")
        X_train, X_test, y_train, y_test = load_processed_data()

    best_model, all_metrics = train_and_select(X_train, X_test, y_train, y_test)
    logger.info("\nTraining pipeline complete.")
