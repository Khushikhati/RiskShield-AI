"""
prediction.py
-------------
Inference pipeline for RiskShield AI.

Responsibilities:
  - Load the trained model, scaler, and feature names from disk.
  - Accept raw transaction input (dict or DataFrame row).
  - Apply identical preprocessing (feature engineering + scaling).
  - Return:
      * fraud_probability  (0.0 – 1.0)
      * risk_score         (0 – 100)
      * risk_level         ("Low Risk" | "Medium Risk" | "High Risk")
      * prediction         ("Legitimate" | "Fraudulent")
      * risk_factors       list of (feature, direction, value) tuples
      * recommendation     action string
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR          = os.path.join(BASE_DIR, "models")
MODEL_PATH          = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH         = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_NAMES_PATH  = os.path.join(MODELS_DIR, "feature_names.pkl")
METRICS_PATH        = os.path.join(MODELS_DIR, "metrics.json")

# ── constants ──────────────────────────────────────────────────────────────────
SCALE_COLS = ["Time", "Amount", "Hour", "LogAmount", "AmountHour"]

RISK_BANDS = [
    (0,  30,  "Low Risk",    "✅ Allow transaction",
     "Transaction appears normal. No significant risk indicators detected."),
    (31, 70,  "Medium Risk", "⚠️ Request additional verification",
     "Some unusual patterns detected. Additional authentication recommended."),
    (71, 100, "High Risk",   "🚨 Block or hold transaction for manual review",
     "Multiple high-risk signals detected. Manual review required before processing."),
]

RECOMMENDATION_DETAIL = {
    "Low Risk":    "Allow transaction",
    "Medium Risk": "Request additional verification",
    "High Risk":   "Block or hold transaction for manual review",
}

# ── feature descriptions (human-readable labels) ────────────────────────────────
FEATURE_LABELS = {
    "Amount":      "Transaction Amount",
    "LogAmount":   "Transaction Amount (log-scaled)",
    "Hour":        "Hour of Day",
    "AmountHour":  "Amount × Hour Interaction",
    "Time":        "Time Since First Transaction",
    **{f"V{i}": f"Behavioural Pattern V{i}" for i in range(1, 29)},
}

# Known high-importance V features and their typical fraud direction
V_FRAUD_SIGNALS = {
    "V1":  ("negative", "Unusual spending behaviour pattern"),
    "V2":  ("positive", "Atypical transaction category signal"),
    "V3":  ("negative", "Atypical merchant category pattern"),
    "V4":  ("positive", "Suspicious transaction frequency signal"),
    "V10": ("negative", "Irregular card-usage pattern"),
    "V12": ("negative", "High-risk transaction sequence"),
    "V14": ("negative", "Suspicious merchant/location pattern"),
    "V16": ("negative", "Abnormal spending velocity"),
    "V17": ("negative", "Unusual inter-transaction timing"),
    "V18": ("negative", "Suspicious device/channel signal"),
    "V20": ("negative", "Irregular payment channel signal"),
}


# ── model loading ──────────────────────────────────────────────────────────────

_model         = None
_scaler        = None
_feature_names = None
_importances   = None


def _load_artifacts():
    """Lazy-load model artifacts (cached after first call)."""
    global _model, _scaler, _feature_names, _importances

    if _model is not None:
        return  # already loaded

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Please run `python src/train_model.py` first."
        )

    _model         = joblib.load(MODEL_PATH)
    _scaler        = joblib.load(SCALER_PATH)
    _feature_names = joblib.load(FEATURE_NAMES_PATH)

    if hasattr(_model, "feature_importances_"):
        _importances = dict(zip(_feature_names, _model.feature_importances_))
    else:
        # Logistic Regression: use absolute coefficient values
        coefs = np.abs(_model.coef_[0])
        _importances = dict(zip(_feature_names, coefs))

    logger.info("Model artifacts loaded successfully.")


# ── preprocessing (inference) ──────────────────────────────────────────────────

def _preprocess_input(raw: dict) -> pd.DataFrame:
    """
    Apply the same feature engineering and scaling used during training.
    raw: dict with keys matching the original feature set (V1–V28, Time, Amount).
    """
    _load_artifacts()

    row = dict(raw)  # copy

    # Feature engineering (must match training)
    row["Hour"]      = (row.get("Time", 0) % 86400) / 3600
    row["LogAmount"] = np.log1p(row.get("Amount", 0))
    row["AmountHour"] = row["LogAmount"] * row["Hour"]

    # Build DataFrame in correct feature order
    df = pd.DataFrame([row])

    # Ensure all expected columns are present (fill missing V columns with 0)
    for col in _feature_names:
        if col not in df.columns:
            df[col] = 0.0

    df = df[_feature_names]

    # Scale
    scale_present = [c for c in SCALE_COLS if c in df.columns]
    df[scale_present] = _scaler.transform(df[scale_present])

    return df


# ── risk scoring ───────────────────────────────────────────────────────────────

def _score_to_level(score: int) -> tuple:
    for lo, hi, level, action, desc in RISK_BANDS:
        if lo <= score <= hi:
            return level, action, desc
    return "High Risk", "🚨 Block or hold transaction for manual review", ""


def _extract_risk_factors(raw: dict, fraud_proba: float) -> list:
    """
    Identify the top contributing features to the risk assessment.
    Returns a list of dicts: {feature, label, value, direction, reason}
    """
    _load_artifacts()

    factors = []

    # ── Amount-based signals ────────────────────────────────────────────────
    amount = raw.get("Amount", 0)
    if amount > 1000:
        factors.append({
            "feature":   "Amount",
            "label":     "Transaction Amount",
            "value":     f"${amount:,.2f}",
            "direction": "high",
            "reason":    f"Unusually high transaction amount (${amount:,.2f})",
        })
    elif amount < 1:
        factors.append({
            "feature":   "Amount",
            "label":     "Transaction Amount",
            "value":     f"${amount:,.4f}",
            "direction": "suspicious",
            "reason":    "Very low-value transaction (may indicate card-testing)",
        })

    # ── Time/Hour-based signals ─────────────────────────────────────────────
    hour = (raw.get("Time", 0) % 86400) / 3600
    if 1 <= hour <= 5:
        factors.append({
            "feature":   "Hour",
            "label":     "Hour of Day",
            "value":     f"{hour:.1f}:00",
            "direction": "high",
            "reason":    f"Transaction at {hour:.1f}:00 (late-night activity is higher risk)",
        })

    # ── V-feature signals (using model's feature importances) ───────────────
    row_preproc = {}
    for feat in _feature_names:
        if feat.startswith("V") and feat in raw:
            row_preproc[feat] = raw[feat]

    # Rank V-features by importance × absolute value
    v_scores = {}
    for feat, imp in _importances.items():
        if feat.startswith("V") and feat in raw:
            v_scores[feat] = imp * abs(raw[feat])

    top_v = sorted(v_scores.items(), key=lambda x: x[1], reverse=True)[:5]

    for feat, score in top_v:
        val  = raw.get(feat, 0)
        info = V_FRAUD_SIGNALS.get(feat, ("any", "Unusual behavioural pattern"))
        direction, reason_tmpl = info

        # Only flag if feature is notably far from 0 (≥ 1.5 std deviations typically)
        if abs(val) < 1.0:
            continue

        direction_word = "elevated" if val > 0 else "depressed"
        factors.append({
            "feature":   feat,
            "label":     FEATURE_LABELS.get(feat, feat),
            "value":     f"{val:.4f}",
            "direction": "high" if (direction == "negative" and val < 0) or
                                   (direction == "positive" and val > 0) else "medium",
            "reason":    f"{reason_tmpl} ({direction_word} signal, value: {val:.2f})",
        })

    # ── Fall-back: if no factors identified but risk is elevated ────────────
    if not factors and fraud_proba > 0.3:
        factors.append({
            "feature":   "model_aggregate",
            "label":     "Aggregate Model Signal",
            "value":     f"{fraud_proba:.2%}",
            "direction": "medium",
            "reason":    "Combination of subtle behavioural patterns flagged by the model",
        })

    # Deduplicate and limit
    seen = set()
    unique_factors = []
    for f in factors:
        if f["feature"] not in seen:
            seen.add(f["feature"])
            unique_factors.append(f)

    return unique_factors[:6]


# ── public API ─────────────────────────────────────────────────────────────────

def predict_transaction(raw: dict) -> dict:
    """
    Main inference function.

    Parameters
    ----------
    raw : dict
        Keys: V1–V28, Time, Amount
        (All other keys are ignored.)

    Returns
    -------
    dict with keys:
        fraud_probability, risk_score, risk_level, prediction,
        risk_factors, recommendation, recommendation_detail, disclaimer
    """
    _load_artifacts()

    df_input = _preprocess_input(raw)
    fraud_proba = float(_model.predict_proba(df_input)[0, 1])
    risk_score  = int(round(fraud_proba * 100))
    risk_score  = max(0, min(100, risk_score))   # clamp to [0, 100]

    risk_level, action, desc = _score_to_level(risk_score)
    prediction = "Fraudulent" if fraud_proba >= 0.5 else "Legitimate"

    risk_factors = _extract_risk_factors(raw, fraud_proba)

    return {
        "fraud_probability":     fraud_proba,
        "risk_score":            risk_score,
        "risk_level":            risk_level,
        "prediction":            prediction,
        "risk_factors":          risk_factors,
        "recommendation":        action,
        "recommendation_detail": desc,
        "disclaimer":            (
            "⚠️ This is a prototype risk assessment system. "
            "Results are for demonstration purposes only and do not constitute "
            "a real payment authorization decision."
        ),
    }


def load_metrics() -> dict:
    """Load saved model evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


def model_is_ready() -> bool:
    """Check whether all model artifacts exist."""
    return all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, FEATURE_NAMES_PATH])


# ── quick self-test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import random
    random.seed(42)
    np.random.seed(42)

    # Example 1: likely legitimate
    sample_legit = {
        "Time": 45000, "Amount": 35.50,
        **{f"V{i}": np.random.normal(0, 0.5) for i in range(1, 29)},
    }

    # Example 2: high-risk pattern
    sample_fraud = {
        "Time": 12000, "Amount": 1.00,
        "V1": -5.0, "V3": -4.2, "V4": 2.1, "V10": -4.5, "V12": -5.5,
        "V14": -4.8, "V16": -6.1, "V17": -3.8, "V18": -8.2,
        **{f"V{i}": np.random.normal(0, 0.5) for i in range(1, 29)
           if f"V{i}" not in ["V1","V3","V4","V10","V12","V14","V16","V17","V18"]},
    }

    for label, sample in [("Legitimate", sample_legit), ("Fraud", sample_fraud)]:
        result = predict_transaction(sample)
        print(f"\n{'='*60}")
        print(f"  Test: {label}")
        print(f"  Risk Score  : {result['risk_score']}/100")
        print(f"  Risk Level  : {result['risk_level']}")
        print(f"  Prediction  : {result['prediction']}")
        print(f"  Probability : {result['fraud_probability']:.4f}")
        rec = result['recommendation'].encode('ascii', errors='ignore').decode()
        print(f"  Recommendation: {rec}")
        print("  Risk Factors:")
        for f in result["risk_factors"]:
            reason = f['reason'].encode('ascii', errors='ignore').decode()
            print(f"    - {reason}")

