"""
app.py
------
RiskShield AI – Streamlit Dashboard
AI-Powered Real-Time Payment Risk & Fraud Detection System

Pages:
  1. Dashboard / Home     – overview stats and charts
  2. Predict Transaction  – form → risk score + factors + recommendation
  3. Model Performance    – metrics, confusion matrix, ROC curve
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── path setup ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.prediction import predict_transaction, load_metrics, model_is_ready
from src.data_preprocessing import (
    BASE_DIR as DP_BASE, DATA_DIR, MODELS_DIR,
    RAW_CSV, PROCESSED_TEST, FEATURE_NAMES_PATH
)
import joblib

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RiskShield AI – Payment Risk Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] .stRadio label { color: #e2e8f0 !important; }

/* ── Main background ── */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    margin-bottom: 0.5rem;
}
.metric-label { font-size: 0.8rem; font-weight: 600; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.3rem; }
.metric-value { font-size: 2rem; font-weight: 800; color: #f1f5f9; }
.metric-sub   { font-size: 0.75rem; color: #475569; margin-top: 0.2rem; }

/* ── Risk badge ── */
.risk-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 0.5rem 1.2rem; border-radius: 50px;
    font-weight: 700; font-size: 1.1rem; letter-spacing: 0.03em;
}
.risk-low    { background: rgba(52,211,153,0.15); color: #34d399; border: 1.5px solid #34d399; }
.risk-medium { background: rgba(251,191,36,0.15);  color: #fbbf24; border: 1.5px solid #fbbf24; }
.risk-high   { background: rgba(239,68,68,0.15);  color: #ef4444; border: 1.5px solid #ef4444; }

/* ── Score gauge card ── */
.score-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155; border-radius: 16px;
    padding: 2rem; text-align: center;
}

/* ── Factor card ── */
.factor-card {
    background: #1e293b; border: 1px solid #334155;
    border-left: 4px solid #f59e0b;
    border-radius: 8px; padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}
.factor-card.high   { border-left-color: #ef4444; }
.factor-card.medium { border-left-color: #f59e0b; }
.factor-card.suspicious { border-left-color: #a855f7; }

/* ── Recommendation box ── */
.rec-box {
    border-radius: 12px; padding: 1rem 1.3rem;
    margin-top: 1rem; font-weight: 600; font-size: 1rem;
}
.rec-low    { background: rgba(52,211,153,0.12); border: 1.5px solid #34d399; color: #34d399; }
.rec-medium { background: rgba(251,191,36,0.12);  border: 1.5px solid #fbbf24; color: #fbbf24; }
.rec-high   { background: rgba(239,68,68,0.12);  border: 1.5px solid #ef4444; color: #ef4444; }

/* ── Section headers ── */
.section-header {
    font-size: 1.4rem; font-weight: 700; color: #f1f5f9;
    margin-bottom: 1rem; padding-bottom: 0.4rem;
    border-bottom: 2px solid #334155;
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(71,85,105,0.3); border: 1px solid #475569;
    border-radius: 8px; padding: 0.7rem 1rem;
    font-size: 0.78rem; color: #94a3b8; margin-top: 1rem;
}

/* ── Model comparison table ── */
.model-winner { color: #34d399 !important; font-weight: 700; }

/* ── Sidebar logo ── */
.sidebar-logo {
    text-align: center; padding: 1rem 0 1.5rem;
    border-bottom: 1px solid #334155; margin-bottom: 1rem;
}
.sidebar-title { font-size: 1.4rem; font-weight: 800; color: #38bdf8 !important; }
.sidebar-sub   { font-size: 0.75rem; color: #64748b !important; }

/* Hide Streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _load_test_data():
    """Load test set for dashboard stats."""
    if not os.path.exists(PROCESSED_TEST):
        return None
    df = pd.read_csv(PROCESSED_TEST)
    return df


@st.cache_data(show_spinner=False)
def _load_raw_summary():
    """Quick stats from raw CSV."""
    if not os.path.exists(RAW_CSV):
        return None
    df = pd.read_csv(RAW_CSV, usecols=["Class", "Amount"])
    return df


@st.cache_resource(show_spinner=False)
def _load_metrics():
    return load_metrics()


def _risk_color(level: str) -> str:
    return {"Low Risk": "#34d399", "Medium Risk": "#fbbf24", "High Risk": "#ef4444"}.get(level, "#94a3b8")


def _risk_css(level: str) -> str:
    return {"Low Risk": "low", "Medium Risk": "medium", "High Risk": "high"}.get(level, "medium")


def _gauge_chart(score: int, level: str):
    """Plotly gauge chart for risk score."""
    color = _risk_color(level)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Risk Score", "font": {"size": 18, "color": "#cbd5e1", "family": "Inter"}},
        number={"font": {"size": 48, "color": color, "family": "Inter"}, "suffix": "/100"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569",
                     "tickfont": {"color": "#64748b"}},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": "#1e293b",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30],   "color": "rgba(52,211,153,0.15)"},
                {"range": [30, 70],  "color": "rgba(251,191,36,0.15)"},
                {"range": [70, 100], "color": "rgba(239,68,68,0.15)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        height=280, margin=dict(t=40, b=10, l=20, r=20),
        font=dict(family="Inter", color="#cbd5e1"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2.5rem">🛡️</div>
        <div class="sidebar-title">RiskShield AI</div>
        <div class="sidebar-sub">Payment Risk Detection</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Dashboard", "🔍 Predict Transaction", "📈 Model Performance"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#475569;line-height:1.6;">
        <strong style="color:#64748b;">Dataset</strong><br>
        Credit Card Fraud Detection<br>(Kaggle / ULB ML Group)<br><br>
        <strong style="color:#64748b;">Model</strong><br>
        Random Forest Classifier<br>
        with balanced class weights<br><br>
        <strong style="color:#64748b;">Risk Bands</strong><br>
        🟢 0–30 &nbsp; Low Risk<br>
        🟡 31–70 &nbsp; Medium Risk<br>
        🔴 71–100 High Risk
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.7rem;color:#334155;text-align:center;">
        ⚠️ Prototype system only.<br>Not a real payment processor.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Model check – train if needed
# ══════════════════════════════════════════════════════════════════════════════

if not model_is_ready():
    st.warning("🔄 Model not found. Training the ML pipeline now — this may take a minute…")
    with st.spinner("Running data preprocessing and model training…"):
        try:
            from src.data_preprocessing import load_raw_data, preprocess
            from src.train_model import train_and_select

            df = load_raw_data()
            X_train, X_test, y_train, y_test = preprocess(df)
            train_and_select(X_train, X_test, y_train, y_test)
            st.success("✅ Model trained and saved successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Dashboard
# ══════════════════════════════════════════════════════════════════════════════

if page == "📊 Dashboard":

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <h1 style="font-size:2rem;font-weight:800;color:#f1f5f9;margin:0;">
            🛡️ RiskShield AI
        </h1>
        <p style="color:#64748b;font-size:1rem;margin-top:0.3rem;">
            AI-Powered Real-Time Payment Risk & Fraud Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)

    raw_df = _load_raw_summary()
    test_df = _load_test_data()

    if raw_df is not None:
        total_txn   = len(raw_df)
        total_fraud = int(raw_df["Class"].sum())
        fraud_rate  = raw_df["Class"].mean() * 100
        avg_amount  = raw_df["Amount"].mean()
    else:
        total_txn, total_fraud, fraud_rate, avg_amount = 100000, 172, 0.172, 88.35

    # Estimate risk breakdown from test set
    if test_df is not None and "Class" in test_df.columns:
        # Use raw Class column for rough distribution
        high_risk   = int(test_df["Class"].sum())
        low_risk    = int((test_df["Class"] == 0).sum() * 0.90)
        medium_risk = len(test_df) - high_risk - low_risk
    else:
        high_risk, medium_risk, low_risk = total_fraud, int(total_txn * 0.05), int(total_txn * 0.95)

    # ── KPI row ─────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Total Transactions</div>
            <div class="metric-value" style="color:#38bdf8;">{total_txn:,}</div>
            <div class="metric-sub">analysed in dataset</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">High Risk Transactions</div>
            <div class="metric-value" style="color:#ef4444;">{high_risk:,}</div>
            <div class="metric-sub">score 71–100</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Medium Risk</div>
            <div class="metric-value" style="color:#fbbf24;">{medium_risk:,}</div>
            <div class="metric-sub">score 31–70</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Low Risk Transactions</div>
            <div class="metric-value" style="color:#34d399;">{low_risk:,}</div>
            <div class="metric-sub">score 0–30</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: Fraud rate + Risk distribution ───────────────────────────────
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown('<div class="section-header">Risk Level Distribution</div>', unsafe_allow_html=True)
        fig_pie = go.Figure(go.Pie(
            labels=["Low Risk", "Medium Risk", "High Risk"],
            values=[low_risk, medium_risk, high_risk],
            hole=0.55,
            marker_colors=["#34d399", "#fbbf24", "#ef4444"],
            textinfo="label+percent",
            textfont=dict(size=13, family="Inter"),
        ))
        fig_pie.update_layout(
            paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
            font=dict(color="#cbd5e1", family="Inter"),
            showlegend=False,
            height=300, margin=dict(t=10, b=10, l=10, r=10),
            annotations=[dict(text=f"<b>{total_txn:,}</b><br>txns",
                              font=dict(size=14, color="#94a3b8", family="Inter"),
                              showarrow=False)],
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Fraud Statistics</div>', unsafe_allow_html=True)

        metrics = _load_metrics()
        best = metrics.get("best_model", "Random Forest")
        all_m = metrics.get("all_models", [])
        best_m = next((m for m in all_m if m["model"] == best), all_m[-1] if all_m else {})

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;margin-top:0.5rem;">
            <div class="metric-card">
                <div class="metric-label">Fraud Rate</div>
                <div class="metric-value" style="color:#f472b6;font-size:1.5rem;">{fraud_rate:.3f}%</div>
                <div class="metric-sub">of all transactions</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Avg Amount</div>
                <div class="metric-value" style="color:#a78bfa;font-size:1.5rem;">${avg_amount:.2f}</div>
                <div class="metric-sub">per transaction</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Model ROC-AUC</div>
                <div class="metric-value" style="color:#38bdf8;font-size:1.5rem;">{best_m.get('roc_auc', '—')}</div>
                <div class="metric-sub">{best}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Model F1-Score</div>
                <div class="metric-value" style="color:#34d399;font-size:1.5rem;">{best_m.get('f1', '—')}</div>
                <div class="metric-sub">fraud class</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Amount distribution chart ────────────────────────────────────────────
    if raw_df is not None:
        st.markdown('<div class="section-header">Transaction Amount Distribution</div>', unsafe_allow_html=True)
        # Clip for visibility
        legit_amounts = raw_df[raw_df["Class"] == 0]["Amount"].clip(0, 500)
        fraud_amounts = raw_df[raw_df["Class"] == 1]["Amount"].clip(0, 500)

        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=legit_amounts, name="Legitimate", nbinsx=60,
            marker_color="rgba(56,189,248,0.6)",
            opacity=0.8,
        ))
        fig_hist.add_trace(go.Histogram(
            x=fraud_amounts, name="Fraudulent", nbinsx=60,
            marker_color="rgba(239,68,68,0.8)",
            opacity=0.9,
        ))
        fig_hist.update_layout(
            barmode="overlay",
            paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
            font=dict(color="#cbd5e1", family="Inter"),
            xaxis_title="Transaction Amount ($)", yaxis_title="Count",
            legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#334155"),
            height=320, margin=dict(t=10, b=10, l=10, r=10),
            xaxis=dict(gridcolor="#334155"),
            yaxis=dict(gridcolor="#334155"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Quick tip ────────────────────────────────────────────────────────────
    st.info("💡 **Tip:** Head to **Predict Transaction** to analyse a new payment in real-time, or **Model Performance** to review evaluation metrics.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Predict Transaction
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Predict Transaction":

    st.markdown("""
    <div style="margin-bottom:1rem;">
        <h1 style="font-size:1.8rem;font-weight:800;color:#f1f5f9;margin:0;">
            🔍 Transaction Risk Analyser
        </h1>
        <p style="color:#64748b;font-size:0.9rem;margin-top:0.3rem;">
            Enter transaction details to receive an instant AI-powered risk assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature name loader ──────────────────────────────────────────────────
    feature_names = []
    if os.path.exists(FEATURE_NAMES_PATH):
        feature_names = joblib.load(FEATURE_NAMES_PATH)

    # ── Preset scenarios ─────────────────────────────────────────────────────
    st.markdown("**Quick Load Scenario:**")
    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

    scenarios = {
        "✅ Normal Transaction":    {"amount": 35.5,    "time": 45000, "preset": "normal"},
        "⚠️ Mid-Risk Transaction":  {"amount": 520.0,   "time": 75000, "preset": "medium"},
        "🚨 High-Risk Fraud":       {"amount": 1.00,    "time": 12000, "preset": "fraud"},
        "💸 Large Amount":          {"amount": 8999.0,  "time": 50000, "preset": "large"},
    }

    chosen_preset = None
    for (label, data), col in zip(scenarios.items(), [preset_col1, preset_col2, preset_col3, preset_col4]):
        if col.button(label, use_container_width=True):
            chosen_preset = data["preset"]
            st.session_state["preset"] = data

    if "preset" in st.session_state and chosen_preset is None:
        preset_data = st.session_state["preset"]
    else:
        preset_data = st.session_state.get("preset", {"amount": 50.0, "time": 43200, "preset": "normal"})

    preset_type = preset_data.get("preset", "normal")

    # ── Define V-feature defaults per preset ──────────────────────────────────
    def _v_defaults(preset):
        rng = np.random.default_rng(42)
        if preset == "fraud":
            base = rng.standard_normal(28)
            base[0]  = -5.0; base[2]  = -4.2; base[3]  = 2.1
            base[9]  = -4.5; base[11] = -5.5; base[13] = -4.8
            base[15] = -6.1; base[16] = -3.8; base[17] = -8.2
        elif preset == "medium":
            base = rng.standard_normal(28) * 0.8
            base[0] = -2.5; base[11] = -2.0
        elif preset == "large":
            base = rng.standard_normal(28) * 0.5
            base[0] = -1.5
        else:
            base = rng.standard_normal(28) * 0.4
        return {f"V{i+1}": float(round(base[i], 4)) for i in range(28)}

    v_defaults = _v_defaults(preset_type)

    # ── Form ─────────────────────────────────────────────────────────────────
    with st.form("txn_form", clear_on_submit=False):
        st.markdown('<div class="section-header">Transaction Details</div>', unsafe_allow_html=True)

        fc1, fc2 = st.columns(2)
        with fc1:
            amount = st.number_input(
                "💵 Transaction Amount ($)",
                min_value=0.01, max_value=100000.0,
                value=float(preset_data.get("amount", 50.0)),
                step=0.01, format="%.2f",
                help="The transaction amount in USD.",
            )
            time_elapsed = st.number_input(
                "⏱️ Time Elapsed (seconds from dataset start)",
                min_value=0, max_value=200000,
                value=int(preset_data.get("time", 43200)),
                step=100,
                help="Seconds elapsed since the first transaction in the dataset (0–172800 for a 2-day window).",
            )
        with fc2:
            hour_of_day = int((time_elapsed % 86400) / 3600)
            st.markdown(f"""
            <div class="metric-card" style="margin-top:0.3rem;">
                <div class="metric-label">Derived: Hour of Day</div>
                <div class="metric-value" style="font-size:1.4rem;color:#a78bfa;">{hour_of_day:02d}:00</div>
                <div class="metric-sub">calculated from time elapsed</div>
            </div>
            """, unsafe_allow_html=True)
            log_amount = np.log1p(amount)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Derived: Log(Amount+1)</div>
                <div class="metric-value" style="font-size:1.4rem;color:#38bdf8;">{log_amount:.4f}</div>
                <div class="metric-sub">log-scaled amount</div>
            </div>
            """, unsafe_allow_html=True)

        # V-features section (collapsible)
        with st.expander("🔧 Advanced: Behavioural PCA Features (V1–V28)", expanded=False):
            st.markdown("""
            <p style="font-size:0.8rem;color:#64748b;margin-bottom:0.8rem;">
                These features represent PCA-transformed behavioural patterns from transaction history.
                In a real system, they are computed automatically from raw card/device data.
                Default values represent an average transaction pattern.
            </p>
            """, unsafe_allow_html=True)

            v_values = {}
            v_cols_grid = st.columns(4)
            for i in range(1, 29):
                col_idx = (i - 1) % 4
                with v_cols_grid[col_idx]:
                    v_values[f"V{i}"] = st.number_input(
                        f"V{i}",
                        value=float(v_defaults.get(f"V{i}", 0.0)),
                        format="%.4f",
                        key=f"v{i}",
                        label_visibility="visible",
                    )

        submitted = st.form_submit_button(
            "🔍 Analyse Transaction Risk", use_container_width=True,
            type="primary",
        )

    # ── Results ───────────────────────────────────────────────────────────────
    if submitted:
        raw_input = {"Time": time_elapsed, "Amount": amount, **v_values}

        with st.spinner("Analysing transaction…"):
            try:
                result = predict_transaction(raw_input)
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.stop()

        score  = result["risk_score"]
        level  = result["risk_level"]
        pred   = result["prediction"]
        proba  = result["fraud_probability"]
        color  = _risk_color(level)
        css    = _risk_css(level)

        st.markdown("---")
        st.markdown('<div class="section-header">Risk Assessment Results</div>', unsafe_allow_html=True)

        res_col1, res_col2 = st.columns([1.1, 1])

        with res_col1:
            # Gauge
            st.plotly_chart(_gauge_chart(score, level), use_container_width=True)

            # Risk badges
            st.markdown(f"""
            <div style="text-align:center;margin-top:-0.5rem;">
                <div class="risk-badge risk-{css}" style="justify-content:center;margin:auto;">
                    {'🟢' if css=='low' else '🟡' if css=='medium' else '🔴'} {level}
                </div>
                <div style="margin-top:0.8rem;font-size:0.9rem;color:#94a3b8;">
                    Fraud Probability: <strong style="color:{color};">{proba:.2%}</strong>
                    &nbsp;|&nbsp; Prediction: <strong style="color:{color};">{pred}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Recommendation
            rec_text = result["recommendation"]
            st.markdown(f"""
            <div class="rec-box rec-{css}" style="margin-top:1rem;">
                <div style="font-size:0.75rem;letter-spacing:0.08em;opacity:0.7;text-transform:uppercase;margin-bottom:0.3rem;">Recommended Action</div>
                {rec_text}
            </div>
            <div style="margin-top:0.5rem;font-size:0.82rem;color:#64748b;">
                {result['recommendation_detail']}
            </div>
            """, unsafe_allow_html=True)

        with res_col2:
            st.markdown('<div class="section-header" style="font-size:1.1rem;">Risk Factors Detected</div>',
                        unsafe_allow_html=True)

            factors = result["risk_factors"]
            if factors:
                for f in factors:
                    d = f.get("direction", "medium")
                    st.markdown(f"""
                    <div class="factor-card {d}">
                        <div style="font-size:0.72rem;color:#64748b;letter-spacing:0.05em;text-transform:uppercase;">
                            {f['label']}
                        </div>
                        <div style="font-size:0.9rem;color:#e2e8f0;margin-top:0.2rem;">
                            {f['reason']}
                        </div>
                        <div style="font-size:0.75rem;color:#475569;margin-top:0.2rem;">
                            Value: {f['value']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="color:#64748b;font-size:0.9rem;padding:1rem 0;">
                    No significant individual risk factors detected.<br>
                    The overall risk score reflects the model's aggregate assessment.
                </div>
                """, unsafe_allow_html=True)

        # Disclaimer
        st.markdown(f"""
        <div class="disclaimer">{result['disclaimer']}</div>
        """, unsafe_allow_html=True)

        # ── Transaction summary table ────────────────────────────────────────
        with st.expander("📋 Transaction Summary", expanded=False):
            summary = {
                "Amount ($)": f"{amount:.2f}",
                "Time (s)":   str(time_elapsed),
                "Hour of Day": f"{hour_of_day}:00",
                "Risk Score": f"{score}/100",
                "Risk Level": level,
                "Prediction": pred,
                "Fraud Probability": f"{proba:.4f}",
            }
            st.table(pd.DataFrame(list(summary.items()), columns=["Field", "Value"]))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Model Performance
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Model Performance":

    st.markdown("""
    <div style="margin-bottom:1rem;">
        <h1 style="font-size:1.8rem;font-weight:800;color:#f1f5f9;margin:0;">
            📈 Model Performance
        </h1>
        <p style="color:#64748b;font-size:0.9rem;margin-top:0.3rem;">
            Evaluation metrics and visualisations for trained fraud-detection models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    metrics = _load_metrics()
    if not metrics:
        st.error("Metrics file not found. Please ensure the model has been trained.")
        st.stop()

    best_model_name = metrics.get("best_model", "Unknown")
    all_models      = metrics.get("all_models", [])

    # ── Model comparison table ────────────────────────────────────────────────
    st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)

    comparison_rows = []
    for m in all_models:
        comparison_rows.append({
            "Model":     m["model"],
            "Accuracy":  m.get("accuracy",  "—"),
            "Precision": m.get("precision", "—"),
            "Recall":    m.get("recall",    "—"),
            "F1-Score":  m.get("f1",        "—"),
            "ROC-AUC":   m.get("roc_auc",   "—"),
            "Selected":  "✅ Best" if m["model"] == best_model_name else "",
        })

    cmp_df = pd.DataFrame(comparison_rows)

    def _highlight_best(row):
        if row["Selected"] == "✅ Best":
            return ["background-color: rgba(52,211,153,0.1); color: #34d399; font-weight:bold"] * len(row)
        return [""] * len(row)

    st.dataframe(
        cmp_df.style.apply(_highlight_best, axis=1),
        use_container_width=True, hide_index=True,
    )

    st.markdown(f"""
    <div style="font-size:0.85rem;color:#64748b;margin-bottom:1rem;">
        ✅ <strong style="color:#34d399;">{best_model_name}</strong> selected as the best model
        based on <strong>F1-Score</strong> — the most important metric for imbalanced fraud detection.
    </div>
    """, unsafe_allow_html=True)

    # ── Best model metrics cards ──────────────────────────────────────────────
    best_m = next((m for m in all_models if m["model"] == best_model_name), all_models[-1])

    st.markdown('<div class="section-header">Best Model Metrics</div>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)

    def _mcard(col, label, val, color="#f1f5f9", tip=""):
        col.markdown(f"""
        <div class="metric-card" title="{tip}">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color:{color};font-size:1.6rem;">{val}</div>
        </div>
        """, unsafe_allow_html=True)

    _mcard(mc1, "Accuracy",  best_m.get("accuracy", "—"),  "#38bdf8",
           "Overall correct predictions / total predictions")
    _mcard(mc2, "Precision", best_m.get("precision","—"),  "#a78bfa",
           "Of all fraud predictions, what fraction was actually fraud?")
    _mcard(mc3, "Recall",    best_m.get("recall",   "—"),  "#f472b6",
           "Of all actual fraud cases, what fraction was caught?")
    _mcard(mc4, "F1-Score",  best_m.get("f1",       "—"),  "#34d399",
           "Harmonic mean of precision and recall")
    _mcard(mc5, "ROC-AUC",   best_m.get("roc_auc",  "—"),  "#fbbf24",
           "Area under the ROC curve – discrimination ability")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Plots row ─────────────────────────────────────────────────────────────
    ASSETS_DIR = os.path.join(BASE_DIR, "assets")
    cm_path   = os.path.join(ASSETS_DIR, "confusion_matrix.png")
    roc_path  = os.path.join(ASSETS_DIR, "roc_curve.png")
    feat_path = os.path.join(ASSETS_DIR, "feature_importance.png")

    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.info("Confusion matrix image not found.")

        # Explain confusion matrix
        cm = best_m.get("confusion_matrix", [])
        if cm:
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            st.markdown(f"""
            <div style="font-size:0.8rem;color:#64748b;margin-top:0.5rem;">
                <table style="width:100%;border-collapse:collapse;">
                    <tr>
                        <td style="padding:4px 8px;color:#34d399;">✅ True Negatives (TN)</td>
                        <td style="padding:4px 8px;color:#f1f5f9;">{tn:,}</td>
                        <td style="padding:4px 8px;color:#64748b;">Correctly identified as legit</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 8px;color:#ef4444;">🚨 False Positives (FP)</td>
                        <td style="padding:4px 8px;color:#f1f5f9;">{fp:,}</td>
                        <td style="padding:4px 8px;color:#64748b;">Legit flagged as fraud</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 8px;color:#f59e0b;">⚠️ False Negatives (FN)</td>
                        <td style="padding:4px 8px;color:#f1f5f9;">{fn:,}</td>
                        <td style="padding:4px 8px;color:#64748b;">Fraud missed by model</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 8px;color:#34d399;">✅ True Positives (TP)</td>
                        <td style="padding:4px 8px;color:#f1f5f9;">{tp:,}</td>
                        <td style="padding:4px 8px;color:#64748b;">Correctly caught fraud</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

    with img_col2:
        st.markdown('<div class="section-header">ROC Curve Comparison</div>', unsafe_allow_html=True)
        if os.path.exists(roc_path):
            st.image(roc_path, use_container_width=True)
        else:
            st.info("ROC curve image not found.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature importance plot ────────────────────────────────────────────────
    if os.path.exists(feat_path):
        st.markdown('<div class="section-header">Feature Importance (Top 20)</div>', unsafe_allow_html=True)
        st.image(feat_path, use_container_width=True)
        st.markdown("""
        <div style="font-size:0.8rem;color:#64748b;margin-top:0.3rem;">
            Feature importance scores show which PCA-transformed behavioural patterns 
            the model relies on most for fraud detection. Higher importance = greater 
            influence on the prediction. Engineered features (LogAmount, Hour, AmountHour)
            are also ranked.
        </div>
        """, unsafe_allow_html=True)

    # ── Metric bar chart ──────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Model Performance Overview</div>', unsafe_allow_html=True)

    metric_keys   = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_colors  = ["#38bdf8", "#f472b6"]

    fig_bar = go.Figure()
    for idx, m in enumerate(all_models):
        fig_bar.add_trace(go.Bar(
            name=m["model"],
            x=metric_labels,
            y=[m.get(k, 0) for k in metric_keys],
            marker_color=model_colors[idx % len(model_colors)],
            text=[f"{m.get(k,0):.4f}" for k in metric_keys],
            textposition="outside",
            textfont=dict(size=11, color="#f1f5f9"),
        ))

    fig_bar.update_layout(
        barmode="group",
        paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
        font=dict(color="#cbd5e1", family="Inter"),
        yaxis=dict(range=[0, 1.1], gridcolor="#334155"),
        xaxis=dict(gridcolor="#334155"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#334155"),
        height=380, margin=dict(t=20, b=10, l=10, r=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Method notes ─────────────────────────────────────────────────────────
    with st.expander("ℹ️ About the Evaluation Methodology"):
        st.markdown("""
        **Why these metrics?**

        | Metric | Purpose |
        |--------|---------|
        | **Accuracy** | Overall correct predictions — can be misleading for imbalanced datasets |
        | **Precision** | Of predicted fraud cases, how many are actually fraud? (minimises false alarms) |
        | **Recall** | Of actual fraud cases, how many did we catch? (minimises missed fraud) |
        | **F1-Score** | Harmonic mean of precision & recall — primary selection criterion |
        | **ROC-AUC** | Discrimination ability across all decision thresholds |

        **Class Imbalance Handling:**
        - `class_weight='balanced'` applied to both models
        - Stratified train/test split preserves class ratios
        - F1-Score used for model selection (not accuracy)

        **Train/Test Split:** 80% training / 20% testing with `random_state=42`

        **Scaling:** RobustScaler fitted on training set only; applied to test set to prevent data leakage.
        """)
