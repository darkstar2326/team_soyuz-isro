"""
================================================================================
AI-DRIVEN AUTOMATED CROP TYPE, MOISTURE STRESS DETECTION &
IRRIGATION ADVISORY SYSTEM
Fused Optical & Microwave Satellite Data Architecture

Bharatiya Antariksh Hackathon 2026
================================================================================

ENTRY POINT: Run this file with:
    streamlit run app.py

ARCHITECTURE:
    app.py                  ← Main Streamlit UI (this file)
    pipeline/
        __init__.py
        config.py           ← Centralized paths & constants
        data_ingestion.py   ← Part 1: Data loading & temporal alignment
        feature_engineering.py ← Part 2: Index computation & phenology
        ml_core.py          ← Part 3: ML classifier & validation
        fao56_engine.py     ← Part 4: FAO-56 water budget engine
        visualization.py    ← Chart & map rendering helpers
    data/
        sample_schema/      ← Reference CSV schema files (empty templates)
    exports/                ← Output directory for advisory CSVs/JSONs
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ─── Page Configuration (must be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="CropSat AI — Irrigation Advisory System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a Bug": None,
        "About": "## CropSat AI\nBharatiya Antariksh Hackathon 2026",
    },
)

# ─── Internal Pipeline Imports ─────────────────────────────────────────────────
from pipeline.config import (
    DATASET_PATH, GROUND_TRUTH_PATH, METEO_PATH,
    EXPORT_DIR, APP_VERSION, HACKATHON_NAME,
)
from pipeline.data_ingestion import (
    load_satellite_features, load_ground_truth, load_meteorological_data,
    merge_datasets, temporal_align,
)
from pipeline.feature_engineering import (
    compute_vci, compute_smi, detect_phenology_stage,
    apply_phenology_smoothing,
)
from pipeline.ml_core import (
    train_crop_classifier, evaluate_classifier, predict_crop_types,
)
from pipeline.fao56_engine import (
    compute_etc, compute_water_deficit, generate_irrigation_advisory,
    CROP_KC_TABLE,
)
from pipeline.visualization import (
    plot_ndvi_timeseries, plot_stress_heatmap,
    plot_confusion_matrix_fig, plot_crop_distribution,
    plot_water_deficit_bars, render_folium_map,
)

# ─── Inject Custom CSS ─────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #0a0f1e;
        --bg-card: #111827;
        --bg-card2: #1a2236;
        --accent-green: #00e5a0;
        --accent-blue: #3b82f6;
        --accent-amber: #f59e0b;
        --accent-red: #ef4444;
        --accent-purple: #8b5cf6;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --border: rgba(59,130,246,0.2);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg-primary) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526 0%, #111827 100%) !important;
        border-right: 1px solid var(--border) !important;
    }

    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }

    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.5rem !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(59,130,246,0.4) !important;
    }

    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover { transform: translateY(-3px); }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #3b82f6, #00e5a0);
    }
    .kpi-value {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00e5a0, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: var(--text-secondary);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 6px;
    }
    .kpi-sub {
        font-size: 0.85rem;
        color: var(--accent-amber);
        margin-top: 4px;
        font-weight: 500;
    }

    .alert-critical {
        background: rgba(239,68,68,0.12);
        border: 1px solid rgba(239,68,68,0.4);
        border-left: 4px solid #ef4444;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .alert-warning {
        background: rgba(245,158,11,0.12);
        border: 1px solid rgba(245,158,11,0.4);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .alert-ok {
        background: rgba(0,229,160,0.10);
        border: 1px solid rgba(0,229,160,0.3);
        border-left: 4px solid #00e5a0;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }

    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--text-primary);
        border-bottom: 2px solid var(--border);
        padding-bottom: 8px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(59,130,246,0.2);
        color: #93c5fd;
        border: 1px solid rgba(59,130,246,0.3);
    }

    div[data-testid="stMetric"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-card) !important;
        border-radius: 10px !important;
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
        color: white !important;
    }

    .hero-banner {
        background: linear-gradient(135deg, #0d1526 0%, #1a2236 50%, #0d1526 100%);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 28px 36px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::after {
        content: '🛰️';
        position: absolute;
        right: 40px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 5rem;
        opacity: 0.15;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00e5a0 0%, #3b82f6 50%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }
    .hero-sub {
        color: var(--text-secondary);
        font-size: 0.9rem;
        margin-top: 8px;
    }

    .advisory-card {
        background: var(--bg-card2);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 10px;
        font-size: 0.88rem;
    }

    .stSelectbox label, .stSlider label, .stFileUploader label {
        color: var(--text-secondary) !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="stDataFrame"] {
        background: var(--bg-card) !important;
        border-radius: 12px !important;
    }
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ─── Session State Initialization ─────────────────────────────────────────────
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "df_merged" not in st.session_state:
    st.session_state.df_merged = None
if "model" not in st.session_state:
    st.session_state.model = None
if "predictions" not in st.session_state:
    st.session_state.predictions = None
if "advisories" not in st.session_state:
    st.session_state.advisories = []

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0;'>
        <div style='font-size:2.4rem;'>🛰️</div>
        <div style='font-size:1.1rem; font-weight:800; color:#00e5a0;'>CropSat AI</div>
        <div style='font-size:0.72rem; color:#64748b; margin-top:2px;'>Bharatiya Antariksh Hackathon 2026</div>
    </div>
    <hr style='border-color:rgba(59,130,246,0.2); margin:8px 0 20px;'>
    """, unsafe_allow_html=True)

    st.markdown("**⚙️ Configuration**")
    region = st.selectbox(
        "Geographic Region",
        ["Punjab — NW India", "Haryana", "Uttar Pradesh", "Maharashtra", "Andhra Pradesh", "Custom Region"],
        index=0,
    )
    season = st.selectbox(
        "Crop Season",
        ["Kharif 2025 (Jun–Nov)", "Rabi 2025–26 (Nov–Apr)", "Zaid 2026 (Apr–Jun)"],
        index=0,
    )
    n_trees = st.slider("RF Classifier — n_estimators", 50, 500, 150, 50)
    max_depth = st.slider("RF Classifier — max_depth", 3, 20, 10, 1)

    st.markdown("---")
    st.markdown("**📂 Upload Custom Dataset**")
    uploaded_features = st.file_uploader(
        "Satellite Features CSV",
        type=["csv"],
        key="upload_features",
        help="Upload your multi-spectral + SAR time-series CSV",
    )
    uploaded_labels = st.file_uploader(
        "Ground Truth Labels CSV",
        type=["csv"],
        key="upload_labels",
        help="Upload your crop type ground truth CSV",
    )
    uploaded_meteo = st.file_uploader(
        "Meteorological Data CSV",
        type=["csv"],
        key="upload_meteo",
        help="Upload rainfall, ETo, soil moisture CSV",
    )

    st.markdown("---")
    run_pipeline = st.button("🚀  Run Full Pipeline", use_container_width=True)
    st.markdown(f"""
    <div style='margin-top:24px; font-size:0.7rem; color:#475569; text-align:center;'>
        v{APP_VERSION} &nbsp;|&nbsp; {HACKATHON_NAME}
    </div>
    """, unsafe_allow_html=True)

# ─── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-banner'>
    <div class='hero-title'>AI-Driven Crop Monitoring &<br>Irrigation Advisory System</div>
    <div class='hero-sub'>
        Fused Optical &amp; Microwave Satellite Data Architecture &nbsp;·&nbsp;
        FAO-56 Water Budget Engine &nbsp;·&nbsp; Random Forest Crop Classifier
    </div>
    <div style='margin-top:12px; display:flex; gap:8px; flex-wrap:wrap;'>
        <span class='tag'>Sentinel-1 SAR</span>
        <span class='tag'>Sentinel-2 Optical</span>
        <span class='tag'>MODIS ET</span>
        <span class='tag'>FAO-56</span>
        <span class='tag'>XGBoost / RF</span>
        <span class='tag'>Phenology Tracking</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Main Pipeline Execution ───────────────────────────────────────────────────
if run_pipeline:
    with st.spinner("⚙️  Executing pipeline — loading & preprocessing data…"):
        try:
            # ── Load Data ──────────────────────────────────────────────────────
            if uploaded_features is not None:
                df_features = pd.read_csv(uploaded_features)
            else:
                df_features = load_satellite_features(DATASET_PATH)

            if uploaded_labels is not None:
                df_labels = pd.read_csv(uploaded_labels)
            else:
                df_labels = load_ground_truth(GROUND_TRUTH_PATH)

            if uploaded_meteo is not None:
                df_meteo = pd.read_csv(uploaded_meteo)
            else:
                df_meteo = load_meteorological_data(METEO_PATH)

            # ── Merge & Temporally Align ───────────────────────────────────────
            df_merged = merge_datasets(df_features, df_labels, df_meteo)
            df_merged = temporal_align(df_merged)

            # ── Feature Engineering ────────────────────────────────────────────
            df_merged = compute_vci(df_merged)
            df_merged = compute_smi(df_merged)
            df_merged = apply_phenology_smoothing(df_merged)
            df_merged["phenology_stage"] = df_merged.apply(detect_phenology_stage, axis=1)

            st.session_state.df_merged = df_merged
            st.session_state.data_loaded = True

        except FileNotFoundError as fnf:
            st.session_state.data_loaded = False
            st.warning(
                f"⚠️ Dataset file not found: `{fnf.filename}`. "
                "Please upload your CSV files via the sidebar or configure the paths in `pipeline/config.py`."
            )
            st.stop()
        except Exception as e:
            st.session_state.data_loaded = False
            st.error(f"❌ Data loading error: {e}")
            st.stop()

    with st.spinner("🤖  Training Random Forest Classifier…"):
        try:
            model, X_test, y_test, label_encoder = train_crop_classifier(
                st.session_state.df_merged,
                n_estimators=n_trees,
                max_depth=max_depth,
            )
            st.session_state.model = model
            st.session_state.label_encoder = label_encoder
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test

            preds, metrics = evaluate_classifier(model, X_test, y_test, label_encoder)
            st.session_state.predictions = preds
            st.session_state.metrics = metrics

        except Exception as e:
            st.error(f"❌ ML training error: {e}")
            st.stop()

    with st.spinner("💧  Running FAO-56 Water Budget Engine…"):
        try:
            df_advisory = st.session_state.df_merged.copy()
            # attach predicted crop labels for fields in test set
            df_advisory = predict_crop_types(
                df_advisory, model,
                st.session_state.label_encoder,
            )
            df_advisory = compute_etc(df_advisory)
            df_advisory = compute_water_deficit(df_advisory)
            advisories   = generate_irrigation_advisory(df_advisory)
            st.session_state.advisories = advisories
            st.session_state.df_advisory = df_advisory

        except Exception as e:
            st.error(f"❌ FAO-56 engine error: {e}")
            st.stop()

    st.success("✅ Pipeline completed successfully!")

# ─── Dashboard Tabs ────────────────────────────────────────────────────────────
tab_overview, tab_classify, tab_phenology, tab_advisory, tab_export = st.tabs([
    "📊  Overview & KPIs",
    "🌾  Crop Classification",
    "🌿  Phenology & Stress",
    "💧  Irrigation Advisory",
    "📤  Export",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW & KPIs
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    if not st.session_state.data_loaded:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#64748b;'>
            <div style='font-size:3.5rem; margin-bottom:16px;'>🛰️</div>
            <div style='font-size:1.2rem; font-weight:600; color:#94a3b8;'>No Data Loaded Yet</div>
            <div style='font-size:0.9rem; margin-top:8px;'>
                Upload your dataset files via the sidebar and click <strong style='color:#3b82f6;'>Run Full Pipeline</strong> to begin analysis.
            </div>
            <div style='margin-top:24px; font-size:0.82rem; color:#475569;'>
                Expecting: Satellite Features CSV · Ground Truth CSV · Meteorological CSV
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df = st.session_state.df_merged
        adv = st.session_state.advisories
        metrics = st.session_state.metrics

        # ── KPI Row ────────────────────────────────────────────────────────────
        n_fields        = df["field_id"].nunique() if "field_id" in df.columns else len(df)
        urgent_fields   = sum(1 for a in adv if a.get("urgency") == "CRITICAL")
        avg_deficit     = df["water_deficit_mm"].mean() if "water_deficit_mm" in df.columns else 0
        kappa           = metrics.get("kappa", 0)
        accuracy        = metrics.get("accuracy", 0)
        critical_pct    = (urgent_fields / max(n_fields, 1)) * 100

        c1, c2, c3, c4, c5 = st.columns(5)
        kpi_data = [
            (c1, str(n_fields),         "Total Fields",          "Monitored parcels"),
            (c2, str(urgent_fields),    "Critical Alerts",       f"{critical_pct:.0f}% of fields"),
            (c3, f"{avg_deficit:.1f}mm","Avg Water Deficit",     "Last 8-day window"),
            (c4, f"{accuracy*100:.1f}%","Classifier Accuracy",   f"κ = {kappa:.3f}"),
            (c5, f"{len(adv)}",         "Active Advisories",     "Pending irrigation"),
        ]
        for col, val, label, sub in kpi_data:
            with col:
                st.markdown(f"""
                <div class='kpi-card'>
                    <div class='kpi-value'>{val}</div>
                    <div class='kpi-label'>{label}</div>
                    <div class='kpi-sub'>{sub}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Alert Feed + Crop Distribution ────────────────────────────────────
        col_alerts, col_dist = st.columns([1, 1])

        with col_alerts:
            st.markdown("<div class='section-header'>🚨 Live Alert Feed</div>", unsafe_allow_html=True)
            if adv:
                for a in adv[:10]:
                    css_cls = "alert-critical" if a["urgency"] == "CRITICAL" else (
                        "alert-warning" if a["urgency"] == "WARNING" else "alert-ok"
                    )
                    icon = "🔴" if a["urgency"] == "CRITICAL" else ("🟡" if a["urgency"] == "WARNING" else "🟢")
                    st.markdown(f"""
                    <div class='{css_cls}'>
                        {icon} <strong>{a['field_id']}</strong> — {a['crop_type']} |
                        <em>{a['stage']}</em><br>
                        <span style='color:#cbd5e1;'>{a['message']}</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No active alerts generated.")

        with col_dist:
            st.markdown("<div class='section-header'>🌾 Crop Type Distribution</div>", unsafe_allow_html=True)
            if "predicted_crop" in st.session_state.df_advisory.columns:
                fig_dist = plot_crop_distribution(st.session_state.df_advisory)
                st.plotly_chart(fig_dist, use_container_width=True, config={"displayModeBar": False})

        # ── Recent Data Preview ────────────────────────────────────────────────
        st.markdown("<div class='section-header'>📋 Merged Dataset Preview</div>", unsafe_allow_html=True)
        show_cols = [c for c in [
            "field_id", "date", "ndvi", "ndwi", "vv_db", "vh_db",
            "vci", "smi", "phenology_stage", "soil_moisture_pct",
            "rainfall_mm", "eto_mm", "water_deficit_mm"
        ] if c in df.columns]
        st.dataframe(
            df[show_cols].tail(50).style.background_gradient(
                subset=[c for c in ["vci", "smi", "water_deficit_mm"] if c in show_cols],
                cmap="RdYlGn",
            ),
            use_container_width=True,
            height=320,
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: CROP CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_classify:
    if not st.session_state.data_loaded:
        st.info("Run the pipeline first to view classification results.")
    else:
        st.markdown("<div class='section-header'>🤖 Random Forest Classifier Results</div>",
                    unsafe_allow_html=True)
        metrics = st.session_state.metrics

        m1, m2, m3, m4 = st.columns(4)
        metric_items = [
            (m1, f"{metrics.get('accuracy',0)*100:.2f}%", "Overall Accuracy", "delta_color"),
            (m2, f"{metrics.get('precision',0)*100:.2f}%","Weighted Precision", "off"),
            (m3, f"{metrics.get('recall',0)*100:.2f}%",  "Weighted Recall",   "off"),
            (m4, f"{metrics.get('kappa',0):.4f}",        "Cohen's Kappa (κ)", "off"),
        ]
        for col, val, label, _ in metric_items:
            with col:
                st.metric(label=label, value=val)

        col_cm, col_fi = st.columns([1.1, 0.9])
        with col_cm:
            st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
            fig_cm = plot_confusion_matrix_fig(
                metrics["confusion_matrix"],
                metrics["class_names"],
            )
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

        with col_fi:
            st.markdown("<div class='section-header'>Feature Importance</div>", unsafe_allow_html=True)
            if hasattr(st.session_state.model, "feature_importances_"):
                fi = st.session_state.metrics.get("feature_importance_df")
                if fi is not None:
                    import plotly.express as px
                    fig_fi = px.bar(
                        fi.head(15),
                        x="importance", y="feature",
                        orientation="h",
                        color="importance",
                        color_continuous_scale="viridis",
                        template="plotly_dark",
                        title="Top 15 Feature Importances",
                    )
                    fig_fi.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(autorange="reversed"),
                        coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div class='section-header'>Per-Class Classification Report</div>",
                    unsafe_allow_html=True)
        if "report_df" in metrics:
            st.dataframe(
                metrics["report_df"].style.background_gradient(cmap="Blues"),
                use_container_width=True,
            )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: PHENOLOGY & STRESS
# ══════════════════════════════════════════════════════════════════════════════
with tab_phenology:
    if not st.session_state.data_loaded:
        st.info("Run the pipeline first to view phenology results.")
    else:
        df = st.session_state.df_merged

        col_ts, col_hm = st.columns([1.2, 0.8])

        with col_ts:
            st.markdown("<div class='section-header'>📈 NDVI · SAR Ratio · Soil Moisture Time-Series</div>",
                        unsafe_allow_html=True)
            # Field selector
            fields = df["field_id"].unique() if "field_id" in df.columns else [0]
            sel_field = st.selectbox("Select Field ID", fields, key="ts_field")
            fig_ts = plot_ndvi_timeseries(df, field_id=sel_field)
            st.plotly_chart(fig_ts, use_container_width=True, config={"displayModeBar": False})

        with col_hm:
            st.markdown("<div class='section-header'>🌡️ Moisture Stress Heatmap</div>",
                        unsafe_allow_html=True)
            fig_hm = plot_stress_heatmap(df)
            st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div class='section-header'>🌿 Phenology Stage Distribution</div>",
                    unsafe_allow_html=True)
        if "phenology_stage" in df.columns:
            import plotly.express as px
            stage_counts = df.groupby(["field_id", "phenology_stage"]).size().reset_index(name="count")
            fig_stage = px.bar(
                stage_counts,
                x="field_id", y="count", color="phenology_stage",
                barmode="stack",
                template="plotly_dark",
                color_discrete_map={
                    "Sowing/Establishment": "#3b82f6",
                    "Vegetative":           "#00e5a0",
                    "Critical Flowering":   "#f59e0b",
                    "Maturity/Harvest":     "#ef4444",
                },
                title="Phenological Stage Distribution per Field",
            )
            fig_stage.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_stage, use_container_width=True, config={"displayModeBar": False})

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: IRRIGATION ADVISORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_advisory:
    if not st.session_state.data_loaded:
        st.info("Run the pipeline first to view irrigation advisories.")
    else:
        adv = st.session_state.advisories
        df_adv = st.session_state.df_advisory

        col_a, col_b = st.columns([1, 1])

        with col_a:
            st.markdown("<div class='section-header'>💧 Water Deficit by Field</div>",
                        unsafe_allow_html=True)
            fig_def = plot_water_deficit_bars(df_adv)
            st.plotly_chart(fig_def, use_container_width=True, config={"displayModeBar": False})

        with col_b:
            st.markdown("<div class='section-header'>📋 Field Advisory Details</div>",
                        unsafe_allow_html=True)
            if adv:
                adv_df = pd.DataFrame(adv)
                urgency_filter = st.multiselect(
                    "Filter by Urgency",
                    ["CRITICAL", "WARNING", "OK"],
                    default=["CRITICAL", "WARNING"],
                    key="adv_filter",
                )
                filtered = adv_df[adv_df["urgency"].isin(urgency_filter)]
                st.dataframe(filtered, use_container_width=True, height=400)

        st.markdown("---")
        st.markdown("<div class='section-header'>📝 Detailed Irrigation Directives</div>",
                    unsafe_allow_html=True)

        if adv:
            for a in adv:
                icon = "🔴" if a["urgency"] == "CRITICAL" else ("🟡" if a["urgency"] == "WARNING" else "🟢")
                color = "#ef4444" if a["urgency"] == "CRITICAL" else (
                    "#f59e0b" if a["urgency"] == "WARNING" else "#00e5a0"
                )
                st.markdown(f"""
                <div class='advisory-card' style='border-left:4px solid {color};'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <strong style='color:{color};'>{icon} {a['field_id']}</strong>
                        <span class='tag' style='background:rgba(0,0,0,0.3);'>{a['urgency']}</span>
                    </div>
                    <div style='margin-top:6px; color:#94a3b8; font-size:0.82rem;'>
                        Crop: <strong style='color:#f1f5f9;'>{a['crop_type']}</strong> &nbsp;|&nbsp;
                        Stage: <strong style='color:#f1f5f9;'>{a['stage']}</strong> &nbsp;|&nbsp;
                        ETc: <strong style='color:#f1f5f9;'>{a['etc_mm']:.1f} mm</strong> &nbsp;|&nbsp;
                        Deficit: <strong style='color:{color};'>{a['deficit_mm']:.1f} mm</strong>
                    </div>
                    <div style='margin-top:8px; font-size:0.9rem;'>{a['message']}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No advisory data available. Run the pipeline to generate advisories.")

        # ── Map View ───────────────────────────────────────────────────────────
        if "latitude" in df_adv.columns and "longitude" in df_adv.columns:
            st.markdown("---")
            st.markdown("<div class='section-header'>🗺️ Field Map — Deficit Overlay</div>",
                        unsafe_allow_html=True)
            folium_html = render_folium_map(df_adv)
            st.components.v1.html(folium_html, height=500, scrolling=False)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5: EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_export:
    st.markdown("<div class='section-header'>📤 Export Irrigation Advisory Data</div>",
                unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.info("Run the pipeline first to export results.")
    else:
        adv = st.session_state.advisories
        df_adv = st.session_state.df_advisory

        col_e1, col_e2, col_e3 = st.columns(3)

        with col_e1:
            st.markdown("#### 📄 Advisory JSON")
            st.markdown("Field-level irrigation advisory with urgency classification and FAO-56 metrics.")
            if adv:
                json_str = json.dumps(adv, indent=2, default=str)
                st.download_button(
                    "⬇️  Download advisory.json",
                    data=json_str,
                    file_name=f"irrigation_advisory_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    use_container_width=True,
                )

        with col_e2:
            st.markdown("#### 📊 Full Advisory CSV")
            st.markdown("Tabular export of advisory data — all fields, all metrics.")
            if adv:
                adv_csv = pd.DataFrame(adv).to_csv(index=False)
                st.download_button(
                    "⬇️  Download advisory.csv",
                    data=adv_csv,
                    file_name=f"irrigation_advisory_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with col_e3:
            st.markdown("#### 🧮 Processed Dataset CSV")
            st.markdown("Full merged & engineered dataset with all indices, VCI, SMI, and phenology.")
            csv_data = df_adv.to_csv(index=False)
            st.download_button(
                "⬇️  Download full_dataset.csv",
                data=csv_data,
                file_name=f"cropsat_full_dataset_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("#### 📋 Export Preview")
        if adv:
            st.dataframe(pd.DataFrame(adv), use_container_width=True)

        # ── Save locally ───────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 💾 Save to Local Exports Directory")
        if st.button("💾  Save Advisory to exports/ folder", use_container_width=True):
            os.makedirs(EXPORT_DIR, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            json_path = os.path.join(EXPORT_DIR, f"advisory_{ts}.json")
            csv_path  = os.path.join(EXPORT_DIR, f"advisory_{ts}.csv")
            with open(json_path, "w") as f:
                json.dump(adv, f, indent=2, default=str)
            pd.DataFrame(adv).to_csv(csv_path, index=False)
            st.success(f"✅ Saved to:\n- `{json_path}`\n- `{csv_path}`")
