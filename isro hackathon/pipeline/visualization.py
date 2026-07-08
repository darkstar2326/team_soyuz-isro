"""
================================================================================
pipeline/visualization.py
CropSat AI — Part 5: Visualization & Chart Rendering Helpers
================================================================================

RESPONSIBILITIES:
    • Produce high-quality, dark-themed Plotly charts for the Streamlit UI.
    • Render Folium maps for geospatial field-level deficit overlays.
    • All chart functions accept DataFrames and return Plotly Figure objects
      or HTML strings (for Folium) — keeping all viz logic out of app.py.

CHART CATALOGUE:
    plot_ndvi_timeseries()      — Multi-axis NDVI / SAR / Soil moisture time-series
    plot_stress_heatmap()       — Field × Date moisture stress grid
    plot_confusion_matrix_fig() — Interactive confusion matrix heatmap
    plot_crop_distribution()    — Donut chart of crop class distribution
    plot_water_deficit_bars()   — Horizontal bar chart of field-level deficits
    render_folium_map()         — Interactive Folium map with deficit popups
================================================================================
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# ── Shared dark theme template ─────────────────────────────────────────────────
_LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(
        bgcolor="rgba(17,24,39,0.8)",
        bordercolor="rgba(59,130,246,0.3)",
        borderwidth=1,
    ),
)

# ── Phenology stage colours ────────────────────────────────────────────────────
STAGE_COLORS = {
    "Sowing/Establishment": "#3b82f6",
    "Vegetative":           "#00e5a0",
    "Critical Flowering":   "#f59e0b",
    "Maturity/Harvest":     "#ef4444",
    "Unknown":              "#64748b",
}

# ── Urgency colours ───────────────────────────────────────────────────────────
URGENCY_COLORS = {
    "CRITICAL": "#ef4444",
    "WARNING":  "#f59e0b",
    "OK":       "#00e5a0",
}


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — NDVI / SAR / Soil Moisture Time-Series (multi-axis)
# ══════════════════════════════════════════════════════════════════════════════

def plot_ndvi_timeseries(
    df: pd.DataFrame,
    field_id: Optional[str] = None,
) -> go.Figure:
    """
    Render a multi-axis time-series chart for a single field showing:
        · Primary Y (left)   : NDVI (raw + smoothed) and VCI
        · Secondary Y (right): SAR VH/VV ratio and Soil Moisture %
        · Shaded Kc bands    : Background shading by phenology stage

    Parameters
    ----------
    df       : pd.DataFrame — Full merged dataset
    field_id : str | None   — If None, uses the first field in df

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if field_id is None:
        field_id = df["field_id"].iloc[0]

    fdf = df[df["field_id"] == field_id].sort_values("date").copy()

    if fdf.empty:
        return go.Figure().update_layout(
            title="No data for selected field", **_LAYOUT_DEFAULTS
        )

    fig = make_subplots(
        specs=[[{"secondary_y": True}]],
        subplot_titles=[f"Time-Series Analysis — Field: {field_id}"],
    )

    # ── Phenology stage background shading ────────────────────────────────────
    if "phenology_stage" in fdf.columns and "date" in fdf.columns:
        stage_changes = fdf[["date", "phenology_stage"]].drop_duplicates("phenology_stage", keep="first")
        for i, srow in stage_changes.iterrows():
            stage = srow["phenology_stage"]
            color = STAGE_COLORS.get(stage, "#64748b")
            x0 = srow["date"]
            # Find end of this stage block
            next_rows = fdf[fdf["date"] > x0]
            x1 = next_rows["date"].iloc[0] if not next_rows.empty else fdf["date"].iloc[-1]
            fig.add_vrect(
                x0=x0, x1=x1,
                fillcolor=color, opacity=0.06, line_width=0,
                annotation_text=stage.split("/")[0],
                annotation_position="top left",
                annotation_font_size=9,
                annotation_font_color=color,
            )

    x_dates = fdf["date"]

    # ── NDVI raw ──────────────────────────────────────────────────────────────
    if "ndvi" in fdf.columns:
        fig.add_trace(go.Scatter(
            x=x_dates, y=fdf["ndvi"],
            name="NDVI (raw)", mode="markers+lines",
            marker=dict(size=4, color="#64748b"),
            line=dict(color="#64748b", width=1, dash="dot"),
            opacity=0.7,
        ), secondary_y=False)

    # ── Smoothed NDVI ─────────────────────────────────────────────────────────
    if "smoothed_ndvi" in fdf.columns:
        fig.add_trace(go.Scatter(
            x=x_dates, y=fdf["smoothed_ndvi"],
            name="NDVI (smoothed)", mode="lines",
            line=dict(color="#00e5a0", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0,229,160,0.07)",
        ), secondary_y=False)

    # ── VCI ───────────────────────────────────────────────────────────────────
    if "vci" in fdf.columns:
        fig.add_trace(go.Scatter(
            x=x_dates, y=fdf["vci"] / 100.0,   # normalise to [0,1] for same axis
            name="VCI (÷100)", mode="lines",
            line=dict(color="#8b5cf6", width=1.8, dash="dash"),
        ), secondary_y=False)

    # ── SAR VH/VV Ratio ───────────────────────────────────────────────────────
    if "vh_vv_ratio" in fdf.columns:
        fig.add_trace(go.Scatter(
            x=x_dates, y=fdf["vh_vv_ratio"],
            name="SAR VH/VV Ratio", mode="lines",
            line=dict(color="#f59e0b", width=2),
        ), secondary_y=True)

    # ── Soil Moisture % ───────────────────────────────────────────────────────
    if "soil_moisture_pct" in fdf.columns:
        fig.add_trace(go.Scatter(
            x=x_dates, y=fdf["soil_moisture_pct"],
            name="Soil Moisture (%)", mode="lines",
            line=dict(color="#3b82f6", width=2),
            fill="tozeroy",
            fillcolor="rgba(59,130,246,0.05)",
        ), secondary_y=True)

    # ── Critical moisture threshold line ──────────────────────────────────────
    fig.add_hline(
        y=30, secondary_y=True,
        line=dict(color="#ef4444", width=1.2, dash="longdash"),
        annotation_text="Stress Threshold (30%)",
        annotation_position="bottom right",
        annotation_font_color="#ef4444",
    )

    fig.update_layout(
        title=f"Field {field_id} — Temporal Crop & Moisture Profile",
        xaxis_title="Date",
        hovermode="x unified",
        **_LAYOUT_DEFAULTS,
    )
    fig.update_yaxes(title_text="NDVI / VCI (norm.)", secondary_y=False,
                     range=[-0.05, 1.05], gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(title_text="SAR Ratio / Soil Moisture (%)", secondary_y=True,
                     gridcolor="rgba(255,255,255,0.02)")

    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — MOISTURE STRESS HEATMAP (Field × Date)
# ══════════════════════════════════════════════════════════════════════════════

def plot_stress_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Render a field × date heatmap showing SMI (Soil Moisture Index) values.
    Low values (red) indicate stress; high values (green) indicate adequate moisture.

    Parameters
    ----------
    df : pd.DataFrame — Must contain: field_id, date, smi

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if "smi" not in df.columns or df.empty:
        return go.Figure().update_layout(
            title="SMI data not available", **_LAYOUT_DEFAULTS
        )

    # Pivot: rows=field, cols=date
    pivot = df.pivot_table(index="field_id", columns="date", values="smi", aggfunc="mean")
    pivot.columns = [str(c)[:10] if hasattr(c, "strftime") else str(c)[:10]
                     for c in pivot.columns]

    # Limit for readability
    if pivot.shape[1] > 30:
        pivot = pivot.iloc[:, -30:]
    if pivot.shape[0] > 40:
        pivot = pivot.iloc[:40, :]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=[str(f) for f in pivot.index.tolist()],
        colorscale=[
            [0.0,  "#ef4444"],   # Critical dry — red
            [0.35, "#f59e0b"],   # Stress — amber
            [0.60, "#00e5a0"],   # Adequate — green
            [1.0,  "#3b82f6"],   # Wet — blue
        ],
        zmin=0, zmax=100,
        colorbar=dict(
            title="SMI (%)",
            thickness=14,
            tickfont=dict(color="#94a3b8"),
        ),
        hovertemplate="<b>Field:</b> %{y}<br><b>Date:</b> %{x}<br><b>SMI:</b> %{z:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        title="Soil Moisture Index (SMI) Heatmap — All Fields",
        xaxis=dict(title="Date", tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(title="Field ID", tickfont=dict(size=9)),
        **_LAYOUT_DEFAULTS,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix_fig(
    cm: "np.ndarray",
    class_names: List[str],
) -> go.Figure:
    """
    Render an annotated confusion matrix as an interactive Plotly heatmap.

    Parameters
    ----------
    cm           : np.ndarray   — Confusion matrix from sklearn
    class_names  : List[str]    — Ordered list of class labels

    Returns
    -------
    plotly.graph_objects.Figure
    """
    # Normalise for colour scaling (row-wise recall)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    text_labels = [
        [f"{cm[i][j]}<br>({cm_norm[i][j]*100:.1f}%)" for j in range(len(class_names))]
        for i in range(len(class_names))
    ]

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        text=text_labels,
        texttemplate="%{text}",
        textfont=dict(size=10, color="white"),
        colorscale="Blues",
        zmin=0, zmax=1,
        showscale=True,
        colorbar=dict(title="Recall", tickfont=dict(color="#94a3b8")),
        hovertemplate="<b>True:</b> %{y}<br><b>Pred:</b> %{x}<br><b>Recall:</b> %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        title="Confusion Matrix (normalised by true class)",
        xaxis=dict(title="Predicted Label", tickangle=-25),
        yaxis=dict(title="True Label", autorange="reversed"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — CROP DISTRIBUTION DONUT
# ══════════════════════════════════════════════════════════════════════════════

def plot_crop_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Render a donut/pie chart of predicted (or actual) crop type distribution.

    Parameters
    ----------
    df : pd.DataFrame — Must contain: predicted_crop OR crop_type

    Returns
    -------
    plotly.graph_objects.Figure
    """
    col = "predicted_crop" if "predicted_crop" in df.columns else "crop_type"

    if col not in df.columns:
        return go.Figure().update_layout(title="Crop column not found", **_LAYOUT_DEFAULTS)

    # Aggregate to field level (one crop per field)
    counts = df.drop_duplicates(subset=["field_id"])[col].value_counts().reset_index()
    counts.columns = ["crop", "count"]

    PALETTE = [
        "#00e5a0", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6",
        "#06b6d4", "#84cc16", "#f97316", "#ec4899", "#14b8a6",
    ]

    fig = go.Figure(go.Pie(
        labels=counts["crop"],
        values=counts["count"],
        hole=0.55,
        marker=dict(colors=PALETTE[:len(counts)],
                    line=dict(color="#0a0f1e", width=2)),
        textfont=dict(size=11),
        hovertemplate="<b>%{label}</b><br>Fields: %{value}<br>Share: %{percent}<extra></extra>",
    ))

    layout_args = _LAYOUT_DEFAULTS.copy()
    layout_args["margin"] = dict(l=0, r=0, t=40, b=0)

    fig.update_layout(
        title=f"Crop Distribution ({df['field_id'].nunique()} fields)",
        annotations=[dict(
            text=f"{df['field_id'].nunique()}<br>Fields",
            x=0.5, y=0.5,
            font=dict(size=14, color="#f1f5f9", family="Inter"),
            showarrow=False,
        )],
        **layout_args,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — WATER DEFICIT BARS
# ══════════════════════════════════════════════════════════════════════════════

def plot_water_deficit_bars(df: pd.DataFrame) -> go.Figure:
    """
    Render a horizontal bar chart showing the latest 8-day water deficit
    for each field, colour-coded by urgency level.

    Parameters
    ----------
    df : pd.DataFrame — Must contain: field_id, water_deficit_mm, date

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if "water_deficit_mm" not in df.columns or df.empty:
        return go.Figure().update_layout(title="Deficit data not available", **_LAYOUT_DEFAULTS)

    # Latest observation per field
    latest = df.sort_values("date").groupby("field_id").last().reset_index()
    latest = latest.sort_values("water_deficit_mm", ascending=True)

    # Urgency colour per bar
    from .config import DEFICIT_CRITICAL_MM, DEFICIT_WARNING_MM

    def _bar_color(d: float) -> str:
        if d > DEFICIT_CRITICAL_MM:
            return "#ef4444"
        elif d > DEFICIT_WARNING_MM:
            return "#f59e0b"
        else:
            return "#00e5a0"

    colors = [_bar_color(d) for d in latest["water_deficit_mm"]]
    crop_col = "predicted_crop" if "predicted_crop" in latest.columns else "crop_type"

    fig = go.Figure(go.Bar(
        x=latest["water_deficit_mm"],
        y=[str(f) for f in latest["field_id"]],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[
            f"{d:.1f} mm — {c}"
            for d, c in zip(
                latest["water_deficit_mm"],
                latest.get(crop_col, [""] * len(latest)),
            )
        ],
        textposition="outside",
        textfont=dict(size=9, color="#94a3b8"),
        hovertemplate="<b>%{y}</b><br>Deficit: %{x:.1f} mm<extra></extra>",
    ))

    fig.add_vline(
        x=DEFICIT_CRITICAL_MM,
        line=dict(color="#ef4444", dash="dash", width=1.5),
        annotation_text="Critical",
        annotation_font_color="#ef4444",
    )
    fig.add_vline(
        x=DEFICIT_WARNING_MM,
        line=dict(color="#f59e0b", dash="dot", width=1.5),
        annotation_text="Warning",
        annotation_font_color="#f59e0b",
    )

    n = len(latest)
    height = max(300, n * 26)

    fig.update_layout(
        title="8-Day Water Deficit by Field (mm)",
        xaxis=dict(title="Net Deficit (mm)", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Field ID", tickfont=dict(size=9)),
        height=height,
        **_LAYOUT_DEFAULTS,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — FOLIUM INTERACTIVE MAP
# ══════════════════════════════════════════════════════════════════════════════

def render_folium_map(df: pd.DataFrame) -> str:
    """
    Render an interactive Folium map with field markers colour-coded by
    water deficit urgency, with rich popup tooltips.

    Requires: latitude, longitude, water_deficit_mm columns in df.

    Returns
    -------
    str
        Raw HTML string of the rendered Folium map.
        Call st.components.v1.html(html_string, height=500) to display.
    """
    try:
        import folium
        from folium.plugins import MarkerCluster
    except ImportError:
        logger.warning("folium not installed — map rendering disabled. "
                       "Install via: pip install folium")
        return "<p style='color:#94a3b8;'>Install folium to enable map view: pip install folium</p>"

    if "latitude" not in df.columns or "longitude" not in df.columns:
        return "<p style='color:#94a3b8;'>latitude/longitude columns not found in dataset. Map unavailable.</p>"

    from .config import DEFICIT_CRITICAL_MM, DEFICIT_WARNING_MM

    df_map = df.sort_values("date").groupby("field_id").last().reset_index()
    df_map = df_map.dropna(subset=["latitude", "longitude"])

    if df_map.empty:
        return "<p>No valid lat/lon data available for mapping.</p>"

    center_lat = df_map["latitude"].mean()
    center_lon = df_map["longitude"].mean()

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="CartoDB dark_matter",
        prefer_canvas=True,
    )

    cluster = MarkerCluster().add_to(m)
    crop_col = "predicted_crop" if "predicted_crop" in df_map.columns else "crop_type"

    for _, row in df_map.iterrows():
        deficit = float(row.get("water_deficit_mm", 0.0))
        if deficit > DEFICIT_CRITICAL_MM:
            color, icon_name = "#ef4444", "warning-sign"
        elif deficit > DEFICIT_WARNING_MM:
            color, icon_name = "#f59e0b", "cloud"
        else:
            color, icon_name = "#00e5a0", "leaf"

        crop  = str(row.get(crop_col, "Unknown"))
        stage = str(row.get("phenology_stage", "—"))
        irr   = float(row.get("irrigation_needed_mm", 0.0))

        popup_html = f"""
        <div style='font-family:Inter,sans-serif; font-size:12px; min-width:200px;'>
            <b style='font-size:14px; color:{color};'>Field: {row['field_id']}</b><br>
            <hr style='margin:4px 0; border-color:#334155;'>
            <b>Crop:</b> {crop}<br>
            <b>Stage:</b> {stage}<br>
            <b>Deficit:</b> <span style='color:{color}; font-weight:bold;'>{deficit:.1f} mm</span><br>
            <b>Irrigation:</b> {irr:.1f} mm needed<br>
            <b>Soil Moisture:</b> {row.get('soil_moisture_pct', '—'):.1f}%<br>
            <b>ETc:</b> {row.get('etc_mm', '—'):.1f} mm
        </div>
        """

        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=10,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"Field {row['field_id']} | Deficit: {deficit:.1f} mm",
        ).add_to(cluster)

    # ── Legend ─────────────────────────────────────────────────────────────────
    legend_html = """
    <div style='position:fixed; bottom:30px; left:30px; z-index:1000;
                background:rgba(17,24,39,0.92); border:1px solid #334155;
                border-radius:10px; padding:12px 16px; font-family:Inter,sans-serif;
                font-size:12px; color:#f1f5f9;'>
        <b>Water Deficit</b><br>
        <span style='color:#ef4444;'>● CRITICAL</span> &gt; 30 mm<br>
        <span style='color:#f59e0b;'>● WARNING</span>  8–30 mm<br>
        <span style='color:#00e5a0;'>● ADEQUATE</span> &lt; 8 mm
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    return m._repr_html_()
