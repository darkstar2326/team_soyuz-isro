"""
================================================================================
pipeline/feature_engineering.py
CropSat AI — Part 2: Feature Engineering & Agronomic Extraction
================================================================================

RESPONSIBILITIES:
    • Compute agronomic remote sensing indices (VCI, SMI) from raw bands.
    • Apply Savitzky-Golay / moving-average smoothing to NDVI time-series
      for robust phenology extraction.
    • Classify each observation into one of four phenological growth stages
      using smoothed NDVI thresholds + DOY seasonality.

REFERENCES:
    · Kogan (1995) — Vegetation Condition Index (VCI)
    · FAO Irrigation and Drainage Paper No. 56 — Crop coefficients
    · Chen et al. (2004) — Double-logistic NDVI reconstruction
    · Jönsson & Eklundh (2004) — TIMESAT phenology extraction
================================================================================
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd

from .config import (
    PHENOLOGY_THRESHOLDS,
    SMOOTHING_WINDOW_DAYS,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 2.1  VEGETATION CONDITION INDEX (VCI)
# ══════════════════════════════════════════════════════════════════════════════

def compute_vci(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Vegetation Condition Index (VCI) per field, per DOY window.

    Formula (Kogan, 1995):
        VCI = (NDVI − NDVI_min) / (NDVI_max − NDVI_min) × 100

    Where NDVI_min and NDVI_max are the multi-year historical extremes for
    the same Day-of-Year ± 8-day window.  In the absence of multi-year
    historical archives, the historical min/max is approximated from the
    available data range within each field's entire time-series.

    Interpretation:
        VCI < 35  → Severe drought / vegetation stress
        35–50     → Moderate stress
        50–70     → Near-normal vegetation
        > 70      → Good to excellent vegetation condition

    Parameters
    ----------
    df : pd.DataFrame — Must contain columns: field_id, ndvi

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new column `vci` (0–100 float).
    """
    logger.info("Computing Vegetation Condition Index (VCI) …")
    vci_parts = []

    for field_id, grp in df.groupby("field_id", sort=False):
        ndvi_min = grp["ndvi"].min()
        ndvi_max = grp["ndvi"].max()
        denom    = ndvi_max - ndvi_min

        if denom < 1e-6:
            # Constant NDVI — no variability → VCI set to 50 (neutral)
            grp = grp.copy()
            grp["vci"] = 50.0
        else:
            grp = grp.copy()
            grp["vci"] = ((grp["ndvi"] - ndvi_min) / denom * 100.0).clip(0, 100)

        vci_parts.append(grp)

    df_out = pd.concat(vci_parts, ignore_index=True)
    logger.info(f"  VCI computed — mean={df_out['vci'].mean():.1f}, std={df_out['vci'].std():.1f}")
    return df_out


# ══════════════════════════════════════════════════════════════════════════════
# 2.2  SOIL MOISTURE INDEX (SMI)
# ══════════════════════════════════════════════════════════════════════════════

def compute_smi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Soil Moisture Index (SMI) from volumetric soil moisture.

    Formula:
        SMI = (SM − SM_wilting) / (SM_field_capacity − SM_wilting) × 100

    Where:
        SM_wilting        ≈ 10% (permanent wilting point, loamy soil)
        SM_field_capacity ≈ 35% (field capacity, loamy soil)

    These defaults are appropriate for Indo-Gangetic Plain alluvial soils.
    If you have field-specific soil texture data, override WP and FC
    via the SOIL_WP_PCT and SOIL_FC_PCT constants below.

    SMI Interpretation:
        SMI < 20  → Critically dry / severe moisture stress
        20–40     → Below field capacity — irrigation recommended
        40–70     → Adequate moisture
        > 70      → Near-saturated / potential waterlogging

    Parameters
    ----------
    df : pd.DataFrame — Must contain column: soil_moisture_pct

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new column `smi` (0–100 float).
    """
    logger.info("Computing Soil Moisture Index (SMI) …")

    # Soil hydraulic constants (% volumetric water content)
    SOIL_WP_PCT = 10.0   # Wilting Point
    SOIL_FC_PCT = 35.0   # Field Capacity

    if "soil_moisture_pct" not in df.columns:
        logger.warning("  'soil_moisture_pct' column not found — setting SMI = NaN")
        df = df.copy()
        df["smi"] = np.nan
        return df

    df = df.copy()
    denom = SOIL_FC_PCT - SOIL_WP_PCT
    df["smi"] = ((df["soil_moisture_pct"] - SOIL_WP_PCT) / denom * 100.0).clip(0, 100)

    # SAR-enhanced soil moisture refinement using VH backscatter
    # VH_db is sensitive to surface soil moisture (Ulaby et al., 1982).
    # We blend a 10% SAR-based correction if VH data is available.
    if "vh_db" in df.columns:
        # Normalise VH_db to [0,1] range across the entire dataset
        vh_min = df["vh_db"].quantile(0.02)
        vh_max = df["vh_db"].quantile(0.98)
        vh_norm = ((df["vh_db"] - vh_min) / (vh_max - vh_min + 1e-9)).clip(0, 1)
        # Blend: 90% in-situ SMI + 10% SAR-derived moisture signal
        df["smi"] = (0.90 * df["smi"] + 0.10 * vh_norm * 100.0).clip(0, 100)
        logger.info("  SMI enhanced with 10% SAR (VH) blending")

    logger.info(f"  SMI computed — mean={df['smi'].mean():.1f}, std={df['smi'].std():.1f}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.3  NDVI SMOOTHING — Phenology Preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def apply_phenology_smoothing(
    df: pd.DataFrame,
    window: int = SMOOTHING_WINDOW_DAYS,
) -> pd.DataFrame:
    """
    Apply a Savitzky-Golay smoothing filter to NDVI time-series per field.

    The Savitzky-Golay filter (Golay & Savitzky, 1964) is preferred for
    phenology extraction over simple moving averages because it preserves
    the shape and amplitude of the NDVI growth curve — critically important
    for detecting peak green-up (flowering) and senescence timing.

    Fallback to rolling mean if scipy is not available.

    Parameters
    ----------
    df     : pd.DataFrame — Must contain columns: field_id, ndvi
    window : int          — Number of 8-day periods in the smoothing window
                            (default: 3 → 24 days)

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new column `smoothed_ndvi` (float).
    """
    logger.info(f"Applying NDVI phenology smoothing (window={window} periods) …")

    try:
        from scipy.signal import savgol_filter
        use_savgol = True
    except ImportError:
        logger.warning("  scipy not installed — falling back to rolling mean. "
                       "Install scipy for better phenology accuracy.")
        use_savgol = False

    smoothed_parts = []
    poly_order = 2   # Polynomial order for Savitzky-Golay

    for field_id, grp in df.groupby("field_id", sort=False):
        grp = grp.sort_values("date").copy()
        ndvi_arr = grp["ndvi"].values.astype(float)
        n = len(ndvi_arr)

        if use_savgol and n >= (window * 2 + 1):
            # window_length must be odd
            win_len = window * 2 + 1
            smoothed = savgol_filter(ndvi_arr, window_length=win_len, polyorder=poly_order)
        else:
            # Rolling mean fallback
            smoothed = (
                pd.Series(ndvi_arr)
                .rolling(window=window, center=True, min_periods=1)
                .mean()
                .values
            )

        grp["smoothed_ndvi"] = np.clip(smoothed, -1.0, 1.0)
        smoothed_parts.append(grp)

    df_out = pd.concat(smoothed_parts, ignore_index=True)
    logger.info(f"  Smoothed NDVI computed for {df_out['field_id'].nunique()} fields")
    return df_out


# ══════════════════════════════════════════════════════════════════════════════
# 2.4  PHENOLOGY STAGE DETECTION (Row-wise)
# ══════════════════════════════════════════════════════════════════════════════

def detect_phenology_stage(row: pd.Series) -> str:
    """
    Classify a single observation into one of four phenological growth stages
    based on its smoothed NDVI value.

    Stage Definitions (based on Allen et al., FAO-56):
    ────────────────────────────────────────────────────────────
    Stage                 NDVI Range    Description
    ─────────────────     ──────────    ────────────────────────
    Sowing/Establishment  0.00 – 0.25   Sparse canopy cover, bare soil visible
    Vegetative            0.25 – 0.55   Active leaf area expansion
    Critical Flowering    0.55 – 0.75   Maximum canopy cover, peak water demand
    Maturity/Harvest      0.75 – 1.00   Senescence / late-season ripening
    ────────────────────────────────────────────────────────────

    NOTE: These thresholds assume a Kharif season crop (e.g., Rice, Cotton).
    For Rabi crops (Wheat, Mustard), NDVI trajectories differ.  Customise
    PHENOLOGY_THRESHOLDS in pipeline/config.py for your crop mix.

    Parameters
    ----------
    row : pd.Series — Row of the merged DataFrame.
                      Uses `smoothed_ndvi` if available, else `ndvi`.

    Returns
    -------
    str — One of the four stage labels.
    """
    ndvi_val = row.get("smoothed_ndvi", row.get("ndvi", 0.0))
    if pd.isna(ndvi_val):
        return "Unknown"

    for stage, (lo, hi) in PHENOLOGY_THRESHOLDS.items():
        if lo <= ndvi_val < hi:
            return stage

    # Edge case: NDVI ≥ 0.75 → Maturity/Harvest
    if ndvi_val >= 0.75:
        return "Maturity/Harvest"
    return "Sowing/Establishment"


# ══════════════════════════════════════════════════════════════════════════════
# 2.5  DOUBLE-LOGISTIC NDVI RECONSTRUCTION (Advanced, Optional)
# ══════════════════════════════════════════════════════════════════════════════

def double_logistic_fit(time_arr: np.ndarray, ndvi_arr: np.ndarray) -> np.ndarray:
    """
    Fit a double-logistic function to an NDVI time-series (Chen et al., 2004).

    This provides a physically meaningful reconstruction of the growing season
    curve, enabling precise extraction of:
        · Green-up date (SOS — Start of Season)
        · Peak NDVI date
        · Senescence date (EOS — End of Season)

    Double-Logistic Formulation:
        NDVI(t) = c1 + c2 * [1/(1+exp(-a1*(t-b1))) - 1/(1+exp(-a2*(t-b2)))]

    Parameters
    ----------
    time_arr : np.ndarray — Day-of-year values (1–366)
    ndvi_arr : np.ndarray — Corresponding NDVI values (−1 to 1)

    Returns
    -------
    np.ndarray
        Reconstructed NDVI array of same length. Returns original array
        on fitting failure.
    """
    try:
        from scipy.optimize import curve_fit

        def _double_logistic(t, c1, c2, a1, b1, a2, b2):
            rising  = 1.0 / (1.0 + np.exp(-a1 * (t - b1)))
            falling = 1.0 / (1.0 + np.exp(-a2 * (t - b2)))
            return c1 + c2 * (rising - falling)

        # Initial parameter guesses
        t_peak = time_arr[np.argmax(ndvi_arr)]
        p0 = [ndvi_arr.min(), ndvi_arr.max() - ndvi_arr.min(),
              0.1, t_peak - 30, 0.1, t_peak + 30]

        popt, _ = curve_fit(
            _double_logistic, time_arr, ndvi_arr,
            p0=p0, maxfev=5000,
        )
        return _double_logistic(time_arr, *popt)

    except Exception as e:
        logger.debug(f"Double-logistic fit failed: {e} — returning raw NDVI")
        return ndvi_arr


def compute_season_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each field, compute key phenological metrics using the double-logistic
    reconstruction:
        · sos_doy   : Day-of-Year for Start of Season (green-up)
        · eos_doy   : Day-of-Year for End of Season (senescence)
        · peak_doy  : Day-of-Year for peak NDVI
        · peak_ndvi : Maximum reconstructed NDVI value

    Parameters
    ----------
    df : pd.DataFrame — Must contain: field_id, day_of_year, smoothed_ndvi

    Returns
    -------
    pd.DataFrame
        Summary metrics — one row per field.
    """
    records = []
    for field_id, grp in df.groupby("field_id", sort=False):
        grp = grp.sort_values("day_of_year")
        t    = grp["day_of_year"].values.astype(float)
        ndvi = grp.get("smoothed_ndvi", grp["ndvi"]).values.astype(float)

        if len(t) < 6:
            continue

        fitted = double_logistic_fit(t, ndvi)
        threshold = fitted.min() + 0.2 * (fitted.max() - fitted.min())
        above     = fitted >= threshold

        idx_sos = np.argmax(above)         if above.any()         else 0
        idx_eos = len(above) - np.argmax(above[::-1]) - 1 if above.any() else -1

        records.append({
            "field_id"  : field_id,
            "sos_doy"   : int(t[idx_sos]),
            "eos_doy"   : int(t[idx_eos]),
            "peak_doy"  : int(t[np.argmax(fitted)]),
            "peak_ndvi" : float(np.max(fitted)),
        })

    return pd.DataFrame(records)
