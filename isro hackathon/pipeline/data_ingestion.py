"""
================================================================================
pipeline/data_ingestion.py
CropSat AI — Part 1: Real-Data Ingestion & Pre-processing Framework
================================================================================

RESPONSIBILITIES:
    • Load tabular satellite feature data, ground truth labels, and
      meteorological parameters from real CSV files.
    • Merge all data sources on field_id + date composite key.
    • Perform temporal alignment to regular 8-day composites.
    • Handle missing values via temporal interpolation strategies.

INPUT FILE SPECIFICATIONS:
    See pipeline/config.py for full column-level documentation of all
    three required input CSVs.

DEPENDENCIES:
    pandas, numpy, geopandas (optional for shapefile support), rasterio (optional)
================================================================================
"""

import os
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    DATASET_PATH, GROUND_TRUTH_PATH, METEO_PATH,
    TEMPORAL_INTERVAL_DAYS, FIELD_SHAPEFILE, RASTER_NDVI_PATH,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s — %(message)s")


# ══════════════════════════════════════════════════════════════════════════════
# 1.1  SATELLITE FEATURE LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_satellite_features(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the multi-spectral + SAR satellite feature time-series CSV.

    Expected Schema
    ---------------
    field_id       : str   — Unique parcel identifier
    date           : str   — ISO-8601 date of 8-day composite (e.g. "2025-06-01")
    ndvi           : float — Normalised Difference Vegetation Index  [−1, 1]
    ndwi           : float — Normalised Difference Water Index       [−1, 1]
    vv_db          : float — Sentinel-1 VV backscatter (dB)
    vh_db          : float — Sentinel-1 VH backscatter (dB)
    vh_vv_ratio    : float — Linear VH/VV cross-polarisation ratio
    latitude       : float — Field centroid latitude  (optional, for mapping)
    longitude      : float — Field centroid longitude (optional, for mapping)

    Parameters
    ----------
    path : str
        Absolute or relative path to the satellite features CSV.

    Returns
    -------
    pd.DataFrame
        Cleaned features DataFrame with parsed dates and derived column
        `day_of_year` (integer 1–366).

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at `path`.
    ValueError
        If mandatory columns are missing from the loaded CSV.
    """
    logger.info(f"Loading satellite features from: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Satellite features file not found: '{path}'\n"
            "→ Set the correct path in pipeline/config.py → DATASET_PATH\n"
            "→ Or upload a CSV via the Streamlit sidebar."
        )

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")

    # ── Mandatory column validation ────────────────────────────────────────────
    mandatory = ["field_id", "date", "ndvi", "ndwi", "vv_db", "vh_db"]
    _validate_columns(df, mandatory, source="satellite_features.csv")

    # ── Parse date column ──────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_bad_dates = df["date"].isna().sum()
    if n_bad_dates > 0:
        logger.warning(f"  {n_bad_dates} rows with unparseable dates — dropping them.")
        df = df.dropna(subset=["date"])

    # ── Derive vh_vv_ratio if missing ─────────────────────────────────────────
    if "vh_vv_ratio" not in df.columns:
        logger.info("  vh_vv_ratio not found — computing from vh_db and vv_db.")
        # Convert dB to linear before ratio
        df["vh_vv_ratio"] = 10 ** (df["vh_db"] / 10.0) / (10 ** (df["vv_db"] / 10.0) + 1e-9)

    # ── Temporal convenience columns ───────────────────────────────────────────
    df["day_of_year"]   = df["date"].dt.dayofyear.astype(int)
    df["year"]          = df["date"].dt.year.astype(int)

    # ── Type coercions ────────────────────────────────────────────────────────
    float_cols = ["ndvi", "ndwi", "vv_db", "vh_db", "vh_vv_ratio"]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["field_id"] = df["field_id"].astype(str).str.strip()

    df = df.sort_values(["field_id", "date"]).reset_index(drop=True)
    logger.info(f"  → Features ready: {df['field_id'].nunique()} unique fields, "
                f"spanning {df['date'].min().date()} to {df['date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1.2  GROUND TRUTH LABEL LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_ground_truth(path: str = GROUND_TRUTH_PATH) -> pd.DataFrame:
    """
    Load crop type ground truth labels (one label per field_id).

    Expected Schema
    ---------------
    field_id    : str — Must match field_id in satellite_features.csv
    crop_type   : str — Human-readable crop label
                        e.g. "Wheat", "Rice", "Cotton", "Maize", "Sugarcane"
    season      : str — (optional) "Kharif" | "Rabi" | "Zaid"
    survey_date : str — (optional) ISO-8601 date of ground survey

    Parameters
    ----------
    path : str
        Path to ground truth CSV file.

    Returns
    -------
    pd.DataFrame
        Deduplicated ground truth table keyed on field_id.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at `path`.
    """
    logger.info(f"Loading ground truth labels from: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Ground truth file not found: '{path}'\n"
            "→ Set the correct path in pipeline/config.py → GROUND_TRUTH_PATH"
        )

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"  Loaded {len(df):,} label rows")

    _validate_columns(df, ["field_id", "crop_type"], source="ground_truth_labels.csv")

    df["field_id"]  = df["field_id"].astype(str).str.strip()
    df["crop_type"] = df["crop_type"].astype(str).str.strip().str.title()

    # Keep only one label per field (last survey wins if duplicates exist)
    if df.duplicated(subset="field_id").any():
        dupes = df.duplicated(subset="field_id").sum()
        logger.warning(f"  {dupes} duplicate field_id rows in ground truth — keeping last occurrence.")
        df = df.drop_duplicates(subset="field_id", keep="last")

    logger.info(f"  → {len(df):,} unique fields · classes: {sorted(df['crop_type'].unique())}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1.3  METEOROLOGICAL DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_meteorological_data(path: str = METEO_PATH) -> pd.DataFrame:
    """
    Load field-level meteorological / hydro-climatic data.

    Expected Schema
    ---------------
    field_id          : str   — Must match field_id in satellite_features.csv
    date              : str   — ISO-8601 date matching satellite composite dates
    rainfall_mm       : float — Accumulated 8-day rainfall (mm)
    eto_mm            : float — FAO-56 reference ET (mm / 8-day period)
    soil_moisture_pct : float — Volumetric soil moisture 0–100 (%)
    temp_max_c        : float — (optional) Maximum air temperature (°C)
    temp_min_c        : float — (optional) Minimum air temperature (°C)
    humidity_pct      : float — (optional) Relative humidity (%)

    NOTE ON ETo SOURCES:
        Acceptable sources include:
          · MODIS MOD16 / MYD16 Evapotranspiration product
          · ERA5-Land potential_evaporation
          · IMD gridded ET estimates
          · FAO GAEZ climate surfaces
          · Penman-Monteith calculation from station data

    Parameters
    ----------
    path : str
        Path to meteorological data CSV.

    Returns
    -------
    pd.DataFrame
        Parsed and type-coerced meteorological DataFrame.
    """
    logger.info(f"Loading meteorological data from: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Meteorological data file not found: '{path}'\n"
            "→ Set the correct path in pipeline/config.py → METEO_PATH"
        )

    df = pd.read_csv(path, low_memory=False)
    logger.info(f"  Loaded {len(df):,} rows")

    mandatory = ["field_id", "date", "rainfall_mm", "eto_mm", "soil_moisture_pct"]
    _validate_columns(df, mandatory, source="meteorological_data.csv")

    df["date"]     = pd.to_datetime(df["date"], errors="coerce")
    df["field_id"] = df["field_id"].astype(str).str.strip()

    float_cols = ["rainfall_mm", "eto_mm", "soil_moisture_pct"]
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sanity clamp: soil moisture should be in [0, 100]
    if "soil_moisture_pct" in df.columns:
        df["soil_moisture_pct"] = df["soil_moisture_pct"].clip(0, 100)

    df = df.sort_values(["field_id", "date"]).reset_index(drop=True)
    logger.info(f"  → Meteorological data ready: {df['field_id'].nunique()} fields")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1.4  DATASET MERGER
# ══════════════════════════════════════════════════════════════════════════════

def merge_datasets(
    df_features:  pd.DataFrame,
    df_labels:    pd.DataFrame,
    df_meteo:     pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge satellite features, ground truth labels, and meteorological data
    into a single analysis-ready DataFrame.

    Merge Strategy
    --------------
    1. df_features + df_labels  →  LEFT JOIN on field_id
       (drops fields with no ground truth for supervised learning;
        retains all features for unsupervised analysis)
    2. Result + df_meteo        →  LEFT JOIN on [field_id, date]

    Parameters
    ----------
    df_features : pd.DataFrame — Output of load_satellite_features()
    df_labels   : pd.DataFrame — Output of load_ground_truth()
    df_meteo    : pd.DataFrame — Output of load_meteorological_data()

    Returns
    -------
    pd.DataFrame
        Fully merged DataFrame.  Rows without a crop_type label are
        retained but flagged with crop_type = "Unknown".
    """
    logger.info("Merging datasets …")

    # Step 1: Satellite features + labels (field_id → crop_type)
    label_cols = [c for c in ["field_id", "crop_type", "season"] if c in df_labels.columns]
    df = df_features.merge(df_labels[label_cols], on="field_id", how="left")
    df["crop_type"] = df["crop_type"].fillna("Unknown")

    n_unknown = (df["crop_type"] == "Unknown").sum()
    if n_unknown > 0:
        logger.warning(f"  {n_unknown:,} rows without a matching ground truth label → 'Unknown'")

    # Step 2: Merged + meteorological data (field_id + date)
    meteo_cols = [c for c in [
        "field_id", "date", "rainfall_mm", "eto_mm", "soil_moisture_pct",
        "temp_max_c", "temp_min_c", "humidity_pct",
    ] if c in df_meteo.columns]
    df = df.merge(df_meteo[meteo_cols], on=["field_id", "date"], how="left")

    logger.info(f"  → Merged shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1.5  TEMPORAL ALIGNMENT & INTERPOLATION
# ══════════════════════════════════════════════════════════════════════════════

def temporal_align(
    df: pd.DataFrame,
    interval_days: int = TEMPORAL_INTERVAL_DAYS,
) -> pd.DataFrame:
    """
    Align all field time-series to a regular 8-day (or custom interval) grid
    and interpolate missing values using a hybrid strategy:

      · Numeric columns   → linear temporal interpolation (per field)
      · Remaining gaps    → forward-fill then backward-fill

    Strategy Rationale
    ------------------
    Satellite composites may have cloud-contaminated periods creating irregular
    gaps.  Linear interpolation between valid observations is agronomically
    appropriate for slowly-varying signals (NDVI, soil moisture).  For abrupt
    signals (rainfall events), forward-fill is more conservative.

    Parameters
    ----------
    df           : pd.DataFrame — Output of merge_datasets()
    interval_days: int          — Resampling cadence in days (default: 8)

    Returns
    -------
    pd.DataFrame
        Temporally aligned DataFrame with filled missing values.
    """
    logger.info(f"Temporal alignment to {interval_days}-day composites …")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    aligned_parts = []

    for field_id, grp in df.groupby("field_id", sort=False):
        grp = grp.set_index("date").sort_index()

        # Build a complete 8-day date range covering the field's observation span
        full_range = pd.date_range(
            start=grp.index.min(),
            end=grp.index.max(),
            freq=f"{interval_days}D",
        )

        # Reindex to the regular grid (introduces NaN for missing periods)
        grp = grp.reindex(full_range)
        grp["field_id"] = field_id           # re-attach field_id lost on reindex

        # Interpolate numeric columns linearly along the time axis
        grp[numeric_cols] = grp[numeric_cols].interpolate(
            method="time", limit_direction="both"
        )
        # Forward-fill any remaining edge NaNs, then backward-fill
        grp[numeric_cols] = grp[numeric_cols].ffill().bfill()

        grp = grp.reset_index().rename(columns={"index": "date"})
        aligned_parts.append(grp)

    df_aligned = pd.concat(aligned_parts, ignore_index=True)
    df_aligned = df_aligned.sort_values(["field_id", "date"]).reset_index(drop=True)

    # Re-derive day_of_year after alignment
    df_aligned["day_of_year"] = df_aligned["date"].dt.dayofyear.astype(int)

    n_filled = df_aligned[numeric_cols].isna().sum().sum()
    if n_filled > 0:
        logger.warning(f"  {n_filled:,} residual NaN cells after interpolation — filling with column median.")
        for col in numeric_cols:
            if df_aligned[col].isna().any():
                df_aligned[col] = df_aligned[col].fillna(df_aligned[col].median())

    logger.info(f"  → Aligned shape: {df_aligned.shape[0]:,} rows × {df_aligned.shape[1]} columns")
    return df_aligned


# ══════════════════════════════════════════════════════════════════════════════
# 1.6  OPTIONAL RASTER LOADER (GeoPandas / Rasterio)
# ══════════════════════════════════════════════════════════════════════════════

def load_raster_stack(raster_path: str) -> Optional[object]:
    """
    Load a multi-band GeoTIFF raster stack using Rasterio.

    Typical Usage
    -------------
    For NDVI time-stack or SAR composite stacks exported from Google Earth
    Engine or SNAP.  Returns a rasterio DatasetReader — the caller is
    responsible for reading individual bands.

    Parameters
    ----------
    raster_path : str — Path to the .tif file.

    Returns
    -------
    rasterio.DatasetReader | None
        Open rasterio dataset, or None if rasterio is not installed or
        the file does not exist.
    """
    if raster_path is None or not os.path.exists(raster_path):
        logger.info(f"Raster path not set or file missing: {raster_path} — skipping.")
        return None
    try:
        import rasterio
        src = rasterio.open(raster_path)
        logger.info(f"  Raster loaded: {src.count} bands · CRS={src.crs} · Size={src.width}×{src.height}")
        return src
    except ImportError:
        logger.warning("  rasterio not installed. Skipping raster loading. Install via: pip install rasterio")
        return None


def load_field_shapefile(shp_path: str = FIELD_SHAPEFILE) -> Optional[object]:
    """
    Load field boundary polygons from a GeoPackage or Shapefile using GeoPandas.

    Expected Schema
    ---------------
    field_id  : str      — Must match field_id in satellite features
    geometry  : Polygon  — Field boundary in any CRS (will be reprojected)

    Returns
    -------
    geopandas.GeoDataFrame | None
    """
    if shp_path is None or not os.path.exists(shp_path):
        logger.info(f"Shapefile path not set or missing: {shp_path} — skipping.")
        return None
    try:
        import geopandas as gpd
        gdf = gpd.read_file(shp_path)
        logger.info(f"  Shapefile loaded: {len(gdf):,} features · CRS={gdf.crs}")
        return gdf
    except ImportError:
        logger.warning("  geopandas not installed. Skipping shapefile loading. Install via: pip install geopandas")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _validate_columns(df: pd.DataFrame, required: list, source: str = "data file") -> None:
    """Raise ValueError with a clear message if any required column is absent."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in {source}: {missing}\n"
            f"Found columns: {list(df.columns)}\n"
            "→ Ensure your CSV matches the schema documented in pipeline/config.py"
        )
