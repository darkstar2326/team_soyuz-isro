"""
================================================================================
pipeline/config.py
CropSat AI — Centralized Configuration & Path Registry
================================================================================

PURPOSE:
    Single source of truth for all file paths, constants, and hyper-parameters
    used across the pipeline. Edit this file to point the system at your own
    real data files before running the pipeline.

USAGE:
    from pipeline.config import DATASET_PATH, GROUND_TRUTH_PATH, METEO_PATH
================================================================================
"""

import os

# ─── Application Metadata ──────────────────────────────────────────────────────
APP_VERSION     = "1.0.0"
HACKATHON_NAME  = "Bharatiya Antariksh Hackathon 2026"

# ─── Base Directories ──────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
EXPORT_DIR  = os.path.join(BASE_DIR, "exports")

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — DATA INPUT FILE PATHS
# ══════════════════════════════════════════════════════════════════════════════
#
#  ┌─────────────────────────────────────────────────────────────────────────┐
#  │  SATELLITE FEATURES CSV  (DATASET_PATH)                                 │
#  │  ─────────────────────────────────────────────────────────────────────  │
#  │  Required Columns (exact names):                                        │
#  │    field_id       : str  — Unique parcel/field identifier               │
#  │                            e.g. "FLD_001", "PARCEL_42"                  │
#  │    date           : str  — ISO-8601 date of the satellite composite      │
#  │                            e.g. "2025-06-01"  (8-day cadence preferred) │
#  │    ndvi           : float [−1, 1]  — Normalised Difference Vegetation   │
#  │                            Index from optical bands (NIR−R)/(NIR+R)     │
#  │    ndwi           : float [−1, 1]  — Normalised Difference Water Index  │
#  │                            (Green−NIR)/(Green+NIR)                      │
#  │    vv_db          : float [dB]     — Sentinel-1 VV polarisation         │
#  │    vh_db          : float [dB]     — Sentinel-1 VH polarisation         │
#  │    vh_vv_ratio    : float          — Linear VH/VV cross-pol ratio       │
#  │    latitude       : float          — Centroid latitude  (optional)      │
#  │    longitude      : float          — Centroid longitude (optional)      │
#  │                                                                         │
#  │  Minimum rows : ≥ 500 observations for meaningful ML training           │
#  │  Temporal span: ≥ one full crop season (~6 months)                      │
#  └─────────────────────────────────────────────────────────────────────────┘
#
DATASET_PATH = os.path.join(DATA_DIR, "satellite_features.csv")

#  ┌─────────────────────────────────────────────────────────────────────────┐
#  │  GROUND TRUTH LABELS CSV  (GROUND_TRUTH_PATH)                           │
#  │  ─────────────────────────────────────────────────────────────────────  │
#  │  Required Columns (exact names):                                        │
#  │    field_id       : str  — Must match field_id in DATASET_PATH          │
#  │    crop_type      : str  — Verified crop label for that field            │
#  │                            e.g. "Wheat", "Rice", "Cotton", "Sugarcane"  │
#  │    season         : str  — (optional) "Kharif" | "Rabi" | "Zaid"        │
#  │    survey_date    : str  — (optional) ISO-8601 ground-truth survey date  │
#  │                                                                         │
#  │  NOTE: One row per field (static labels mapped to field_id).            │
#  │        The pipeline will join this on field_id to the features table.   │
#  └─────────────────────────────────────────────────────────────────────────┘
#
GROUND_TRUTH_PATH = os.path.join(DATA_DIR, "ground_truth_labels.csv")

#  ┌─────────────────────────────────────────────────────────────────────────┐
#  │  METEOROLOGICAL DATA CSV  (METEO_PATH)                                  │
#  │  ─────────────────────────────────────────────────────────────────────  │
#  │  Required Columns (exact names):                                        │
#  │    field_id         : str   — Must match field_id in DATASET_PATH       │
#  │    date             : str   — ISO-8601 date matching satellite dates     │
#  │    rainfall_mm      : float — Accumulated 8-day rainfall in mm           │
#  │    eto_mm           : float — FAO-56 Reference Evapotranspiration (mm)   │
#  │    soil_moisture_pct: float [0–100] — Volumetric soil moisture (%)       │
#  │    temp_max_c       : float — (optional) Daily max air temperature °C    │
#  │    temp_min_c       : float — (optional) Daily min air temperature °C    │
#  │    humidity_pct     : float — (optional) Relative humidity (%)           │
#  │                                                                         │
#  │  Sources: IMD, ERA5-Land reanalysis, SMAP soil moisture, or field       │
#  │           sensors. Ensure temporal alignment with 8-day composites.     │
#  └─────────────────────────────────────────────────────────────────────────┘
#
METEO_PATH = os.path.join(DATA_DIR, "meteorological_data.csv")

# ── Optional Raster / Vector Inputs ───────────────────────────────────────────
# If you have GeoTIFF rasters (e.g., from Google Earth Engine exports),
# set these paths accordingly. Set to None to skip raster loading.
RASTER_NDVI_PATH    = None   # e.g. os.path.join(DATA_DIR, "ndvi_stack.tif")
RASTER_SAR_PATH     = None   # e.g. os.path.join(DATA_DIR, "sar_stack.tif")
FIELD_SHAPEFILE     = None   # e.g. os.path.join(DATA_DIR, "fields.shp")

# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — FEATURE ENGINEERING PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
SMOOTHING_WINDOW_DAYS   = 3       # Moving average window (in 8-day periods)
VCI_NDVI_HIST_YEARS     = 3       # Number of historical years for VCI baseline
TEMPORAL_INTERVAL_DAYS  = 8       # Composite interval (8-day MODIS/Sentinel)

# ── Phenology Stage Thresholds (NDVI-based) ────────────────────────────────────
# These thresholds are approximate starting points based on published literature.
# Tune them for your specific crop mix and agro-climatic zone.
PHENOLOGY_THRESHOLDS = {
    "Sowing/Establishment": (0.00, 0.25),   # NDVI range for early sowing
    "Vegetative":           (0.25, 0.55),   # Active green biomass accumulation
    "Critical Flowering":   (0.55, 0.75),   # Peak canopy / flowering
    "Maturity/Harvest":     (0.75, 1.00),   # Senescence and harvest
}

# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — ML CLASSIFIER PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
RANDOM_STATE        = 42
TEST_SPLIT_RATIO    = 0.25          # 75/25 train-test split

# Features used for classification (must exist in merged dataframe)
ML_FEATURE_COLUMNS = [
    "ndvi", "ndwi",
    "vv_db", "vh_db", "vh_vv_ratio",
    "vci", "smi",
    "soil_moisture_pct",
    "day_of_year",            # Derived from date column
    "smoothed_ndvi",          # Smoothed NDVI from phenology step
]

# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — FAO-56 ENGINE PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
# Water deficit thresholds (mm) that trigger irrigation advisories
DEFICIT_CRITICAL_MM = 30.0    # Deficit above this → CRITICAL alert
DEFICIT_WARNING_MM  =  8.0    # Deficit above this → WARNING alert
# Below DEFICIT_WARNING_MM → OK (no irrigation needed in this window)

# Soil water holding capacity (mm / 30 cm profile) — default if not in data
DEFAULT_WHC_MM = 120.0
