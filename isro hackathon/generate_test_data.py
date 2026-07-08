"""
================================================================================
generate_test_data.py
CropSat AI — Test Data Generator (for pipeline validation ONLY)
================================================================================

PURPOSE:
    This script generates SYNTHETIC test data SOLELY for the purpose of
    verifying that the pipeline code runs correctly end-to-end before you
    plug in your real dataset.

    !! DO NOT use this data for any hackathon submission or accuracy claims !!
    !! Replace with your real agricultural datasets before final evaluation !!

USAGE:
    python generate_test_data.py

OUTPUT:
    data/satellite_features.csv      — Synthetic satellite time-series
    data/ground_truth_labels.csv     — Synthetic crop type labels
    data/meteorological_data.csv     — Synthetic meteorological data

REALISTIC PARAMETERS:
    · 30 fields across Punjab/Haryana
    · 5 crop types: Wheat, Rice, Cotton, Maize, Sugarcane
    · ~20 time steps (8-day composites over one season)
    · Crop-realistic NDVI trajectories with Gaussian noise
================================================================================
"""

import os
import numpy as np
import pandas as pd
from datetime import date, timedelta

np.random.seed(42)

# ── Configuration ──────────────────────────────────────────────────────────────
N_FIELDS       = 30
N_TIME_STEPS   = 20          # 20 × 8-day = ~5 months
START_DATE     = date(2025, 6, 1)
OUTPUT_DIR     = os.path.join(os.path.dirname(__file__), "data")

CROP_TYPES = ["Wheat", "Rice", "Cotton", "Maize", "Sugarcane"]

# Realistic NDVI trajectory parameters per crop (peak NDVI, peak DOY offset)
CROP_NDVI_PARAMS = {
    "Rice":      {"peak": 0.78, "peak_step": 10, "width": 7},
    "Wheat":     {"peak": 0.72, "peak_step": 11, "width": 6},
    "Cotton":    {"peak": 0.68, "peak_step": 12, "width": 8},
    "Maize":     {"peak": 0.75, "peak_step": 9,  "width": 6},
    "Sugarcane": {"peak": 0.82, "peak_step": 14, "width": 9},
}

# Punjab/Haryana region bounding box
LAT_RANGE = (29.5, 32.0)
LON_RANGE = (74.5, 77.5)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Field Registry ─────────────────────────────────────────────────────────────
field_ids  = [f"FLD_{i:03d}" for i in range(1, N_FIELDS + 1)]
field_crops = {fid: np.random.choice(CROP_TYPES) for fid in field_ids}
field_lats  = {fid: np.random.uniform(*LAT_RANGE) for fid in field_ids}
field_lons  = {fid: np.random.uniform(*LON_RANGE) for fid in field_ids}

# ── Date range ─────────────────────────────────────────────────────────────────
dates = [START_DATE + timedelta(days=8 * i) for i in range(N_TIME_STEPS)]

# ══════════════════════════════════════════════════════════════════════════════
# Generate Satellite Features
# ══════════════════════════════════════════════════════════════════════════════

print("Generating satellite_features.csv …")
rows = []
for fid in field_ids:
    crop   = field_crops[fid]
    params = CROP_NDVI_PARAMS[crop]
    lat    = field_lats[fid]
    lon    = field_lons[fid]

    for t, dt in enumerate(dates):
        # Crop-realistic NDVI using a Gaussian growth curve
        ndvi_base = params["peak"] * np.exp(
            -0.5 * ((t - params["peak_step"]) / params["width"]) ** 2
        )
        ndvi = float(np.clip(ndvi_base + np.random.normal(0, 0.03), 0.05, 0.95))

        # NDWI correlated with NDVI
        ndwi = float(np.clip(ndvi * 0.6 + np.random.normal(0, 0.04), -0.3, 0.5))

        # SAR backscatter: VV and VH in dB
        vv_db = float(np.clip(-12.0 - ndvi * 4.0 + np.random.normal(0, 1.0), -22, -8))
        vh_db = float(np.clip(-19.0 - ndvi * 5.0 + np.random.normal(0, 1.2), -28, -14))
        vh_vv = float(10 ** (vh_db / 10) / (10 ** (vv_db / 10) + 1e-9))

        rows.append({
            "field_id":    fid,
            "date":        dt.isoformat(),
            "ndvi":        round(ndvi, 4),
            "ndwi":        round(ndwi, 4),
            "vv_db":       round(vv_db, 3),
            "vh_db":       round(vh_db, 3),
            "vh_vv_ratio": round(vh_vv, 5),
            "latitude":    round(lat, 5),
            "longitude":   round(lon, 5),
        })

df_features = pd.DataFrame(rows)
df_features.to_csv(os.path.join(OUTPUT_DIR, "satellite_features.csv"), index=False)
print(f"  >> {len(df_features):,} rows written")

# ══════════════════════════════════════════════════════════════════════════════
# Generate Ground Truth Labels
# ══════════════════════════════════════════════════════════════════════════════

print("Generating ground_truth_labels.csv …")
label_rows = []
for fid in field_ids:
    label_rows.append({
        "field_id":    fid,
        "crop_type":   field_crops[fid],
        "season":      "Kharif",
        "survey_date": "2025-06-15",
    })

df_labels = pd.DataFrame(label_rows)
df_labels.to_csv(os.path.join(OUTPUT_DIR, "ground_truth_labels.csv"), index=False)
print(f"  >> {len(df_labels):,} rows written")

# ══════════════════════════════════════════════════════════════════════════════
# Generate Meteorological Data
# ══════════════════════════════════════════════════════════════════════════════

print("Generating meteorological_data.csv …")
meteo_rows = []
for fid in field_ids:
    for t, dt in enumerate(dates):
        # Realistic seasonal rainfall pattern (monsoon peak mid-season)
        rain_base = 20.0 * np.exp(-0.5 * ((t - 8) / 5.0) ** 2)
        rainfall  = float(np.clip(rain_base + np.random.exponential(5.0), 0, 80))

        # ETo increases with temperature (summer peaks)
        eto = float(np.clip(28.0 + t * 0.4 + np.random.normal(0, 2.0), 20, 45))

        # Soil moisture correlates inversely with deficit
        sm_base = 45.0 + rainfall * 0.5 - eto * 0.3
        soil_m  = float(np.clip(sm_base + np.random.normal(0, 5.0), 10, 85))

        meteo_rows.append({
            "field_id":           fid,
            "date":               dt.isoformat(),
            "rainfall_mm":        round(rainfall, 2),
            "eto_mm":             round(eto, 2),
            "soil_moisture_pct":  round(soil_m, 2),
            "temp_max_c":         round(32.0 + t * 0.3 + np.random.normal(0, 1.5), 1),
            "temp_min_c":         round(22.0 + t * 0.2 + np.random.normal(0, 1.0), 1),
            "humidity_pct":       round(float(np.clip(60 + rainfall * 0.3 + np.random.normal(0, 8), 30, 95)), 1),
        })

df_meteo = pd.DataFrame(meteo_rows)
df_meteo.to_csv(os.path.join(OUTPUT_DIR, "meteorological_data.csv"), index=False)
print(f"  >> {len(df_meteo):,} rows written")

print("\n[OK] All test CSV files generated in ./data/")
print("   Run the Streamlit app:  streamlit run app.py")

