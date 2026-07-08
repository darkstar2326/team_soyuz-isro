"""
================================================================================
pipeline/fao56_engine.py
CropSat AI — Part 4: Dynamic FAO-56 Agronomic Water Budget Engine
================================================================================

RESPONSIBILITIES:
    • Look up crop-specific Kc values dynamically based on predicted crop type
      and detected phenological growth stage.
    • Compute crop water demand (ETc) per observation.
    • Compute the 8-day water balance deficit from rainfall and ETc.
    • Generate field-level, stage-aware, actionable irrigation directives.

REFERENCE:
    Allen, R.G., Pereira, L.S., Raes, D., Smith, M. (1998).
    "Crop Evapotranspiration — Guidelines for Computing Crop Water Requirements."
    FAO Irrigation and Drainage Paper No. 56. Rome, Italy: FAO.
    ISBN: 92-5-104219-5

FORMULA:
    ETc = Kc × ETo

    Net Deficit (mm) = ETc − (Rainfall + Available Soil Moisture Excess)

    Irrigation_Needed (mm) = max(0, Deficit)
================================================================================
"""

import logging
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from .config import DEFICIT_CRITICAL_MM, DEFICIT_WARNING_MM

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 4.1  FAO-56 Kc LOOKUP TABLE
# ══════════════════════════════════════════════════════════════════════════════
#
# Source: FAO-56 Table 12 & published literature for Indian crop varieties.
#
# Kc values are provided for all four phenological stages:
#   [Sowing/Establishment, Vegetative, Critical Flowering, Maturity/Harvest]
#
# NOTE FOR USERS:
#   These are reference Kc values from FAO-56 for standard conditions.
#   For site-specific accuracy, adjust Kc using local calibration data from:
#     · ICAR / IARI crop coefficient studies
#     · State Agricultural University (SAU) publications
#     · AICRP on Irrigation Water Management reports
#
CROP_KC_TABLE: Dict[str, Dict[str, float]] = {
    # ── Cereal Crops ──────────────────────────────────────────────────────────
    "Rice": {
        "Sowing/Establishment": 1.05,   # Puddled paddy, high water demand from planting
        "Vegetative":           1.10,   # Tillering stage
        "Critical Flowering":   1.20,   # Panicle initiation — peak Kc
        "Maturity/Harvest":     0.75,   # Ripening / grain filling
    },
    "Wheat": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.85,
        "Critical Flowering":   1.15,   # Grain filling — critical period
        "Maturity/Harvest":     0.65,
    },
    "Maize": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.80,
        "Critical Flowering":   1.20,   # Tasseling/silking — highest sensitivity
        "Maturity/Harvest":     0.60,
    },
    "Sorghum": {
        "Sowing/Establishment": 0.35,
        "Vegetative":           0.75,
        "Critical Flowering":   1.10,
        "Maturity/Harvest":     0.55,
    },
    # ── Oilseed Crops ─────────────────────────────────────────────────────────
    "Mustard": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.80,
        "Critical Flowering":   1.05,
        "Maturity/Harvest":     0.55,
    },
    "Sunflower": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.85,
        "Critical Flowering":   1.15,
        "Maturity/Harvest":     0.60,
    },
    "Groundnut": {
        "Sowing/Establishment": 0.45,
        "Vegetative":           0.75,
        "Critical Flowering":   1.05,
        "Maturity/Harvest":     0.60,
    },
    # ── Cash / Fibre Crops ────────────────────────────────────────────────────
    "Cotton": {
        "Sowing/Establishment": 0.45,
        "Vegetative":           0.75,
        "Critical Flowering":   1.15,   # Boll setting — most water-sensitive stage
        "Maturity/Harvest":     0.65,
    },
    "Sugarcane": {
        "Sowing/Establishment": 0.55,
        "Vegetative":           0.90,
        "Critical Flowering":   1.25,   # Grand growth period — highest demand
        "Maturity/Harvest":     0.75,
    },
    # ── Pulses ────────────────────────────────────────────────────────────────
    "Chickpea": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.75,
        "Critical Flowering":   1.00,
        "Maturity/Harvest":     0.55,
    },
    "Lentil": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.70,
        "Critical Flowering":   1.05,
        "Maturity/Harvest":     0.50,
    },
    "Soybean": {
        "Sowing/Establishment": 0.40,
        "Vegetative":           0.80,
        "Critical Flowering":   1.15,
        "Maturity/Harvest":     0.50,
    },
    # ── Vegetables / Horticulture ─────────────────────────────────────────────
    "Tomato": {
        "Sowing/Establishment": 0.60,
        "Vegetative":           0.90,
        "Critical Flowering":   1.15,
        "Maturity/Harvest":     0.75,
    },
    "Potato": {
        "Sowing/Establishment": 0.50,
        "Vegetative":           0.90,
        "Critical Flowering":   1.15,
        "Maturity/Harvest":     0.70,
    },
    # ── Default fallback ──────────────────────────────────────────────────────
    "Unknown": {
        "Sowing/Establishment": 0.60,
        "Vegetative":           0.85,
        "Critical Flowering":   1.10,
        "Maturity/Harvest":     0.65,
    },
}

# Default for any crop not in the table above
_DEFAULT_KC = CROP_KC_TABLE["Unknown"]


def _get_kc(crop: str, stage: str) -> float:
    """
    Look up the Kc value for a given crop and phenological stage.
    Falls back to 'Unknown' crop defaults if not in CROP_KC_TABLE.
    Falls back to mid-season Kc if stage is not recognised.
    """
    crop_entry = CROP_KC_TABLE.get(crop, _DEFAULT_KC)
    return crop_entry.get(stage, crop_entry.get("Vegetative", 0.85))


# ══════════════════════════════════════════════════════════════════════════════
# 4.2  COMPUTE ETc (Crop Evapotranspiration)
# ══════════════════════════════════════════════════════════════════════════════

def compute_etc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-observation crop evapotranspiration (ETc) using:

        ETc = Kc × ETo

    where:
        Kc  = crop coefficient (from CROP_KC_TABLE, stage-specific)
        ETo = FAO-56 reference evapotranspiration (from meteorological data)

    Uses columns: predicted_crop (or crop_type), phenology_stage, eto_mm.

    Parameters
    ----------
    df : pd.DataFrame — Must contain: phenology_stage, eto_mm, and either
                        predicted_crop or crop_type.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new columns:
            · kc      : float — Crop coefficient applied
            · etc_mm  : float — Crop ET in mm per 8-day period
    """
    logger.info("Computing FAO-56 ETc (crop evapotranspiration) …")

    df = df.copy()

    # Use predicted_crop if available (post-classifier), else ground truth
    crop_col  = "predicted_crop" if "predicted_crop" in df.columns else "crop_type"
    stage_col = "phenology_stage"

    if stage_col not in df.columns:
        logger.warning("  phenology_stage not found — defaulting all stages to 'Vegetative'")
        df[stage_col] = "Vegetative"

    if "eto_mm" not in df.columns:
        logger.warning("  eto_mm not found — defaulting ETo to 4.0 mm/day × 8 = 32 mm")
        df["eto_mm"] = 32.0

    # Vectorised Kc lookup
    df["kc"] = df.apply(
        lambda row: _get_kc(
            str(row.get(crop_col, "Unknown")),
            str(row.get(stage_col, "Vegetative")),
        ),
        axis=1,
    )

    df["etc_mm"] = (df["kc"] * df["eto_mm"]).round(2)

    logger.info(f"  ETc range: {df['etc_mm'].min():.1f} – {df['etc_mm'].max():.1f} mm")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4.3  COMPUTE WATER BALANCE DEFICIT
# ══════════════════════════════════════════════════════════════════════════════

def compute_water_deficit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 8-day net water balance deficit for each field observation.

    Water Balance Equation (simplified FAO-56 soil water balance):
    ─────────────────────────────────────────────────────────────────────────
        Deficit = ETc − (Rainfall + Soil Moisture Contribution)

        Soil_Moisture_Contribution = max(0, (SMI/100 − 0.5) × WHC × 0.3)

        WHC = Soil Water Holding Capacity (mm) — default 120 mm / 30cm profile

    Where:
        · If SMI > 50%  → soil contributes positively to water supply
        · If SMI < 50%  → soil is below optimal; no contribution assumed
        · 0.3 factor    → only 30% of the stored soil water above threshold
                          is considered plant-available in one 8-day period
                          (conservative estimate, adjust for soil texture)

    Irrigation Requirement:
        Water_Needed_mm = max(0, Deficit)

    Parameters
    ----------
    df : pd.DataFrame — Must contain: etc_mm, rainfall_mm, smi (0–100).

    Returns
    -------
    pd.DataFrame
        Input DataFrame with new columns:
            · soil_water_contrib_mm : float — Soil moisture contribution (mm)
            · water_deficit_mm      : float — Net deficit (negative = surplus)
            · irrigation_needed_mm  : float — Recommended irrigation dose (mm)
    """
    logger.info("Computing 8-day water balance deficit …")

    df = df.copy()
    WHC_MM = 120.0   # Soil water holding capacity (mm) — loamy soil, 30cm profile

    # Soil moisture contribution
    if "smi" in df.columns:
        smi_excess = (df["smi"] / 100.0 - 0.50).clip(lower=0)
        df["soil_water_contrib_mm"] = (smi_excess * WHC_MM * 0.30).round(2)
    else:
        df["soil_water_contrib_mm"] = 0.0

    rainfall = df.get("rainfall_mm", pd.Series(0.0, index=df.index)).fillna(0.0)

    # Net deficit
    df["water_deficit_mm"] = (
        df["etc_mm"] - (rainfall + df["soil_water_contrib_mm"])
    ).round(2)

    df["irrigation_needed_mm"] = df["water_deficit_mm"].clip(lower=0).round(1)

    surplus_fields = (df["water_deficit_mm"] < 0).sum()
    deficit_fields = (df["water_deficit_mm"] > 0).sum()
    logger.info(f"  Surplus observations: {surplus_fields:,} | Deficit: {deficit_fields:,}")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4.4  IRRIGATION ADVISORY GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

def generate_irrigation_advisory(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Generate field-level, stage-aware, actionable irrigation advisories.

    The advisory is aggregated at the field level using the MOST RECENT
    8-day observation per field (latest date in the dataset).

    Advisory Urgency Levels:
    ─────────────────────────────────────────────────────────────────────────
    CRITICAL  │ Deficit > DEFICIT_CRITICAL_MM (30 mm)
              │ → "Apply irrigation within 24 hours"
    WARNING   │ Deficit 8 – 30 mm
              │ → "Schedule irrigation within 3 days"
    OK        │ Deficit ≤ 8 mm (or surplus)
              │ → "Soil moisture adequate, monitor in 8 days"
    ─────────────────────────────────────────────────────────────────────────

    Advisory Message Template:
        "Field ID X: [Stage]. [Crop] requires [ETc] mm ETc over 8 days.
         Rainfall supplied [R] mm. Soil moisture contribution: [S] mm.
         Net deficit: [D] mm. → [Action Directive]"

    Parameters
    ----------
    df : pd.DataFrame — Must contain the outputs of compute_water_deficit().

    Returns
    -------
    List[Dict] — One advisory dict per field. Keys:
        field_id, crop_type, stage, etc_mm, rainfall_mm,
        soil_contrib_mm, deficit_mm, irrigation_needed_mm,
        urgency, message, latitude (if available), longitude (if available)
    """
    logger.info("Generating irrigation advisories …")

    crop_col = "predicted_crop" if "predicted_crop" in df.columns else "crop_type"
    required = ["field_id", "water_deficit_mm", "etc_mm"]
    for col in required:
        if col not in df.columns:
            logger.error(f"  Missing column for advisory generation: {col}")
            return []

    advisories = []
    # Aggregate to latest observation per field
    latest = df.sort_values("date").groupby("field_id").last().reset_index()

    for _, row in latest.iterrows():
        field_id   = str(row["field_id"])
        crop       = str(row.get(crop_col, "Unknown"))
        stage      = str(row.get("phenology_stage", "Vegetative"))
        etc        = float(row.get("etc_mm", 0.0))
        rainfall   = float(row.get("rainfall_mm", 0.0))
        soil_con   = float(row.get("soil_water_contrib_mm", 0.0))
        deficit    = float(row.get("water_deficit_mm", 0.0))
        irr_needed = float(row.get("irrigation_needed_mm", 0.0))
        lat        = float(row["latitude"])  if "latitude"  in row and pd.notna(row.get("latitude"))  else None
        lon        = float(row["longitude"]) if "longitude" in row and pd.notna(row.get("longitude")) else None

        # ── Urgency Classification ─────────────────────────────────────────
        if deficit > DEFICIT_CRITICAL_MM:
            urgency = "CRITICAL"
            action  = (
                f"⚠️ CRITICAL: Apply {irr_needed:.0f} mm irrigation WITHIN 24 HOURS. "
                f"Crop at risk of irreversible moisture stress during {stage} phase."
            )
        elif deficit > DEFICIT_WARNING_MM:
            urgency = "WARNING"
            action  = (
                f"⚡ WARNING: Schedule {irr_needed:.0f} mm irrigation within 3 days. "
                f"{crop} entering moisture-sensitive phase ({stage})."
            )
        else:
            urgency = "OK"
            action  = (
                f"✅ ADEQUATE: Soil moisture sufficient. "
                f"Monitor field in 8 days. No immediate irrigation required."
            )

        # ── Full Advisory Message ──────────────────────────────────────────
        message = (
            f"Field {field_id} | {crop} | {stage}. "
            f"ETc demand: {etc:.1f} mm. Rainfall: {rainfall:.1f} mm. "
            f"Soil contribution: {soil_con:.1f} mm. "
            f"Net deficit: {deficit:.1f} mm. {action}"
        )

        advisories.append({
            "field_id":             field_id,
            "crop_type":            crop,
            "stage":                stage,
            "etc_mm":               round(etc, 2),
            "rainfall_mm":          round(rainfall, 2),
            "soil_contrib_mm":      round(soil_con, 2),
            "deficit_mm":           round(deficit, 2),
            "irrigation_needed_mm": round(irr_needed, 1),
            "urgency":              urgency,
            "message":              message,
            "latitude":             lat,
            "longitude":            lon,
        })

    n_crit = sum(1 for a in advisories if a["urgency"] == "CRITICAL")
    n_warn = sum(1 for a in advisories if a["urgency"] == "WARNING")
    logger.info(f"  Advisories: {n_crit} CRITICAL | {n_warn} WARNING | "
                f"{len(advisories)-n_crit-n_warn} OK")

    return advisories
