# CropSat AI 🛰️
## AI-Driven Automated Crop Type, Moisture Stress Detection & Irrigation Advisory System
### Fused Optical & Microwave Satellite Data Architecture

**Bharatiya Antariksh Hackathon 2026**

---

## 🏗️ Project Architecture

```
isro-hackathon/
├── app.py                          ← Streamlit UI (main entry point)
├── requirements.txt                ← Python dependencies
├── generate_test_data.py           ← Synthetic data generator (validation only)
│
├── pipeline/
│   ├── __init__.py
│   ├── config.py                   ← ⭐ FILE PATHS & CONSTANTS — Edit this first
│   ├── data_ingestion.py           ← Part 1: Data loading & temporal alignment
│   ├── feature_engineering.py      ← Part 2: VCI, SMI, phenology tracking
│   ├── ml_core.py                  ← Part 3: RF classifier, validation metrics
│   ├── fao56_engine.py             ← Part 4: FAO-56 water budget & advisories
│   └── visualization.py            ← Chart & map rendering helpers
│
├── data/
│   ├── satellite_features.csv      ← 🔴 Place YOUR real dataset here
│   ├── ground_truth_labels.csv     ← 🔴 Place YOUR ground truth here
│   ├── meteorological_data.csv     ← 🔴 Place YOUR meteo data here
│   └── sample_schema/
│       ├── satellite_features_SCHEMA.csv   ← Reference column format
│       ├── ground_truth_labels_SCHEMA.csv
│       └── meteorological_data_SCHEMA.csv
│
└── exports/                        ← Generated advisory JSON/CSV output
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Validate Pipeline (with synthetic test data)
```bash
# Generate test CSVs to verify the pipeline runs
python generate_test_data.py

# Launch the Streamlit dashboard
streamlit run app.py
```

### 3. Plug In Your Real Data
Replace the files in `data/` with your actual datasets (see schema below), then run:
```bash
streamlit run app.py
```

---

## 📋 Input Data Schemas

### `data/satellite_features.csv`
| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `field_id` | str | — | Unique parcel identifier (e.g. "FLD_001") |
| `date` | str | ISO-8601 | 8-day composite date (e.g. "2025-06-01") |
| `ndvi` | float | −1 to 1 | Normalised Difference Vegetation Index |
| `ndwi` | float | −1 to 1 | Normalised Difference Water Index |
| `vv_db` | float | dB | Sentinel-1 VV backscatter |
| `vh_db` | float | dB | Sentinel-1 VH backscatter |
| `vh_vv_ratio` | float | — | Linear VH/VV cross-pol ratio (optional) |
| `latitude` | float | — | Centroid latitude (optional, for map) |
| `longitude` | float | — | Centroid longitude (optional, for map) |

### `data/ground_truth_labels.csv`
| Column | Type | Description |
|--------|------|-------------|
| `field_id` | str | Must match satellite features |
| `crop_type` | str | e.g. "Wheat", "Rice", "Cotton" |
| `season` | str | "Kharif" / "Rabi" / "Zaid" (optional) |
| `survey_date` | str | ISO-8601 ground survey date (optional) |

### `data/meteorological_data.csv`
| Column | Type | Description |
|--------|------|-------------|
| `field_id` | str | Must match satellite features |
| `date` | str | ISO-8601, aligned to satellite composites |
| `rainfall_mm` | float | 8-day accumulated rainfall (mm) |
| `eto_mm` | float | FAO-56 reference evapotranspiration (mm/8-day) |
| `soil_moisture_pct` | float | Volumetric soil moisture 0–100% |

---

## 🔬 Technical Pipeline

### Part 1 — Data Ingestion (`data_ingestion.py`)
- Loads 3 CSV inputs and merges on `field_id` + `date`
- Temporal alignment to regular 8-day grid
- Linear interpolation for cloud-gap filling

### Part 2 — Feature Engineering (`feature_engineering.py`)
- **VCI** (Vegetation Condition Index) — Kogan (1995)
- **SMI** (Soil Moisture Index) — SAR-blended
- **Savitzky-Golay smoothing** for phenology extraction
- **Phenology staging**: Sowing → Vegetative → Flowering → Maturity

### Part 3 — ML Classifier (`ml_core.py`)
- Random Forest with StandardScaler + median imputer pipeline
- Stratified 75/25 train/test split
- Metrics: Accuracy, Precision, Recall, F1, **Cohen's Kappa (κ)**
- Target: **>85% accuracy**, **κ > 0.80**

### Part 4 — FAO-56 Engine (`fao56_engine.py`)
- **ETc = Kc × ETo** with stage-specific Kc for 14 crop types
- 8-day water balance: ETc − (Rainfall + Soil Moisture Contribution)
- Urgency classification: CRITICAL / WARNING / OK
- Actionable irrigation directives per field

### Part 5 — Streamlit Dashboard (`app.py`)
- Dark-themed, glassmorphism UI
- KPI cards, live alert feed, time-series charts
- Interactive Folium map with deficit overlays
- JSON/CSV export of advisory payloads

---

## 🌾 Supported Crop Types (FAO-56 Kc Table)

| Crop | Sowing Kc | Vegetative Kc | Flowering Kc | Maturity Kc |
|------|-----------|---------------|--------------|-------------|
| Rice | 1.05 | 1.10 | **1.20** | 0.75 |
| Wheat | 0.40 | 0.85 | **1.15** | 0.65 |
| Cotton | 0.45 | 0.75 | **1.15** | 0.65 |
| Sugarcane | 0.55 | 0.90 | **1.25** | 0.75 |
| Maize | 0.40 | 0.80 | **1.20** | 0.60 |
| Soybean | 0.40 | 0.80 | **1.15** | 0.50 |
| Chickpea | 0.40 | 0.75 | **1.00** | 0.55 |
| + 7 more... | | | | |

---

## 📤 Exports
All advisory outputs are saved to `exports/` as:
- `advisory_YYYYMMDD_HHMMSS.json` — Field-level advisory payload
- `advisory_YYYYMMDD_HHMMSS.csv`  — Tabular advisory data

---

## 📚 References
1. Allen, R.G. et al. (1998). *FAO Irrigation and Drainage Paper No. 56*
2. Kogan, F.N. (1995). *Application of Vegetation Index and Brightness Temperature*
3. Chen, J. et al. (2004). *A simple method for reconstructing a high-quality NDVI time-series*
4. Ulaby, F.T. et al. (1982). *Microwave Remote Sensing*
5. Jönsson, P. & Eklundh, L. (2004). *TIMESAT — A program for analyzing time-series of satellite sensor data*
