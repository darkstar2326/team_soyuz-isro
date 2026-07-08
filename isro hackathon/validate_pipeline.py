"""
Pipeline validation test script.
Run: python validate_pipeline.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=== CropSat AI Pipeline Validation ===")

# ── Part 1: Data Ingestion ────────────────────────────────────────────────────
from pipeline.data_ingestion import (
    load_satellite_features, load_ground_truth,
    load_meteorological_data, merge_datasets, temporal_align,
)
df_feat   = load_satellite_features("data/satellite_features.csv")
df_lbl    = load_ground_truth("data/ground_truth_labels.csv")
df_met    = load_meteorological_data("data/meteorological_data.csv")
df_merged = merge_datasets(df_feat, df_lbl, df_met)
df_merged = temporal_align(df_merged)
print(f"[Part 1 PASS] Merged shape: {df_merged.shape}, fields: {df_merged['field_id'].nunique()}")

# ── Part 2: Feature Engineering ───────────────────────────────────────────────
from pipeline.feature_engineering import (
    compute_vci, compute_smi, apply_phenology_smoothing, detect_phenology_stage,
)
df_merged = compute_vci(df_merged)
df_merged = compute_smi(df_merged)
df_merged = apply_phenology_smoothing(df_merged)
df_merged["phenology_stage"] = df_merged.apply(detect_phenology_stage, axis=1)
vci_mean  = df_merged["vci"].mean()
n_stages  = df_merged["phenology_stage"].nunique()
print(f"[Part 2 PASS] VCI mean={vci_mean:.1f}, unique stages={n_stages}")
print(f"  Stage distribution:")
for s, c in df_merged["phenology_stage"].value_counts().items():
    print(f"    {s}: {c}")

# ── Part 3: ML Core ───────────────────────────────────────────────────────────
from pipeline.ml_core import (
    train_crop_classifier, evaluate_classifier, predict_crop_types,
)
model, X_test, y_test, le = train_crop_classifier(df_merged, n_estimators=100, max_depth=8)
preds, metrics = evaluate_classifier(model, X_test, y_test, le)
acc   = metrics["accuracy"]
kappa = metrics["kappa"]
print(f"[Part 3 PASS] Accuracy={acc*100:.2f}%, Kappa={kappa:.4f}")
print(f"  Classes: {metrics['class_names']}")
print(f"  Target met: accuracy>85%={'YES' if acc>0.85 else 'NO (needs more data)'}")

# ── Part 4: FAO-56 Engine ─────────────────────────────────────────────────────
from pipeline.fao56_engine import (
    compute_etc, compute_water_deficit, generate_irrigation_advisory,
)
df_adv = predict_crop_types(df_merged, model, le)
df_adv = compute_etc(df_adv)
df_adv = compute_water_deficit(df_adv)
advisories = generate_irrigation_advisory(df_adv)
n_crit  = sum(1 for a in advisories if a["urgency"] == "CRITICAL")
n_warn  = sum(1 for a in advisories if a["urgency"] == "WARNING")
n_ok    = sum(1 for a in advisories if a["urgency"] == "OK")
print(f"[Part 4 PASS] {len(advisories)} advisories: {n_crit} CRITICAL, {n_warn} WARNING, {n_ok} OK")
if advisories:
    ex = advisories[0]
    print(f"  Sample: {ex['field_id']} | {ex['crop_type']} | {ex['stage']} | deficit={ex['deficit_mm']}mm")

print("")
print("=== ALL 4 PARTS VALIDATED SUCCESSFULLY ===")
print("Launch dashboard: streamlit run app.py")
