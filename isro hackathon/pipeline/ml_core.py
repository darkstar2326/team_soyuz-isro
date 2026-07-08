"""
================================================================================
pipeline/ml_core.py
CropSat AI — Part 3: Supervised Machine Learning Analytical Core
================================================================================

RESPONSIBILITIES:
    • Build a Scikit-Learn Random Forest (or XGBoost) classification pipeline.
    • Train on the engineered feature matrix from time-series composites.
    • Evaluate with a full suite of agronomic accuracy metrics:
        Confusion Matrix, Precision, Recall, F1, Cohen's Kappa (κ).
    • Predict crop types for the full dataset to drive FAO-56 advisories.

TARGET METRIC:
    > 85% Overall Accuracy on the held-out test set (Hackathon requirement).
    Cohen's Kappa κ > 0.80 is the secondary target.

DEPENDENCIES:
    scikit-learn ≥ 1.3
    xgboost ≥ 2.0 (optional — falls back to RandomForest if not installed)
    pandas, numpy
================================================================================
"""

import logging
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, cohen_kappa_score,
    confusion_matrix, classification_report,
)
from sklearn.impute import SimpleImputer

from .config import (
    RANDOM_STATE, TEST_SPLIT_RATIO, ML_FEATURE_COLUMNS,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 3.1  CLASSIFIER TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def train_crop_classifier(
    df:           pd.DataFrame,
    n_estimators: int = 150,
    max_depth:    int = 10,
) -> Tuple[Pipeline, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Train a Random Forest (or XGBoost) crop classification pipeline on the
    engineered time-series feature matrix.

    Feature Matrix Construction
    ---------------------------
    The classifier ingests a per-observation feature vector built from
    the columns defined in config.ML_FEATURE_COLUMNS:

        [ndvi, ndwi, vv_db, vh_db, vh_vv_ratio, vci, smi,
         soil_moisture_pct, day_of_year, smoothed_ndvi]

    Each row represents one field × one 8-day composite period.
    The label (y) is the ground-truth crop_type.

    Model Architecture
    ------------------
    The pipeline wraps three sequential steps:
        1. SimpleImputer(strategy='median')  — handles residual NaNs
        2. StandardScaler()                 — z-normalises all features
        3. RandomForestClassifier           — ensemble tree classifier

    If XGBoost is available, a comment block shows how to substitute it.

    Parameters
    ----------
    df           : pd.DataFrame — Full merged+engineered DataFrame.
    n_estimators : int          — Number of trees in the Random Forest.
    max_depth    : int          — Maximum tree depth (regularisation).

    Returns
    -------
    model        : sklearn.pipeline.Pipeline — Trained pipeline.
    X_test       : np.ndarray               — Held-out feature matrix.
    y_test       : np.ndarray               — Held-out encoded labels.
    label_encoder: LabelEncoder             — Fitted label encoder.

    Raises
    ------
    ValueError
        If the DataFrame has fewer than 2 unique crop classes.
    """
    logger.info("Preparing feature matrix for ML training …")

    # ── Select available feature columns ──────────────────────────────────────
    available_features = [c for c in ML_FEATURE_COLUMNS if c in df.columns]
    missing_features   = [c for c in ML_FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        logger.warning(f"  Feature columns not found (will be skipped): {missing_features}")

    if len(available_features) < 3:
        raise ValueError(
            f"Too few feature columns available: {available_features}\n"
            "Ensure the data pipeline ran successfully and produced VCI/SMI columns."
        )

    # ── Filter to labelled observations only ──────────────────────────────────
    df_labelled = df[df["crop_type"] != "Unknown"].copy()
    if df_labelled.empty:
        raise ValueError(
            "No labelled observations found (all crop_type == 'Unknown').\n"
            "Ensure ground_truth_labels.csv is loaded and field_ids match."
        )

    logger.info(f"  Labelled observations: {len(df_labelled):,} rows across "
                f"{df_labelled['crop_type'].nunique()} crop classes")

    # ── Encode target labels ───────────────────────────────────────────────────
    le = LabelEncoder()
    y  = le.fit_transform(df_labelled["crop_type"])

    if len(le.classes_) < 2:
        raise ValueError(
            f"Only 1 unique crop class found: {le.classes_}. "
            "Need ≥ 2 classes for classification."
        )

    X = df_labelled[available_features].values.astype(float)

    # ── Stratified Train / Test Split ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SPLIT_RATIO,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── Build Pipeline ─────────────────────────────────────────────────────────
    #
    # ┌── XGBoost Alternative ────────────────────────────────────────────────┐
    # │  To use XGBoost instead of RandomForest, replace the Pipeline below  │
    # │  with:                                                                │
    # │                                                                       │
    # │  from xgboost import XGBClassifier                                   │
    # │  clf = XGBClassifier(                                                 │
    # │      n_estimators=n_estimators,                                       │
    # │      max_depth=max_depth,                                             │
    # │      learning_rate=0.05,                                              │
    # │      subsample=0.8,                                                   │
    # │      colsample_bytree=0.8,                                            │
    # │      use_label_encoder=False,                                         │
    # │      eval_metric='mlogloss',                                          │
    # │      random_state=RANDOM_STATE,                                       │
    # │  )                                                                    │
    # └───────────────────────────────────────────────────────────────────────┘

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",        # handles class imbalance
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     classifier),
    ])

    logger.info(f"  Training RandomForest (n_estimators={n_estimators}, max_depth={max_depth}) …")
    model.fit(X_train, y_train)
    logger.info("  Training complete.")

    return model, X_test, y_test, le


# ══════════════════════════════════════════════════════════════════════════════
# 3.2  CLASSIFIER EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_classifier(
    model:         Pipeline,
    X_test:        np.ndarray,
    y_test:        np.ndarray,
    label_encoder: LabelEncoder,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Evaluate the trained classifier on the held-out test set and return a
    comprehensive metrics dictionary.

    Metrics Computed
    ----------------
    accuracy          : Overall accuracy (proportion of correct predictions)
    precision         : Weighted-average precision across all classes
    recall            : Weighted-average recall (sensitivity)
    f1                : Weighted F1 score
    kappa             : Cohen's Kappa (κ) — measures agreement beyond chance
    confusion_matrix  : Class × Class confusion matrix (numpy array)
    class_names       : Human-readable class labels
    report_df         : Full per-class classification report as DataFrame
    feature_importance_df : Feature importance ranking DataFrame

    HACKATHON TARGET:
        accuracy > 0.85 AND kappa > 0.80

    Parameters
    ----------
    model         : Trained sklearn Pipeline.
    X_test        : np.ndarray — Test feature matrix.
    y_test        : np.ndarray — True encoded labels.
    label_encoder : LabelEncoder — For decoding class indices.

    Returns
    -------
    preds   : np.ndarray      — Predicted encoded labels.
    metrics : dict            — All computed metrics.
    """
    logger.info("Evaluating classifier …")
    preds = model.predict(X_test)
    class_names = list(label_encoder.classes_)

    acc       = accuracy_score(y_test, preds)
    prec      = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec       = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1        = f1_score(y_test, preds, average="weighted", zero_division=0)
    kappa     = cohen_kappa_score(y_test, preds)
    cm        = confusion_matrix(y_test, preds)
    report    = classification_report(
        y_test, preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    logger.info(f"  Overall Accuracy  : {acc*100:.2f}%")
    logger.info(f"  Weighted Precision: {prec*100:.2f}%")
    logger.info(f"  Weighted Recall   : {rec*100:.2f}%")
    logger.info(f"  Weighted F1       : {f1*100:.2f}%")
    logger.info(f"  Cohen's Kappa (κ) : {kappa:.4f}")

    if acc < 0.85:
        logger.warning(
            f"  ⚠ Accuracy {acc*100:.1f}% is below hackathon target of 85%.\n"
            "    Consider: more training data, feature engineering, or XGBoost."
        )
    else:
        logger.info("  ✓ Hackathon accuracy target of 85% achieved.")

    # ── Feature importance DataFrame ──────────────────────────────────────────
    clf_step = model.named_steps["clf"]
    fi_df    = None
    if hasattr(clf_step, "feature_importances_"):
        # Retrieve feature names from the scaler's input
        from .config import ML_FEATURE_COLUMNS
        feat_names = [c for c in ML_FEATURE_COLUMNS if c in ML_FEATURE_COLUMNS]
        # Align lengths
        importances = clf_step.feature_importances_
        n = min(len(importances), len(feat_names))
        fi_df = pd.DataFrame({
            "feature":    feat_names[:n],
            "importance": importances[:n],
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    # ── Per-class report DataFrame ────────────────────────────────────────────
    report_rows = []
    for cls_name in class_names:
        if cls_name in report:
            report_rows.append({
                "Class":     cls_name,
                "Precision": round(report[cls_name]["precision"], 4),
                "Recall":    round(report[cls_name]["recall"],    4),
                "F1-Score":  round(report[cls_name]["f1-score"],  4),
                "Support":   int(report[cls_name]["support"]),
            })
    report_df = pd.DataFrame(report_rows).set_index("Class")

    metrics = {
        "accuracy":              acc,
        "precision":             prec,
        "recall":                rec,
        "f1":                    f1,
        "kappa":                 kappa,
        "confusion_matrix":      cm,
        "class_names":           class_names,
        "report_df":             report_df,
        "feature_importance_df": fi_df,
    }
    return preds, metrics


# ══════════════════════════════════════════════════════════════════════════════
# 3.3  PREDICT CROP TYPES (Full Dataset)
# ══════════════════════════════════════════════════════════════════════════════

def predict_crop_types(
    df:            pd.DataFrame,
    model:         Pipeline,
    label_encoder: LabelEncoder,
) -> pd.DataFrame:
    """
    Apply the trained classifier to the full dataset to generate per-row
    crop type predictions.  This is required so FAO-56 can look up crop
    coefficients (Kc) for each observation — including fields that were
    not in the test set.

    Parameters
    ----------
    df            : pd.DataFrame — Full merged+engineered DataFrame.
    model         : Trained sklearn Pipeline.
    label_encoder : LabelEncoder — For decoding predicted class indices.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with two new columns:
            · predicted_crop       : str   — Decoded crop label
            · prediction_proba_max : float — Maximum class probability (0–1)
    """
    from .config import ML_FEATURE_COLUMNS

    available_features = [c for c in ML_FEATURE_COLUMNS if c in df.columns]
    X_full = df[available_features].values.astype(float)

    # Handle NaNs in prediction input
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X_full = imp.fit_transform(X_full)

    y_pred       = model.predict(X_full)
    y_proba      = model.predict_proba(X_full)
    proba_max    = y_proba.max(axis=1)

    df = df.copy()
    df["predicted_crop"]       = label_encoder.inverse_transform(y_pred)
    df["prediction_proba_max"] = proba_max

    logger.info(f"  Crop predictions generated for {len(df):,} observations")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3.4  CROSS-VALIDATION WRAPPER (Optional Deep Evaluation)
# ══════════════════════════════════════════════════════════════════════════════

def cross_validate_classifier(
    df:           pd.DataFrame,
    n_estimators: int = 150,
    max_depth:    int = 10,
    n_folds:      int = 5,
) -> Dict[str, Any]:
    """
    Run stratified k-fold cross-validation and return mean ± std metrics.

    Use this for a more robust estimate of generalisation performance,
    especially when the dataset is small (< 2000 labelled observations).

    Parameters
    ----------
    df           : pd.DataFrame
    n_estimators : int
    max_depth    : int
    n_folds      : int — Number of CV folds (default: 5)

    Returns
    -------
    dict : Keys: accuracy_mean, accuracy_std, kappa_mean, kappa_std
    """
    from .config import ML_FEATURE_COLUMNS

    available_features = [c for c in ML_FEATURE_COLUMNS if c in df.columns]
    df_labelled = df[df["crop_type"] != "Unknown"].copy()
    le = LabelEncoder()
    y  = le.fit_transform(df_labelled["crop_type"])
    X  = df_labelled[available_features].values.astype(float)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    acc_scores, kappa_scores = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        clf = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[test_idx])
        acc_scores.append(accuracy_score(y[test_idx], preds))
        kappa_scores.append(cohen_kappa_score(y[test_idx], preds))
        logger.info(f"  Fold {fold+1}/{n_folds}: acc={acc_scores[-1]*100:.1f}%")

    result = {
        "accuracy_mean": np.mean(acc_scores),
        "accuracy_std":  np.std(acc_scores),
        "kappa_mean":    np.mean(kappa_scores),
        "kappa_std":     np.std(kappa_scores),
    }
    logger.info(f"  CV Accuracy: {result['accuracy_mean']*100:.1f}% ± {result['accuracy_std']*100:.1f}%")
    return result
