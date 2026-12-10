"""
Classification Pipeline  (Person 3 — Steps 3, 4, 5)
=====================================================
Classifies each (sample, node) into one of five marine condition categories
based on the engineered features produced by feature_engineering.py.

CLASSIFICATION TARGET  (Step 3)
--------------------------------
Marine condition labels (per node per day):

  0  CALM            storm_index < 0.5  AND  sst_spatial_anomaly < 0.5
  1  MODERATE         storm_index ∈ [0.5, 1.5)
  2  ROUGH_SEAS       storm_index ≥ 1.5  OR  swh_pred > 2.5 m
  3  HEAT_STRESS      sst_spatial_anomaly ≥ 1.0  AND  storm_index < 1.0
  4  STORM            storm_index ≥ 2.5  OR  wind_speed_pred > 15 m/s

Priority order: STORM > ROUGH_SEAS > HEAT_STRESS > MODERATE > CALM.

OUTPUT (data/classification/)
------------------------------
  classifier.pkl              trained sklearn pipeline (scaler + model)
  label_encoder.json          integer → class name mapping
  classification_report.json  per-class precision / recall / F1 + confusion matrix
  classification_labels.npy   [S, N]  int8  predicted labels for test set
  classification_proba.npy    [S, N, 5]  float32  class probabilities
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
CLASS_DIR = ROOT / "data" / "classification"
CLASS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Class definitions
# ---------------------------------------------------------------------------
CLASS_NAMES = ["CALM", "MODERATE", "ROUGH_SEAS", "HEAT_STRESS", "STORM"]
N_CLASSES = len(CLASS_NAMES)

# Feature name index helpers  (must match feature_engineering.py FEATURE_NAMES)
_FEAT = {
    "current_magnitude": 0,
    "current_direction": 1,
    "sst_trend": 2,
    "salinity_change": 3,
    "pressure_change": 4,
    "wind_speed_pred": 5,
    "wind_direction_pred": 6,
    "wind_speed_change": 7,
    "wind_gust_proxy": 8,
    "swh_pred": 9,
    "wave_steepness": 10,
    "wave_energy_proxy": 11,
    "sst_spatial_anomaly": 12,
    "sst_7d_mean": 13,
    "sst_7d_std": 14,
    "sst_7d_range": 15,
    "sal_7d_mean": 16,
    "sal_7d_std": 17,
    "wind_7d_mean": 18,
    "wind_7d_std": 19,
    "pressure_7d_mean": 20,
    "swh_7d_mean": 21,
    "swh_7d_max": 22,
    "marine_heat_stress": 23,
    "storm_index": 24,
    "upwelling_proxy": 25,
}

CLASSIFIER_FEATURES = [
    "storm_index",
    "swh_pred",
    "wind_speed_pred",
    "sst_spatial_anomaly",
    "marine_heat_stress",
    "current_magnitude",
    "pressure_change",
    "wind_speed_change",
    "wave_steepness",
    "sst_7d_std",
    "swh_7d_max",
    "wind_7d_std",
]
CLASSIFIER_FEATURE_INDICES = [_FEAT[n] for n in CLASSIFIER_FEATURES]


# ---------------------------------------------------------------------------
# Labelling  (Step 3)
# ---------------------------------------------------------------------------

def create_labels(features: np.ndarray) -> np.ndarray:
    """
    Rule-based labelling per (sample, node) using engineered features.

    Parameters
    ----------
    features : [S, N, 26]

    Returns
    -------
    labels : [S, N]  int8
    """
    storm_idx  = features[:, :, _FEAT["storm_index"]]
    swh        = features[:, :, _FEAT["swh_pred"]]
    ws         = features[:, :, _FEAT["wind_speed_pred"]]
    sst_anom   = features[:, :, _FEAT["sst_spatial_anomaly"]]

    S, N = features.shape[:2]
    labels = np.zeros((S, N), dtype=np.int8)  # default: CALM (0)

    # Priority: MODERATE
    labels[(storm_idx >= 0.5) & (storm_idx < 1.5)] = 1

    # ROUGH_SEAS
    labels[(storm_idx >= 1.5) | (swh > 2.5)] = 2

    # HEAT_STRESS (overrides MODERATE but not ROUGH_SEAS)
    heat_mask = (sst_anom >= 1.0) & (storm_idx < 1.0)
    labels[heat_mask & (labels < 2)] = 3

    # STORM (highest priority)
    labels[(storm_idx >= 2.5) | (ws > 15.0)] = 4

    return labels


# ---------------------------------------------------------------------------
# Train classifier  (Steps 4, 5)
# ---------------------------------------------------------------------------

def train_classifier(
    features: np.ndarray,   # [S, N, 26]
    labels:   np.ndarray,   # [S, N]  int8
    model_name: str = "random_forest",
    test_size: float = 0.2,
    random_state: int = 42,
    n_sample_nodes: int = 5000,
) -> tuple[Pipeline, dict]:
    """
    Trains a classifier on a flattened subset of (sample, node) pairs.

    Subsampling is applied so that training is feasible on a laptop: for each
    sample we randomly pick `n_sample_nodes` nodes. With S=20 demo samples that
    yields 100 k training+validation pairs, which trains in seconds.

    Returns
    -------
    clf_pipeline : fitted sklearn Pipeline
    report_dict  : evaluation metrics dictionary
    """
    S, N, _ = features.shape

    rng = np.random.default_rng(random_state)
    node_indices = rng.integers(0, N, size=(S, n_sample_nodes))

    # Build flat arrays  [S * n_sample_nodes, n_features]
    X_sub = np.zeros((S * n_sample_nodes, len(CLASSIFIER_FEATURES)), dtype=np.float32)
    y_sub = np.zeros(S * n_sample_nodes, dtype=np.int8)
    for s in range(S):
        sl = slice(s * n_sample_nodes, (s + 1) * n_sample_nodes)
        X_sub[sl] = features[s, node_indices[s], :][:, CLASSIFIER_FEATURE_INDICES]
        y_sub[sl] = labels[s, node_indices[s]]

    # Chronological hold-out split when S >= 5 (train on earlier days, test on later days)
    # unless a class is missing from train/test, in which case fall back to stratified split.
    n_train_days = max(1, int(S * (1.0 - test_size)))
    split_cut = n_train_days * n_sample_nodes
    use_chrono = (S >= 5) and (len(np.unique(y_sub[:split_cut])) == len(np.unique(y_sub))) and (len(np.unique(y_sub[split_cut:])) >= 2)
    if use_chrono:
        train_idx = np.arange(0, split_cut)
        test_idx = np.arange(split_cut, len(y_sub))
        split_mode = "chronological"
    else:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(splitter.split(X_sub, y_sub))
        split_mode = "stratified_shuffle"

    X_train, X_test = X_sub[train_idx], X_sub[test_idx]
    y_train, y_test = y_sub[train_idx], y_sub[test_idx]
    print(f"Split mode: {split_mode}")

    print(f"\nTrain set : {len(X_train):,}  samples")
    print(f"Test set  : {len(X_test):,}  samples")
    print("Class distribution (train):")
    for c, name in enumerate(CLASS_NAMES):
        count = int((y_train == c).sum())
        pct = 100 * count / len(y_train)
        print(f"  {name:12s}: {count:6,}  ({pct:.1f}%)")

    # Choose model
    if model_name == "random_forest":
        base = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_name == "gradient_boosting":
        base = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=random_state,
        )
    elif model_name == "logistic":
        base = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    clf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", base),
    ])

    print(f"\nTraining {model_name}...")
    clf_pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = clf_pipeline.predict(X_test)
    acc  = float(accuracy_score(y_test, y_pred))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm   = confusion_matrix(y_test, y_pred, labels=list(range(N_CLASSES))).tolist()

    cr = classification_report(
        y_test, y_pred,
        labels=list(range(N_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print(f"\nAccuracy      : {acc:.4f}")
    print(f"Weighted F1   : {f1_w:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, y_pred,
        labels=list(range(N_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    # Feature importance (RF only)
    feature_importance = {}
    clf_step = clf_pipeline.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        imps = clf_step.feature_importances_
        for name, imp in sorted(
            zip(CLASSIFIER_FEATURES, imps),
            key=lambda x: -x[1],
        ):
            feature_importance[name] = float(imp)

    report_dict = {
        "model": model_name,
        "split_mode": split_mode,
        "accuracy": acc,
        "weighted_f1": f1_w,
        "class_names": CLASS_NAMES,
        "per_class": cr,
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
        "classifier_features": CLASSIFIER_FEATURES,
    }

    return clf_pipeline, report_dict


# ---------------------------------------------------------------------------
# Full inference on features array
# ---------------------------------------------------------------------------

def predict_all(
    clf_pipeline: Pipeline,
    features: np.ndarray,          # [S, N, 26]
    batch_size: int = 50000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the trained classifier over all (sample, node) pairs.

    Returns
    -------
    labels : [S, N]  int8
    proba  : [S, N, 5]  float32
    """
    S, N, _ = features.shape
    labels = np.zeros((S, N), dtype=np.int8)
    has_proba = hasattr(clf_pipeline.named_steps["clf"], "predict_proba")
    proba = np.zeros((S, N, N_CLASSES), dtype=np.float32)

    # Flatten → batched predict → reshape
    flat = features[:, :, CLASSIFIER_FEATURE_INDICES].reshape(-1, len(CLASSIFIER_FEATURES))
    total = flat.shape[0]

    all_preds = np.empty(total, dtype=np.int8)
    all_proba = np.zeros((total, N_CLASSES), dtype=np.float32)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = flat[start:end]
        all_preds[start:end] = clf_pipeline.predict(batch)
        if has_proba:
            all_proba[start:end] = clf_pipeline.predict_proba(batch)
        print(f"\rInference: {end}/{total}", end="", flush=True)

    print()
    labels = all_preds.reshape(S, N)
    proba  = all_proba.reshape(S, N, N_CLASSES)
    return labels, proba


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="PIGT classification pipeline (Person 3 Steps 3-5)"
    )
    parser.add_argument(
        "--features", type=Path,
        default=FEATURE_DIR / "features.npy",
        help="Engineered feature array [S, N, 26]"
    )
    parser.add_argument(
        "--model", choices=["random_forest", "gradient_boosting", "logistic"],
        default="random_forest",
        help="Classifier model to train"
    )
    parser.add_argument(
        "--n-sample-nodes", type=int, default=5000,
        help="Nodes sampled per sequence for training (memory/speed control)"
    )
    cfg = parser.parse_args(args)

    print("=" * 70)
    print("PIGT — Classification Pipeline")
    print("=" * 70)

    if not cfg.features.exists():
        print(f"\n[ERROR] Feature file not found: {cfg.features}")
        print("Run feature_engineering.py (--demo) first.")
        sys.exit(1)

    print(f"\nLoading features from {cfg.features}...")
    features = np.load(cfg.features).astype(np.float32)
    print(f"Features shape: {features.shape}")

    # Step 3: create labels (prefer observed ground-truth hazards if physical_summary.npz exists)
    phys_summary_path = FEATURE_DIR / "physical_summary.npz"
    if phys_summary_path.exists():
        print("\nCreating observed ground-truth hazard labels from physical_summary.npz...")
        obs_features = np.load(phys_summary_path)["obs_features"].astype(np.float32)
        labels_true = create_labels(obs_features)
        label_source = "observed_ground_truth"
    else:
        print("\nCreating classification labels from engineered features (demo/fallback)...")
        labels_true = create_labels(features)
        label_source = "forecast_rules"
    print(f"Label source: {label_source}")
    print("Label distribution (all samples × nodes):")
    for c, name in enumerate(CLASS_NAMES):
        count = int((labels_true == c).sum())
        pct = 100 * count / labels_true.size
        print(f"  {name:12s}: {count:12,}  ({pct:.2f}%)")

    # Steps 4 & 5: train and evaluate
    clf_pipeline, report = train_classifier(
        features, labels_true,
        model_name=cfg.model,
        n_sample_nodes=cfg.n_sample_nodes,
    )
    report["label_source"] = label_source

    # Full inference
    print("\nRunning full inference over all nodes...")
    pred_labels, pred_proba = predict_all(clf_pipeline, features)

    # Save
    out_clf     = CLASS_DIR / "classifier.pkl"
    out_enc     = CLASS_DIR / "label_encoder.json"
    out_report  = CLASS_DIR / "classification_report.json"
    out_labels  = CLASS_DIR / "classification_labels.npy"
    out_proba   = CLASS_DIR / "classification_proba.npy"

    with open(out_clf, "wb") as f:
        pickle.dump(clf_pipeline, f)

    with open(out_enc, "w", encoding="utf-8") as f:
        json.dump({str(i): name for i, name in enumerate(CLASS_NAMES)}, f, indent=2)

    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    np.save(out_labels, pred_labels)
    np.save(out_proba,  pred_proba)

    print(f"\nSaved classifier     : {out_clf}")
    print(f"Saved label encoder  : {out_enc}")
    print(f"Saved report         : {out_report}")
    print(f"Saved pred labels    : {out_labels}  {pred_labels.shape}")
    print(f"Saved pred proba     : {out_proba}  {pred_proba.shape}")

    print("\n" + "=" * 70)
    print("Classification pipeline complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
