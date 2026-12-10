"""
Recommendation Engine  (Person 3 — Step 6)
==========================================
Maps marine forecast conditions + classification result to structured,
actionable recommendations for three maritime stakeholder groups:
fisheries, shipping, and coastal management.

For every (sample, node) the engine produces:
  - A recommendation tier  (GREEN / AMBER / RED / BLACK)
  - A short human-readable advisory
  - Quantitative thresholds that triggered it
  - Contributing feature values

This module can be used:
  (a) As a Python library imported by the dashboard backend
  (b) As a CLI script  (python recommendation.py --demo)

OUTPUT (data/recommendations/)
--------------------------------
  recommendations.json     per-sample spatial summary (mean, worst-case)
  recommendation_labels.npy  [S, N]  int8  tier label per node
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
CLASS_DIR   = ROOT / "data" / "classification"
REC_DIR     = ROOT / "data" / "recommendations"
REC_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["CALM", "MODERATE", "ROUGH_SEAS", "HEAT_STRESS", "STORM"]

# Recommendation tiers — 0=GREEN, 1=AMBER, 2=RED, 3=BLACK
TIER_NAMES   = ["GREEN",  "AMBER",   "RED",     "BLACK"]
TIER_COLOURS = ["#22c55e", "#f59e0b", "#ef4444", "#111827"]

# ---------------------------------------------------------------------------
# Stakeholder advisory templates
# ---------------------------------------------------------------------------
_ADVISORIES: dict[str, dict[str, dict]] = {
    # marine_class -> sector -> {tier, short, detail}
    "CALM": {
        "fisheries":  {"tier": 0, "short": "Favourable fishing conditions.",
                       "detail": "Low wave height and moderate currents support safe offshore operations."},
        "shipping":   {"tier": 0, "short": "Normal vessel operations.",
                       "detail": "Sea state is calm. Standard watch schedules apply."},
        "coastal":    {"tier": 0, "short": "No coastal hazard.",
                       "detail": "Calm conditions; routine monitoring sufficient."},
    },
    "MODERATE": {
        "fisheries":  {"tier": 1, "short": "Exercise caution for small craft.",
                       "detail": "Moderate wave action and variable winds. Smaller vessels should stay close to port."},
        "shipping":   {"tier": 0, "short": "Minor sea-state advisory.",
                       "detail": "Moderate swell may cause minor deck wetness. Standard precautions recommended."},
        "coastal":    {"tier": 1, "short": "Elevated wave run-up possible.",
                       "detail": "Monitor nearshore wave conditions; alert sensitive coastal infrastructure."},
    },
    "ROUGH_SEAS": {
        "fisheries":  {"tier": 2, "short": "Avoid offshore fishing.",
                       "detail": "Significant wave height exceeds safe limits for small and medium craft."},
        "shipping":   {"tier": 1, "short": "Reduce speed; secure cargo.",
                       "detail": "SWH > 2.5 m expected. Adjust routing to minimise beam seas exposure."},
        "coastal":    {"tier": 2, "short": "Coastal flooding risk.",
                       "detail": "High swell may overtop low-lying coastal areas. Issue public advisory."},
    },
    "HEAT_STRESS": {
        "fisheries":  {"tier": 1, "short": "Thermal stress on marine life.",
                       "detail": "SST anomaly is elevated. Potential bleaching or fish movement changes."},
        "shipping":   {"tier": 0, "short": "No operational impact.",
                       "detail": "Elevated SST has no direct shipping hazard at this severity."},
        "coastal":    {"tier": 2, "short": "Coral/ecosystem alert.",
                       "detail": "Positive SST anomaly ≥ 1 °C above spatial mean. Alert marine protected area managers."},
    },
    "STORM": {
        "fisheries":  {"tier": 3, "short": "ALL VESSELS RETURN TO PORT.",
                       "detail": "Storm-force winds and extreme wave heights. Do not venture offshore."},
        "shipping":   {"tier": 2, "short": "Divert or delay transit.",
                       "detail": "Wind > 15 m/s and/or storm index ≥ 2.5. Seek shelter if in Bay of Bengal."},
        "coastal":    {"tier": 3, "short": "Issue cyclone/storm warning.",
                       "detail": "Extreme conditions imminent. Activate evacuation protocols for low-lying coastal zones."},
    },
}

# Feature indices (must match feature_engineering.py FEATURE_NAMES)
_FEAT = {
    "storm_index": 24, "swh_pred": 9,
    "wind_speed_pred": 5, "sst_spatial_anomaly": 12,
    "current_magnitude": 0, "pressure_change": 4,
    "marine_heat_stress": 23,
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class NodeRecommendation:
    marine_class: str
    fisheries_tier: int
    fisheries_advisory: str
    shipping_tier: int
    shipping_advisory: str
    coastal_tier: int
    coastal_advisory: str
    overall_tier: int          # worst across sectors
    storm_index: float
    swh_m: float
    wind_speed_ms: float
    sst_anomaly_c: float
    current_mag_ms: float
    pressure_change_hpa: float

    @property
    def overall_tier_name(self) -> str:
        return TIER_NAMES[self.overall_tier]

    @property
    def overall_colour(self) -> str:
        return TIER_COLOURS[self.overall_tier]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def generate_recommendations(
    pred_labels: np.ndarray,   # [S, N]  int8
    features:    np.ndarray,   # [S, N, 26]
) -> tuple[np.ndarray, list[dict]]:
    """
    Produce recommendation tiers for each (sample, node).

    Returns
    -------
    tier_labels  : [S, N]  int8  overall tier per node
    sample_summaries : list of per-sample spatial summary dicts
    """
    S, N = pred_labels.shape
    tier_labels = np.zeros((S, N), dtype=np.int8)
    sample_summaries = []

    tier_fish_lut = np.array([_ADVISORIES[c]["fisheries"]["tier"] for c in CLASS_NAMES], dtype=np.int8)
    tier_ship_lut = np.array([_ADVISORIES[c]["shipping"]["tier"] for c in CLASS_NAMES], dtype=np.int8)
    tier_coast_lut = np.array([_ADVISORIES[c]["coastal"]["tier"] for c in CLASS_NAMES], dtype=np.int8)

    for s in range(S):
        labels_s = pred_labels[s]    # [N]
        feats_s  = features[s]       # [N, 26]

        tiers_fisheries = tier_fish_lut[labels_s]
        tiers_shipping  = tier_ship_lut[labels_s]
        tiers_coastal   = tier_coast_lut[labels_s]

        overall = np.maximum(tiers_fisheries,
                  np.maximum(tiers_shipping, tiers_coastal))
        tier_labels[s] = overall

        # Spatial summary
        class_counts = {name: int((labels_s == i).sum()) for i, name in enumerate(CLASS_NAMES)}
        dominant_idx = int(np.bincount(labels_s.ravel(), minlength=len(CLASS_NAMES)).argmax())
        dominant_class = CLASS_NAMES[dominant_idx]
        worst_tier = int(overall.max())

        summary = {
            "sample_index": s,
            "class_distribution": class_counts,
            "worst_tier": worst_tier,
            "worst_tier_name": TIER_NAMES[worst_tier],
            "worst_tier_colour": TIER_COLOURS[worst_tier],
            "pct_nodes_red_or_black": float(100 * (overall >= 2).mean()),
            "pct_nodes_storm": float(100 * (labels_s == 4).mean()),
            "mean_storm_index": float(feats_s[:, _FEAT["storm_index"]].mean()),
            "mean_swh_m": float(feats_s[:, _FEAT["swh_pred"]].mean()),
            "max_swh_m": float(feats_s[:, _FEAT["swh_pred"]].max()),
            "mean_wind_speed_ms": float(feats_s[:, _FEAT["wind_speed_pred"]].mean()),
            "max_wind_speed_ms": float(feats_s[:, _FEAT["wind_speed_pred"]].max()),
            "mean_sst_anomaly_c": float(feats_s[:, _FEAT["sst_spatial_anomaly"]].mean()),
            "advisories": {
                "fisheries": _ADVISORIES[dominant_class]["fisheries"]["short"],
                "shipping":  _ADVISORIES[dominant_class]["shipping"]["short"],
                "coastal":   _ADVISORIES[dominant_class]["coastal"]["short"],
            },
        }
        sample_summaries.append(summary)
        print(f"\rRecommendations: {s + 1}/{S}", end="", flush=True)

    print()
    return tier_labels, sample_summaries


def advisory_for_node(
    marine_class: str,
    storm_index: float,
    swh_m: float,
    wind_speed_ms: float,
    sst_anomaly: float,
    current_mag: float,
    pressure_change: float,
) -> NodeRecommendation:
    """
    Generate a structured recommendation for a single node (used by dashboard).
    """
    adv = _ADVISORIES.get(marine_class, _ADVISORIES["CALM"])
    overall_tier = max(
        adv["fisheries"]["tier"],
        adv["shipping"]["tier"],
        adv["coastal"]["tier"],
    )
    return NodeRecommendation(
        marine_class=marine_class,
        fisheries_tier=adv["fisheries"]["tier"],
        fisheries_advisory=adv["fisheries"]["detail"],
        shipping_tier=adv["shipping"]["tier"],
        shipping_advisory=adv["shipping"]["detail"],
        coastal_tier=adv["coastal"]["tier"],
        coastal_advisory=adv["coastal"]["detail"],
        overall_tier=overall_tier,
        storm_index=round(storm_index, 3),
        swh_m=round(swh_m, 3),
        wind_speed_ms=round(wind_speed_ms, 3),
        sst_anomaly_c=round(sst_anomaly, 3),
        current_mag_ms=round(current_mag, 3),
        pressure_change_hpa=round(pressure_change, 3),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="PIGT recommendation engine (Person 3 Step 6)"
    )
    parser.add_argument(
        "--labels", type=Path,
        default=CLASS_DIR / "classification_labels.npy",
        help="Classification label array [S, N]  int8"
    )
    parser.add_argument(
        "--features", type=Path,
        default=FEATURE_DIR / "features.npy",
        help="Engineered feature array [S, N, 26]"
    )
    cfg = parser.parse_args(args)

    print("=" * 70)
    print("PIGT — Recommendation Engine")
    print("=" * 70)

    for p, name in [(cfg.labels, "labels"), (cfg.features, "features")]:
        if not p.exists():
            print(f"\n[ERROR] {name} file not found: {p}")
            print("Run feature_engineering.py and train_classifier.py first.")
            sys.exit(1)

    print("\nLoading arrays...")
    pred_labels = np.load(cfg.labels)
    features    = np.load(cfg.features)
    print(f"Labels   : {pred_labels.shape}")
    print(f"Features : {features.shape}")

    print("\nGenerating recommendations...")
    tier_labels, summaries = generate_recommendations(pred_labels, features)

    # Aggregated report
    out_json   = REC_DIR / "recommendations.json"
    out_tiers  = REC_DIR / "recommendation_labels.npy"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "tier_names": TIER_NAMES,
            "tier_colours": TIER_COLOURS,
            "class_names": CLASS_NAMES,
            "advisories_schema": _ADVISORIES,
            "per_sample": summaries,
        }, f, indent=2)

    np.save(out_tiers, tier_labels)

    print(f"\nSaved recommendations : {out_json}")
    print(f"Saved tier labels     : {out_tiers}  {tier_labels.shape}")

    # Print a summary
    print("\n--- Recommendation summary across all samples ---")
    all_worst = [s["worst_tier_name"] for s in summaries]
    for tier in TIER_NAMES:
        count = all_worst.count(tier)
        print(f"  {tier:6s}: {count} sample(s)")

    print("\n" + "=" * 70)
    print("Recommendation engine complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
