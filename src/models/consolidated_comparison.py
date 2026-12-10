"""Build a consolidated validation + test comparison across baselines and ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
LABELS = {
    "sst": "SST (°C)",
    "salinity": "Salinity (1e-3)",
    "u_current": "U current (m/s)",
    "v_current": "V current (m/s)",
    "swh": "SWH (m)",
    "wind_speed": "Wind speed (m/s)",
    "wind_direction": "Wind dir (° circ.)",
    "pressure": "Pressure (hPa)",
}


def load_eval_metrics(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["per_target_metrics"]


def collect_models(extra_specs: list[str] | None = None) -> dict[str, dict[str, dict]]:
    val_comp = json.load(open(RESULTS / "diagnostics/validation/val_comparison.json", encoding="utf-8"))["targets"]
    test_comp = json.load(open(RESULTS / "diagnostics/test_comparison.json", encoding="utf-8"))["targets"]
    ridge = json.load(open(RESULTS / "diagnostics/ridge_metrics.json", encoding="utf-8"))

    models: dict[str, dict[str, dict]] = {
        "Persistence": {"val": val_comp["persistence"], "test": test_comp["persistence"]},
        "Ridge": {"val": ridge["validation"], "test": ridge["test"]},
        "Graph-only": {
            "val": load_eval_metrics(RESULTS / "evaluation/pigt_graph_only_best_val_metrics.json"),
            "test": load_eval_metrics(RESULTS / "evaluation/pigt_graph_only_best_test_metrics.json"),
        },
        "Temporal-only": {
            "val": load_eval_metrics(RESULTS / "evaluation/pigt_temporal_only_best_val_metrics.json"),
            "test": load_eval_metrics(RESULTS / "evaluation/pigt_temporal_only_best_test_metrics.json"),
        },
        "Full PIGT": {
            "val": load_eval_metrics(RESULTS / "evaluation/pigt_transformer_full_best_val_metrics.json"),
            "test": load_eval_metrics(RESULTS / "evaluation/pigt_transformer_full_best_test_metrics.json"),
        },
    }

    for spec in extra_specs or []:
        # Format: Label=val_json,test_json
        label, paths = spec.split("=", 1)
        val_p, test_p = paths.split(",", 1)
        models[label] = {
            "val": load_eval_metrics(Path(val_p)),
            "test": load_eval_metrics(Path(test_p)),
        }
    return models


def skill_summary(models: dict[str, dict[str, dict]], split: str) -> dict[str, dict]:
    pers = models["Persistence"][split]
    ridge = models["Ridge"][split]
    summary = {}
    for name, splits in models.items():
        m = splits[split]
        rel_mae_vs_pers = [1.0 - (m[t]["mae"] / pers[t]["mae"]) for t in NAMES]
        beats_pers = sum(1 for t in NAMES if m[t]["mae"] < pers[t]["mae"])
        beats_ridge = sum(1 for t in NAMES if m[t]["mae"] < ridge[t]["mae"])
        summary[name] = {
            "mean_mae_skill_vs_persistence_pct": round(100.0 * float(np.mean(rel_mae_vs_pers)), 3),
            "targets_beating_persistence": beats_pers,
            "targets_beating_ridge": beats_ridge,
        }
    return summary


def format_markdown_table(models: dict[str, dict[str, dict]], split: str, metric: str) -> str:
    model_names = list(models.keys())
    header = "| Target | " + " | ".join(model_names) + " |"
    sep = "|---|" + "|".join("---:" for _ in model_names) + "|"
    rows = [header, sep]
    for target in NAMES:
        vals = [models[m][split][target].get(metric) for m in model_names]
        finite_vals = [v for v in vals if v is not None]
        if not finite_vals:
            best_val = None
        elif metric in {"mae", "rmse"}:
            best_val = min(finite_vals)
        else:
            best_val = max(finite_vals)

        cells = []
        for v in vals:
            if v is None:
                cells.append("n/a")
            else:
                txt = f"{v:.3f}" if target == "wind_direction" and metric in {"mae", "rmse"} else f"{v:.4f}"
                if best_val is not None and abs(v - best_val) < 1e-12:
                    txt = f"**{txt}**"
                cells.append(txt)
        rows.append(f"| {LABELS[target]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def plot_comparison(models: dict[str, dict[str, dict]], out_path: Path) -> None:
    model_names = list(models.keys())
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    colors = ["#64748b", "#0f172a", "#f59e0b", "#06b6d4", "#6366f1", "#10b981", "#ec4899"]
    x = np.arange(len(model_names))
    for idx, target in enumerate(NAMES):
        ax = axes.flat[idx]
        maes = [models[m]["test"][target]["mae"] for m in model_names]
        bars = ax.bar(x, maes, color=colors[: len(model_names)], alpha=0.9)
        ax.set_title(LABELS[target], fontsize=10, fontweight="bold")
        ax.set_xticks(x, model_names, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        best_i = int(np.argmin(maes))
        bars[best_i].set_edgecolor("#ef4444")
        bars[best_i].set_linewidth(1.8)
    fig.suptitle("Bay of Bengal 8-Target Test MAE Comparison", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build consolidated model comparison report.")
    parser.add_argument("--extra", action="append", default=[], help="Extra model spec Label=val_json,test_json")
    parser.add_argument("--prefix", default="consolidated_ablation_comparison", help="Output filename stem in results/diagnostics/")
    args = parser.parse_args(argv)

    models = collect_models(args.extra)
    val_summary = skill_summary(models, "val")
    test_summary = skill_summary(models, "test")

    out_dir = RESULTS / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{args.prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": models,
                "summary": {"val": val_summary, "test": test_summary},
            },
            f,
            indent=2,
        )

    md_lines = [
        "# Consolidated Baseline & Ablation Comparison",
        "",
        "Bold values indicate the best score per target on each split.",
        "",
        "## Test Split — MAE (118 days, 2024-09-05 to 2024-12-31)",
        "",
        format_markdown_table(models, "test", "mae"),
        "",
        "## Test Split — RMSE",
        "",
        format_markdown_table(models, "test", "rmse"),
        "",
        "## Test Split — R²",
        "",
        format_markdown_table(models, "test", "r2"),
        "",
        "## Test Split — Correlation (circular for wind direction)",
        "",
        format_markdown_table(models, "test", "correlation"),
        "",
        "## Validation Split — MAE (118 days, 2024-05-10 to 2024-09-04)",
        "",
        format_markdown_table(models, "val", "mae"),
        "",
        "## Skill Summary vs Persistence & Ridge",
        "",
        "| Model | Val Mean MAE Skill vs Persistence | Val Wins vs Pers | Val Wins vs Ridge | Test Mean MAE Skill vs Persistence | Test Wins vs Pers | Test Wins vs Ridge |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        vs, ts = val_summary[m], test_summary[m]
        md_lines.append(
            f"| {m} | {vs['mean_mae_skill_vs_persistence_pct']:+.2f}% | {vs['targets_beating_persistence']}/8 | {vs['targets_beating_ridge']}/8 | "
            f"{ts['mean_mae_skill_vs_persistence_pct']:+.2f}% | {ts['targets_beating_persistence']}/8 | {ts['targets_beating_ridge']}/8 |"
        )

    md_path = out_dir / f"{args.prefix}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    plot_path = out_dir / f"{args.prefix}.png"
    plot_comparison(models, plot_path)

    print(f"Saved {json_path}")
    print(f"Saved {md_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
