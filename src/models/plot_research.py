"""Plot relative skill and paired mean error differences from research_audit.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results/research"
labels = ["SST", "Salinity", "U current", "V current", "Waves", "Wind speed", "Wind direction", "Pressure"]
scores = pd.read_csv(OUT / "scores.csv")
scores = scores[(scores.split == "test") & (scores.group == "all")]
targets = scores.target.unique()
mae = scores.pivot(index="target", columns="model", values="mae").loc[targets]
ci = pd.read_csv(OUT / "intervals.csv")
ci = ci[(ci.split == "test") & (ci.model == "Blend") & (ci.baseline == "Ridge")
        & (ci.block_days == 7)].set_index("target").loc[targets]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
y = np.arange(8)
for i, (model, color) in enumerate([("Ridge", "#a35e15"), ("v2-42", "#355685"), ("Blend", "#007a70")]):
    axes[0].scatter(100 * (1 - mae[model] / mae.Persistence), y + .18*(i-1),
                    label=model, color=color, s=36)
axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.10), ncol=3, frameon=False)
axes[0].set_title("MAE reduction vs persistence (%)", loc="left")
axes[1].set_title("MAE reduction vs refitted Ridge (%)", loc="left")
for i, row in enumerate(ci.itertuples()):
    scale = -100 / mae.Ridge.iloc[i]
    axes[1].plot([scale * row.low, scale * row.high], [i, i], color="#648092", lw=2)
    axes[1].scatter(scale * row.delta_mae, i, color="#007a70", zorder=3)
axes[0].set_yticks(y, labels)
axes[0].invert_yaxis()
for ax in axes:
    ax.axvline(0, color="#253949", ls="--", lw=1)
    ax.grid(axis="y", color="#e6ecef")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
fig.subplots_adjust(left=.14, right=.97, bottom=.20, top=.79, wspace=.12)
fig.text(.135,.93,"Bay of Bengal   /   One-day forecast skill", fontsize=18, weight="bold")
fig.text(.135,.87,"5 Sep to 31 Dec 2024   |   118 days   |   Positive values indicate smaller errors.")
fig.text(.58,.067,"Blend with 95% paired intervals, 7-day blocks.\nScaled by the observed Ridge MAE.", fontsize=9)
fig.savefig(OUT / "skill.png", dpi=180)
