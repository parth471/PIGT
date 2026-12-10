# PIGT Ablation & Model Improvement Report

Generated after syncing `parth_branch` (`5f70eed`) and completing the Graph-only ablation, consolidated multi-model comparison, regional error diagnostics, and `PIGTv2` investigation.

## 1. Training Setup Note (`X_train.npy` Reconstruction)

`data/final/X_train.npy` (~2.4 GB) is excluded by `.gitignore` and was not stored in Git LFS. Because `feature_scaler` and `target_scaler` parameters in `data/final/feature_scaler.pkl` are identical for all 8 dynamic targets and `Y_train` overlaps `X_val[0]` with `0.00e+00` maximum difference, [reconstructed_train.py](file:///Users/tiyasapaul/Desktop/projects/PIGT/src/models/reconstructed_train.py) reconstructs exact training windows on the fly:
- **Graph-only (`use_temporal=False`):** `548/549` exact latest-day inputs (`i = 1..548`).
- **7-day sequence models (`PIGTv2`):** `542/549` exact 7-day windows (`i = 7..548`), verified to `0.00e+00` float32 parity against `X_val` overlap.

## 2. Consolidated Test Split Comparison (118 Days, `2024-09-05` to `2024-12-31`)

| Target | Persistence | Ridge (`alpha=1`) | Graph-only | Temporal-only | Full PIGT | PIGTv2 |
|---|---:|---:|---:|---:|---:|---:|
| **SST (°C)** | 0.0979 | 0.0888 | 0.0993 | 0.0946 | 0.0947 | **0.0875** |
| **Salinity (1e-3)** | 0.2325 | 0.2114 | 0.2326 | 0.2307 | 0.2300 | **0.1553** |
| **U current (m/s)** | 0.0926 | 0.0825 | 0.0905 | **0.0804** | 0.0835 | 0.0816 |
| **V current (m/s)** | 0.0922 | 0.0842 | 0.0913 | 0.0830 | 0.0859 | **0.0826** |
| **SWH (m)** | 0.2030 | **0.1782** | 0.2083 | 0.1889 | 0.1960 | 0.1865 |
| **Wind speed (m/s)** | 1.1813 | **1.0929** | 1.1186 | 1.1092 | 1.1118 | 1.1463 |
| **Wind dir (° circ.)** | 20.489 | **19.666** | 21.352 | 20.360 | 21.283 | 21.037 |
| **Pressure (hPa)** | 0.7459 | **0.6593** | 0.7040 | 0.7043 | 0.7051 | 0.6854 |
| **Mean MAE skill vs. Pers.** | +0.00% | +9.16% | +0.74% | +5.82% | +3.99% | **+10.33%** |

Validation split (`118` days, `2024-05-10` to `2024-09-04`) mean MAE skill vs. Persistence:
- Persistence `+0.00%` | Graph-only `+1.58%` | Temporal-only `+5.67%` | Full PIGT `+5.89%` | Ridge `+7.95%` | **PIGTv2 `+11.02%`**.

Full tables (MAE, RMSE, R², Correlation across both splits) and plots are saved in:
- [consolidated_ablation_comparison.md](file:///Users/tiyasapaul/Desktop/projects/PIGT/results/diagnostics/consolidated_ablation_comparison.md)
- [consolidated_ablation_comparison.json](file:///Users/tiyasapaul/Desktop/projects/PIGT/results/diagnostics/consolidated_ablation_comparison.json)
- [consolidated_ablation_comparison.png](file:///Users/tiyasapaul/Desktop/projects/PIGT/results/diagnostics/consolidated_ablation_comparison.png)

## 3. Root-Cause Findings for Salinity, Wind Speed, and Pressure

1. **Spatial over-smoothing vs. gradient extraction:**
   - Regional test error breakdown showed that unweighted `GCNConv` in `ImprovedPIGT` hurt calm open-ocean salinity (`<14°N`: Full PIGT `0.1495` vs Persistence `0.1484`), while northern Bay spatial context (`>16°N`, strong coastal gradients) improved pressure (`0.7710` vs Temporal-only `0.7943`).
2. **Cross-target gradient imbalance in global-std MSE:**
   - Measuring 1-day persistence delta standard deviation relative to global channel standard deviation showed `sst` (`0.124`) and `salinity` (`0.141`) have **15–20× smaller 1-day residual variance** than `wind_speed` (`0.546`), starving slow ocean variables of gradient signal under unweighted standardized MSE.
3. **Lack of direct autoregressive linear skip:**
   - `Ridge(alpha=1)` accesses `7 × 14 = 98` node history features directly, whereas `ImprovedPIGT` compressed inputs through a 32-dim GCN+Transformer bottleneck.

## 4. `PIGTv2` Architecture & Results

[pigt_v2.py](file:///Users/tiyasapaul/Desktop/projects/PIGT/src/models/pigt_v2.py) addresses these issues with:
1. **Temporal-first Transformer** (`hidden=32`) so local 7-day history is encoded without spatial pre-blurring.
2. **Direct autoregressive linear skip** (zero-initialized residual from local 7-day history + spatial gradients).
3. **Explicit physical spatial gradients & advection terms** ($\nabla T, \nabla S, \nabla p, \mathbf{u}\cdot\nabla T, \mathbf{u}\cdot\nabla S, \nabla\cdot\mathbf{u}, |\nabla p|$) computed on the `k=8` graph stencil, plus **2 gated anisotropic edge message-passing blocks** (`AnisotropicEdgeBlock`) using 5 physical edge features (`ux, uy, d_norm, 1/d_norm, Δbathymetry`).
4. **1-day-delta balanced training loss** (`std / delta_std` per linear channel) + non-negativity physics penalty (`weight=0.05`).

**Key Gains:**
- **Salinity MAE dropped 32.5% vs Full PIGT and 26.5% vs Ridge:** `0.2300` (Full PIGT) / `0.2114` (Ridge) → **`0.1553`** (`R² = 0.9817`, `r = 0.9908`), improving both Northern plume (`0.3472 → 0.2345`) and Southern open-ocean (`0.1495 → 0.1039`) regions.
- **SST (`0.0875 °C`, `R² = 0.9801`)** and **V current (`0.0826 m/s`, `R² = 0.8803`)** achieved the best test scores across all models.
- **Pressure improved vs Full PIGT (`0.7051 → 0.6854 hPa`)**, though Ridge (`0.6593 hPa`) and Wind Speed (`1.0929 m/s` vs PIGTv2 `1.1463 m/s`) remain stronger on atmospheric variables—pointing to stronger L2 regularization on the linear skip and predicting vector wind `(u10, v10)` components as the next targeted improvement.
