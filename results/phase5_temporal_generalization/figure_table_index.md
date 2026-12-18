# Temporal figures and tables

Figure 5 shows raw days in pale lines and trailing averages in solid lines. Dashes in Figure 8 denote unavailable or inapplicable measures.

1. Eight-target skill across 2024 — [png](figures/figure_01.png) · [pdf](figures/figure_01.pdf) · [svg](figures/figure_01.svg) · [aggregate_skill](tables/aggregate_skill.csv)
2. Physical errors by target  •  pooled 2024 — [png](figures/figure_02.png) · [pdf](figures/figure_02.pdf) · [svg](figures/figure_02.svg) · [model_metrics](tables/model_metrics.csv)
3. Equal-fold and pooled skill — [png](figures/figure_03.png) · [pdf](figures/figure_03.pdf) · [svg](figures/figure_03.svg) · [aggregate_skill](tables/aggregate_skill.csv)
4. PIGT v3 advantage  •  paired 95% intervals — [png](figures/figure_04.png) · [pdf](figures/figure_04.pdf) · [svg](figures/figure_04.svg) · [bootstrap_intervals](tables/bootstrap_intervals.csv)
5. Daily normalized MAE  •  trailing seven days within fold — [png](figures/figure_05.png) · [pdf](figures/figure_05.pdf) · [svg](figures/figure_05.svg) · [daily_errors](tables/daily_errors.csv)
6. How salinity changes pooled skill — [png](figures/figure_06.png) · [pdf](figures/figure_06.pdf) · [svg](figures/figure_06.svg) · [salinity_sensitivity](tables/salinity_sensitivity.csv)
7. Fold ranges and equal-fold means — [png](figures/figure_07.png) · [pdf](figures/figure_07.pdf) · [svg](figures/figure_07.svg) · [fold_stability](tables/fold_stability.csv)
8. Measured computation across three folds — [png](figures/figure_08.png) · [pdf](figures/figure_08.pdf) · [svg](figures/figure_08.svg) · [computational_efficiency](tables/computational_efficiency.csv)
9. Block sensitivity  •  pooled interval widths — [png](figures/figure_09.png) · [pdf](figures/figure_09.pdf) · [svg](figures/figure_09.svg) · [bootstrap_intervals](tables/bootstrap_intervals.csv)

## Tables

LaTeX fragments use longtable and booktabs. Use landscape for wide tables. CSV retains full precision. Typeset values use five significant digits.

- model_metrics — [csv](tables/model_metrics.csv) · [md](tables/model_metrics.md) · [tex](tables/model_metrics.tex)
- aggregate_skill — [csv](tables/aggregate_skill.csv) · [md](tables/aggregate_skill.md) · [tex](tables/aggregate_skill.tex)
- daily_win_rates — [csv](tables/daily_win_rates.csv) · [md](tables/daily_win_rates.md) · [tex](tables/daily_win_rates.tex)
- daily_errors — [csv](tables/daily_errors.csv) · [md](tables/daily_errors.md) · [tex](tables/daily_errors.tex)
- bootstrap_intervals — [csv](tables/bootstrap_intervals.csv) · [md](tables/bootstrap_intervals.md) · [tex](tables/bootstrap_intervals.tex)
- significance — [csv](tables/significance.csv) · [md](tables/significance.md) · [tex](tables/significance.tex)
- salinity_sensitivity — [csv](tables/salinity_sensitivity.csv) · [md](tables/salinity_sensitivity.md) · [tex](tables/salinity_sensitivity.tex)
- fold_stability — [csv](tables/fold_stability.csv) · [md](tables/fold_stability.md) · [tex](tables/fold_stability.tex)
- computational_efficiency — [csv](tables/computational_efficiency.csv) · [md](tables/computational_efficiency.md) · [tex](tables/computational_efficiency.tex)
