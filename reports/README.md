# Report figures and tables

The submitted reports ([English](report_eng_lab1.pdf), [Vietnamese](report_vi_lab1.pdf)) select **M9** on the location-grouped 80/20 protocol. Their model figures (`m9_tolerance_80_20.png`, `m9_residual_diagnostics_80_20.png`, `m5_block_ablation_80_20.png`), `summary.json` and the demo predictions are regenerated in `reports/location_split/` by [`src/location_split_analysis.py`](../src/location_split_analysis.py) or the [evaluation notebook](../notebooks/evaluate.ipynb). The EDA figures below are shared by both versions.

## Earlier random-split assets

The assets below belong to the earlier version, which used the fixed M7 Huber configuration and the 90/10 random within-group split ([notebooks](../notebooks/random_split/)). The in-range test contains 4,846 observations. Macro metrics weight the ten cities equally. Amounts and errors are reported in EUR for two guests and two nights.

### Figures

| Figure | Source and scope |
|---|---|
| [City and day-type prices](figures/eda_city_day_prices.png) | EDA grouped medians and interquartile ranges on all 51,707 observations. |
| [Categorical associations](figures/eda_categorical_associations.png) | EDA §2.5.7 output showing eta squared and Cramér’s V on the full dataset. |
| [Feature-block correlations](figures/eda_feature_block_correlations.png) | EDA §2.5.8 output showing the largest canonical correlations between feature blocks. |
| [M5 block ablation](figures/m5_block_ablation_90_10.png) | Additive M5 log-price regressions on three shared validation rounds. Bars report the mean increase in macro MAE after omitting a block. Whiskers show the range across rounds. |
| [Official test macro MAE](figures/model_test_macro_mae_90_10.png) | Five candidate models, two regression baselines, and three simple baselines on the same 90/10 in-range test. |
| [M7 tolerance curve](figures/m7_tolerance_90_10.png) | Macro coverage at 14 absolute relative error thresholds on the official test. |
| [M7 residual diagnostics](figures/m7_residual_diagnostics_90_10.png) | Actual and predicted prices, plus mean and standard deviation of residuals by predicted-price quartile on the official test. |

### Tables

| Table | Source and scope |
|---|---|
| [Numerical EDA](tables/eda_numerical_summary.csv) | Descriptive statistics and IQR for the 13 quantitative fields. |
| [City/day EDA](tables/eda_city_day_prices.csv) | Counts and price quartiles underlying the city/day figure. |
| [Feature-block correlations](tables/eda_feature_block_correlations.csv) | Canonical correlation matrix from EDA §2.5.8. |
| [M5 block ablation](tables/m5_block_ablation_90_10.csv) | Mean change in log-price R² and mean/range of changes in EUR macro MAE. A positive change favors full M5. |
| [Official 90/10 test](tables/model_test_90_10.csv) | Five candidate models and five baselines. M7 has macro MAE EUR 56.23, pooled RMSE EUR 84.68, and pooled R² 0.669. |
| [M7 tolerance coverage](tables/m7_tolerance_90_10.csv) | All 14 thresholds. Both tolerance and coverage are percentage values. |
| [M7 error groups](tables/m7_error_groups_90_10.csv) | Separate breakdowns by city and room type on the main test. A positive residual means underprediction. |
| [M7 in-range and outlier cohorts](tables/m7_cohort_metrics_90_10.csv) | Separate scores for the 4,846 in-range observations and the 2,737 observations outside the price fences. |
| [Coordinate-group sensitivity](tables/m7_coordinate_sensitivity.csv) | Comparison of M2 and M7 on the same additional coordinate-grouped split, with 43,593 train and 4,887 test observations. |
| [Supplementary outlier audit](tables/m3_m7_outlier_audit_90_10.csv) | Post-selection comparison of M3–M7 on the separate 2,737-row cohort. All models use the official 43,634-row training set. |

The association outputs come from the [EDA](../notebooks/analysis.ipynb) notebook and the 90/10 ablation from the [random-split modeling](../notebooks/random_split/modeling.ipynb) notebook. Test tables were regenerated with the [shared protocol](../src/random_split_protocol.py) and checked against the [random-split evaluation](../notebooks/random_split/evaluate.ipynb). The coordinate sensitivity and outlier results are supplementary. Use the frozen [90/10 datasets](../data/README.md#reproducible-datasets) for comparisons with the main result.

The `lab1_models_80_20` figure and table retain the earlier coordinate-grouped experiment with a different M7 specification. The [archived notebook](https://github.com/jenia3003/intro2ml_linear_regression/blob/31f107f/notebooks/lab1_models_80_20.ipynb) documents that protocol.
