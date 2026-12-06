# Airbnb Price Prediction

The project predicts `realSum`, the advertised total in EUR for two guests and two nights, for listings in ten European cities represented in training.

## Selected model

**M7 Huber with the 90/10 random within-group split** is the selected model. M7 has the lowest validation macro MAE on each of the three ratios studied (80/20, 85/15, and 90/10). The 90/10 configuration has the lowest validation result, and the three ratios have practically similar scores on the common test set.

On the 4,846-row in-range test set, M7 achieves **EUR 56.23 macro MAE**, **EUR 84.68 pooled RMSE**, and **0.669 pooled R²**. The macro proportions within ±10%, ±25%, ±30%, and ±50% are **29.03%**, **65.54%**, **74.11%**, and **92.94%**. The [evaluation notebook](notebooks/evaluate.ipynb) covers selection, test metrics, residuals, and the separate outlier diagnostic.

## Reproduce the evaluation

1. [Data preparation and EDA](notebooks/analysis.ipynb) documents the 51,707-row processed dataset.
2. [Baselines](notebooks/baselines.ipynb) compares M1, M2, and the constant predictors.
3. [Modeling and interpretation](notebooks/modeling.ipynb) compares M3 through M7 and M5 variants, then explains the selected M7 and its coefficients.
4. [Test evaluation](notebooks/evaluate.ipynb) scores the locked choices, including the selected M7.

Use Python 3.13 and the [tested dependency list](requirements-random-split.txt):

```bash
uv venv --python 3.13
uv pip install -r requirements-random-split.txt
uv run --no-sync jupyter lab
```

Run notebooks from the repository or its `notebooks/` directory. The shared splitting, fitting, and interpretation code is in [`src/`](src/).

## Selected model datasets

Each of the 20 city/day-type groups has its own price IQR bounds. Apply those bounds before splitting, reserve 490 demo rows from the retained prices, and randomly split the remaining rows within each group. The [dataset notes](data/README.md#reproducible-datasets) document the exact saved data.

| File | Rows | Role |
|---|---:|---|
| [random_m7_train_90.csv](data/processed/random_m7_train_90.csv) | 43,634 | Final training data |
| [random_m7_test_10.csv](data/processed/random_m7_test_10.csv) | 4,846 | Main test set within the retained price ranges |
| [random_m7_outliers.csv](data/processed/random_m7_outliers.csv) | 2,737 | Separate diagnostic on prices outside the retained ranges |

## Historical experiment

The [coordinate-grouped 80/20 notebook](https://github.com/jenia3003/intro2ml_linear_regression/blob/31f107ffb0cc051443fd5df3ae6796229099bc74/notebooks/lab1_models_80_20.ipynb), its [results table](reports/tables/lab1_models_80_20.csv), and its [archived datasets](https://github.com/jenia3003/intro2ml_linear_regression/tree/31f107ffb0cc051443fd5df3ae6796229099bc74/data/processed) document an earlier experiment. The model named M7 in that notebook uses a different specification and split protocol from the selected Huber M7.
