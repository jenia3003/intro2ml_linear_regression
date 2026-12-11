# Airbnb Price Prediction

The project predicts `realSum`, the advertised total in EUR for two guests and two nights, for listings in ten European cities represented in training.

## Selected model

**M7 Huber with the 90/10 random within-group split** is the selected model. M7 has the lowest validation macro MAE on each of the three ratios studied (80/20, 85/15, and 90/10). The 90/10 configuration has the lowest validation result, and the three ratios have practically similar scores on the common test set.

On the 4,846-row in-range test set, M7 achieves **EUR 56.23 macro MAE**, **EUR 84.68 pooled RMSE**, and **0.669 pooled R²**. The macro proportions within ±10%, ±25%, ±30%, and ±50% are **29.03%**, **65.54%**, **74.11%**, and **92.94%**. The [evaluation notebook](notebooks/evaluate.ipynb) covers selection, test metrics, residuals, and the separate outlier diagnostic.

## Setup

Clone the submission repository and open it in a terminal.

```bash
git clone https://github.com/jenia3003/intro2ml_linear_regression.git
cd intro2ml_linear_regression
```

The notebooks use **Python 3.13**. [`pyproject.toml`](pyproject.toml) declares the dependencies and [`uv.lock`](uv.lock) pins the complete environment. [`requirements.txt`](requirements.txt) is exported from that lock for pip.

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run --locked jupyter lab
```

With pip on Windows PowerShell, use an installed Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

With pip on macOS or Linux, use `python3.13 -m venv .venv` and run the corresponding commands with `.venv/bin/python`. In VS Code, select the interpreter or notebook kernel from `.venv`.

## Reproduce the evaluation

Open the notebooks in the cloned repository and use its Python 3 kernel.

1. [Data preparation and EDA](notebooks/analysis.ipynb) explains the raw data, processed schema, and feature associations. Its output cells are included for inspection. Running it from top to bottom regenerates the processed CSV from the raw files.
2. [Baselines](notebooks/baselines.ipynb) compares the two regression baselines and three simple references.
3. [Modeling and interpretation](notebooks/modeling.ipynb) compares the five candidates and M5 variants and includes ablation by feature group.
4. [Test evaluation](notebooks/evaluate.ipynb) reproduces model selection and evaluates the selected configuration, including the separate outlier and coordinate-group diagnostics.

Run the last three notebooks against the [committed processed CSV](data/processed/airbnb_prices_european_cities_processed.csv) to reproduce the reported evaluation. Small numerical differences between BLAS backends can slightly change optimizer results and tolerance counts close to a cutoff. To rebuild data from the raw inputs, run the EDA notebook in a separate checkout so the published snapshot remains available. Shared modeling code lives in [`src/`](src/).

## Selected model datasets

Each of the 20 city/day-type groups has its own price IQR bounds. Apply those bounds before splitting, reserve 490 demo rows from the retained prices, and randomly split the remaining rows within each group. The [dataset notes](data/README.md#reproducible-datasets) document the exact saved data.

| File | Rows | Role |
|---|---:|---|
| [random_m7_train_90.csv](data/processed/random_m7_train_90.csv) | 43,634 | Final training data |
| [random_m7_test_10.csv](data/processed/random_m7_test_10.csv) | 4,846 | Main test set within the retained price ranges |
| [random_m7_outliers.csv](data/processed/random_m7_outliers.csv) | 2,737 | Separate diagnostic on prices outside the retained ranges |

## Report figures and tables

See the [report asset index](reports/README.md) for the exported figures and tables, including their source notebooks and evaluation cohorts.

## Application demo

The [Application branch](https://github.com/jenia3003/intro2ml_linear_regression/tree/Application) contains the browser demo in [`docs/`](https://github.com/jenia3003/intro2ml_linear_regression/tree/Application/docs). See the [local run instructions](https://github.com/jenia3003/intro2ml_linear_regression/blob/Application/application_plan.md#ch%E1%BA%A1y-demo-tr%C3%AAn-m%C3%A1y).

## Historical experiment

The [coordinate-grouped 80/20 notebook](https://github.com/jenia3003/intro2ml_linear_regression/blob/31f107ffb0cc051443fd5df3ae6796229099bc74/notebooks/lab1_models_80_20.ipynb), its [results table](reports/tables/lab1_models_80_20.csv), and its [archived datasets](https://github.com/jenia3003/intro2ml_linear_regression/tree/31f107ffb0cc051443fd5df3ae6796229099bc74/data/processed) document an earlier experiment. The model named M7 in that notebook uses a different specification and split protocol from the selected Huber M7.
