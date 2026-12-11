# Airbnb Price Prediction

The project predicts `realSum`, the advertised total in EUR for two guests and two nights, for listings in ten European cities represented in training. The submitted reports are [report_eng_lab1.pdf](reports/report_eng_lab1.pdf) and [report_vi_lab1.pdf](reports/report_vi_lab1.pdf).

## Selected model

**M9** is the selected model: one ordinary least squares regression on log(1 + price) per city, using the M8 inputs plus 16 Gaussian location bases placed by K-means within each city. It has the lowest validation macro MAE among the candidates M3–M9 and the four M5 variants under the location-grouped 80/20 protocol.

On the 9,585 in-range test offers, whose locations never appear in training, M9 achieves **EUR 51.43 macro MAE**, **EUR 76.21 pooled RMSE**, and **0.733 pooled R²**. The macro proportions within ±10%, ±25%, and ±50% are **30.94%**, **67.25%**, and **93.83%**. M7 reaches EUR 54.32 and the M2 baseline EUR 65.95 on the same offers. The [evaluation notebook](notebooks/evaluate.ipynb) covers test metrics, the gain from city-specific equations, residuals, the M5 ablation, and the separate outlier diagnostic.

## Evaluation protocol

Offers are grouped by `city`, `lng`, and `lat`, so weekday and weekend offers at the same location stay together. After removing the 490 reserved demo offers and 673 offers sharing their coordinates, each city is split 80/20 by location group (40,432 training, 10,112 test offers), and the training part is split again into fitting and validation offers. Price fences (1.5 × IQR per city/day group) are computed from the fitting offers during selection and from the training offers for the final fit; test offers above the fences (527) are scored separately.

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

The reported M1–M9 numbers were produced with the library versions in [`requirements-location-split.txt`](requirements-location-split.txt) and are reproduced identically with the locked environment above. Small numerical differences between library or BLAS versions can slightly change optimizer results and tolerance counts close to a cutoff.

## Reproduce the evaluation

Open the notebooks in the cloned repository and use its Python 3 kernel.

1. [Data preparation and EDA](notebooks/analysis.ipynb) explains the raw data, processed schema, and feature associations. Its output cells are included for inspection. Running it from top to bottom regenerates the processed CSV from the raw files.
2. [Baselines](notebooks/baselines.ipynb) builds the location-grouped split and price fences and compares M1, M2, and the constant predictors.
3. [Modeling and interpretation](notebooks/modeling.ipynb) chooses the number of M9 location centres, selects among M3–M9 and the M5 variants, shows the per-city slopes, and interprets M9.
4. [Test evaluation](notebooks/evaluate.ipynb) scores every configuration once on the test offers.

Run the last three notebooks against the [committed processed CSV](data/processed/airbnb_prices_european_cities_processed.csv). To rebuild data from the raw inputs, run the EDA notebook in a separate checkout so the published snapshot remains available. The same results can be produced from the command line:

```bash
python src/location_split_analysis.py data/processed/airbnb_prices_european_cities_processed.csv data/processed/lab1_demo_ids.csv reports/location_split
python src/location_split_city_evidence.py data/processed/airbnb_prices_european_cities_processed.csv data/processed/lab1_demo_ids.csv reports/location_split
```

The first command writes the report figures, `summary.json`, and the demo predictions to `reports/location_split/`; the second writes the two city tables to `city_evidence.json`.

## Code

| File | Content |
|---|---|
| [`src/location_split_protocol.py`](src/location_split_protocol.py) | Split, price fences, baselines, M1–M9, M5 variants, selection, test scoring, M5 ablation |
| [`src/location_split_analysis.py`](src/location_split_analysis.py) | Report figures, subgroup and outlier diagnostics, rank checks, M9 conditional examples, demo predictions |
| [`src/location_split_city_evidence.py`](src/location_split_city_evidence.py) | Per-city slopes and city MAE of common versus city-specific equations |
| [`src/random_split_protocol.py`](src/random_split_protocol.py) | Earlier random within-group protocol; source of M1–M7 definitions and the four M5 variants |

## Report figures and tables

See the [report asset index](reports/README.md) for the exported figures and tables, including their source notebooks and evaluation cohorts.

## Application demo

From the repository root, start the static server:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Choose a listing by ID or filter by city and day type. The chart and table show the actual price and 16 predictions from seven primary models (M3–M9), four M5 variants, and five baselines. **Demo dataset results** defaults to M9 and measures MAE across the selected demo listings.

Use **What-if prediction** to edit a listing and compare revised predictions with the original ones. The browser calculates all 16 predictions locally. Longitude and latitude are inputs to M8 and M9. Changing the city sets the coordinates to that city's median location.

The demo uses the [490 reserved listing IDs](data/processed/lab1_demo_ids.csv). Its models are fitted on the in-range training offers from the location-grouped 80/20 split. To regenerate the two JSON assets, set up the Python environment described above and run:

```powershell
python -m src.export_demo
```

See the [demo plan](application_plan.md) for the dataset checks and walkthrough.

## Earlier experiments

Before the location-grouped protocol, the project selected **M7 Huber with the 90/10 random within-group split** (EUR 56.23 macro MAE on a 4,846-row in-range test). Its notebooks are kept in [`notebooks/random_split/`](notebooks/random_split/), its frozen datasets in [`data/processed/`](data/processed/) (`random_m7_*.csv`, see the [dataset notes](data/README.md#reproducible-datasets)), and its exported figures and tables in [`reports/`](reports/README.md).

The [coordinate-grouped 80/20 notebook](https://github.com/jenia3003/intro2ml_linear_regression/blob/31f107ffb0cc051443fd5df3ae6796229099bc74/notebooks/lab1_models_80_20.ipynb), its [results table](reports/tables/lab1_models_80_20.csv), and its [archived datasets](https://github.com/jenia3003/intro2ml_linear_regression/tree/31f107ffb0cc051443fd5df3ae6796229099bc74/data/processed) document an earlier experiment whose M5 and M7 correspond to the current M8 and M9.
