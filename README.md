# Airbnb Price Prediction

A Linear Regression project using the Airbnb Prices in European Cities dataset. The objective is to predict `realSum`, the advertised total for two people and two nights, for a city that was not represented during model training.

## Project contents

- `notebooks/analysis.ipynb` collects and combines the source files, validates and processes the dataset, and documents the exploratory data analysis and modeling decisions.
- `prepare_model_data.py` samples the raw files, matches those rows to `airbnb_prices_european_cities_processed.csv`, and exports the modeling and demo datasets.
- `notebooks/unified_modeling.ipynb` trains and compares M1–M5 and visualizes their predictions on the demo dataset.
- `data/raw/` contains the 20 original city and day-type CSV files used by the notebook.
- `data/processed/` contains the historical EDA exports, the generated `train.csv`, and the sampled `demo_test.csv`.
- `reports/` holds figures, tables, and the final report as they are produced.
- `task_assignment.md` records the team's task plan.

## Environment setup

Install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync
uv run python prepare_model_data.py
uv run jupyter lab
```

Open [the modeling notebook](notebooks/unified_modeling.ipynb) and run it from top to bottom. The data preparation command regenerates both split files, including the local `train.csv`. The notebook can run from the repository root or from `notebooks/`.

## Dataset

The source data comprises 20 CSV files covering 10 European cities and weekday/weekend observations. See [`data/README.md`](data/README.md) for source details and processing notes. Dataset terms are separate from the repository's software license.

## Training and demo

The script randomly samples about 1% from each of the 20 raw files using seed 42. It matches each sampled row by ID to `airbnb_prices_european_cities_processed.csv` and checks that the values agree after the EDA conversions. This produces 518 demo rows and 51,189 training rows with the original processed values and IDs. Each Leave-One-City-Out fold uses the rows of nine cities in `train.csv` for fitting and the rows of the tenth for evaluation. The demo runs after cross-validation and model selection. Each demo row is scored by the five pipelines from the fold that held out its city. The notebook saves [the demo comparison plot](reports/figures/demo_model_predictions.png).

The original [EDA notebook](notebooks/analysis.ipynb) documents the decisions made on the full source dataset. Its processed export is the reference for that analysis.

## Repository branches

- `main`: reviewed project state.
- `feat/airbnb-eda-notebook`: data collection, processing, and EDA notebook work.
- Additional modeling, evaluation, app, error-analysis, and report work is developed in separate branches; see the current remote branch list.
