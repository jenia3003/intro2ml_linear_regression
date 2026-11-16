# Airbnb Price Prediction

A Linear Regression project using the Airbnb Prices in European Cities dataset. The objective is to predict `realSum`, the advertised total for two people and two nights, for a city that was not represented during model training.

## Project contents

- `notebooks/analysis.ipynb` collects and combines the source files, validates and processes the dataset, and documents the exploratory data analysis and modeling decisions.
- `data/raw/` contains the 20 original city and day-type CSV files used by the notebook.
- `data/processed/airbnb_prices_european_cities_processed.csv` is the exported working dataset after the documented EDA preprocessing decisions.
- `reports/` holds figures, tables, and the final report as they are produced.
- `task_assignment.md` records the team's task plan.

## Environment setup

Install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync
uv run jupyter lab
```

Open `notebooks/analysis.ipynb` and run its cells from top to bottom. The notebook locates the repository root when launched from either the root directory or `notebooks/`.

## Dataset

The source data comprises 20 CSV files covering 10 European cities and weekday/weekend observations. See [`data/README.md`](data/README.md) for source details and processing notes. Dataset terms are separate from the repository's software license.

## Current analysis decisions

The notebook retains all observations, drops the two redundant room flags, converts validated capacity and host-offer fields, and rescales cleanliness ratings from 0-10 to 0-100. It exports the resulting 51,707-row, 20-column dataset to `data/processed/`. It also documents five planned Linear Regression configurations, two constant baselines, and Leave-One-City-Out evaluation. Model fitting and performance results are not included yet.

## Repository branches

- `main`: reviewed project state.
- `feat/airbnb-eda-notebook`: data collection, processing, and EDA notebook work.
- Additional modeling, evaluation, app, error-analysis, and report work is developed in separate branches; see the current remote branch list.
