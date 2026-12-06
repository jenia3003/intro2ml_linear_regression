# Airbnb Price Prediction

A Linear Regression project using the Airbnb Prices in European Cities dataset. The objective is to predict `realSum`, the advertised total for two people and two nights, for listings in the ten European cities represented in the dataset.

## Project contents

- `notebooks/analysis.ipynb` collects and combines the source files, validates and processes the dataset, and documents the exploratory data analysis and modeling decisions.
- `data/raw/` contains the 20 original city and day-type CSV files used by the notebook.
- `data/processed/airbnb_prices_european_cities_processed.csv` is the exported working dataset after the documented EDA preprocessing decisions.
- The final 80/20 evaluation is available as a [results table](reports/tables/lab1_models_80_20.csv) and a [figure](reports/figures/lab1_models_80_20.png).
- `task_assignment.md` records the team's task plan.

## Environment setup

Install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync
uv run python -m ipykernel install --sys-prefix --name intro2ml-linear-regression --display-name "Python (Intro2ML Lab 1)"
uv run jupyter lab
```

Open [the 80/20 modeling notebook](notebooks/lab1_models_80_20.ipynb) and select **Run All**. In VS Code, click the current kernel name, choose **Select Another Kernel → Python Environments**, and select the project's `.venv/bin/python`. The first cell displays the Python path. In JupyterLab, select **Python (Intro2ML Lab 1)**.

## Dataset

The source data comprises 20 CSV files covering 10 European cities and weekday/weekend observations. See [`data/README.md`](data/README.md) for source details and processing notes. Dataset terms are separate from the repository's software license.

## Analysis and modeling

[The EDA notebook](notebooks/analysis.ipynb) documents data collection and preprocessing. The full processed dataset contains 51,707 rows. The grouped associations in sections 2.5.5 and 2.5.6 use the 39,177 rows in the fixed `processed80.csv` EDA snapshot.

[The Lab 1 modeling notebook](notebooks/lab1_models_80_20.ipynb) uses the final 80/20 split. Within each city, rows with the same coordinates stay together, and the split targets 20% test rows for both weekdays and weekends. The 490 demo rows and other observations at their coordinates are reserved separately. The split assigns 40,432 rows to train and 10,112 rows to test.

The notebook runs M1 and M2 as baselines and evaluates M3 through M7. It fits price bounds separately for each city and day type using the 1.5 × IQR rule on the relevant training partition. After validation, the final models learn from 38,228 training rows within those bounds. The test tables report results for all 10,112 test rows and separately for the 9,585 rows within the training IQR bounds. Both tables include counts and macro and pooled percentages for the ±25% and ±30% error thresholds.

### Saved datasets and supplementary experiments

The [dataset notes](data/README.md#reproducible-datasets) list the exact train, test, in-range test, and flagged-price files for the grouped 80/20 evaluation. That is the protocol described above.

The separately checked random-row experiment is documented in [Baselines](notebooks/baselines_random_split.ipynb), [Modeling](notebooks/modeling_random_split.ipynb), [Evaluation](notebooks/evaluate_random_split.ipynb), and [M7 interpretation](notebooks/interpret_m7.ipynb). It includes its own 90/10 data files, a separately scored outlier cohort, and a tested [dependency list](requirements-random-split.txt). The two protocols have different split rules and M7 specifications.

## Branch workflow

- `main` is the reviewed project baseline. Feature work is developed on separate branches and is not added to `main` until reviewed.
- `feat/airbnb-model-evaluation` is the consolidated modeling and evaluation branch. It includes the 80/20 modeling notebook and recorded results.
- Create a feature branch for a distinct active task. Once its work is integrated into the consolidated branch, remove the superseded remote branch so the branch list reflects active work.
