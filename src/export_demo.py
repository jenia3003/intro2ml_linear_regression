"""Export the fixed Airbnb demo cohort and its predictions for GitHub Pages."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.random_split_protocol import BASELINE_NAMES, GROUP, PRIMARY, baseline_predictions, fit_predictors


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DISPLAY_FIELDS = (*GROUP, "room_type", "person_capacity", "bedrooms")


def export_demo():
    ids = pd.read_csv(DATA / "lab1_demo_ids.csv")["id"]
    if len(ids) != 490 or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected 490 unique demo IDs.")

    population_path = DATA / "airbnb_prices_european_cities_processed.csv"
    if not population_path.is_file():
        raise FileNotFoundError("Generate the processed population with notebooks/analysis.ipynb.")
    population = pd.read_csv(population_path, index_col="id")
    if not population.index.is_unique:
        raise ValueError("Processed population IDs must be unique.")
    demo = population.loc[ids]
    if demo.groupby(GROUP).ngroups != 20 or demo.city.nunique() != 10:
        raise ValueError("Expected 20 city/day groups across 10 cities.")
    if not (np.isfinite(demo.realSum) & demo.realSum.gt(0)).all():
        raise ValueError("Demo prices must be finite and positive.")

    train = pd.read_csv(DATA / "random_m7_train_90.csv", index_col="id")
    if not train.index.is_unique:
        raise ValueError("Training IDs must be unique.")
    for split in ("random_m7_test_10.csv", "random_m7_outliers.csv"):
        split_ids = pd.read_csv(DATA / split, usecols=["id"])["id"]
        if ids.isin(split_ids).any():
            raise ValueError(f"Demo IDs overlap {split}.")
    if ids.isin(train.index).any():
        raise ValueError("Demo IDs overlap the training split.")

    features = demo.drop(columns="realSum")
    with threadpool_limits(limits=1):
        predictors = fit_predictors(train, PRIMARY)
        predictions = {name: predict(features) for name, (predict, _) in predictors.items()}
        predictions.update(baseline_predictions(train, features))

    if any(values.shape != (len(demo),) or not np.isfinite(values).all()
           for values in predictions.values()):
        raise ValueError("Every model must produce one finite price per demo ID.")

    rows = demo.loc[:, [*DISPLAY_FIELDS, "realSum"]].rename(columns={"realSum": "actual"})
    records = rows.reset_index().to_dict(orient="records")
    for index, record in enumerate(records):
        record["predictions"] = {name: float(values[index]) for name, values in predictions.items()}
    payload = {"models": PRIMARY, "baselines": BASELINE_NAMES, "rows": records}
    output = ROOT / "docs" / "assets" / "demo_predictions.json"
    output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(records)} rows and {len(predictions)} predictions per row to {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    export_demo()
