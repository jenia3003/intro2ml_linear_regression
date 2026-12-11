"""Export the reserved demo offers and fitted location-split models for GitHub Pages."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PPoly
from sklearn.compose import TransformedTargetRegressor
from threadpoolctl import threadpool_limits

from src import location_split_protocol as location
from src.random_split_protocol import BASELINE_NAMES, VARIANTS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
PRIMARY = tuple(f"M{number}" for number in range(3, 10))
SELECTED = "M9"
BASELINE_EXPORT_NAMES = {
    "Training mean": "Global mean",
    "Training median": "Global median",
    "City/day median": "City–day median",
}
DISTANCES = ("dist", "metro_dist")
COUNTS = ("person_capacity", "bedrooms")
COORDINATES = ("lng", "lat")


def export_regression(preprocessor, regressor, *, scaler=None, log_target=False,
                      log_features=None, interactions=()):
    weights = regressor.coef_.copy()
    intercept = float(regressor.intercept_)
    if scaler is not None:
        weights /= scaler.scale_
        intercept -= float(weights @ scaler.mean_)

    categories, linear, splines = {}, {}, {}
    for name, transformer, fields in preprocessor.transformers_:
        if name == "remainder":
            continue
        selected = weights[preprocessor.output_indices_[name]]
        if name in {"cat", "category"}:
            category_weights = iter(selected)
            categories = {
                field: {str(value): 0.0 if index == drop else float(next(category_weights))
                        for index, value in enumerate(levels)}
                for field, levels, drop in zip(fields, transformer.categories_, transformer.drop_idx_, strict=True)
            }
            continue

        scaler = transformer[-1] if name == "spline" else transformer
        selected = selected / scaler.scale_
        intercept -= float(selected @ scaler.mean_)
        if name != "spline":
            linear.update(zip(fields, selected.tolist(), strict=True))
            continue

        spline_transformer = transformer[0]
        for field, basis, coefficients in zip(
            fields, spline_transformer.bsplines_, np.split(selected, len(fields)), strict=True
        ):
            # The fitted transformer drops the final basis function.
            combined = basis.c @ np.append(coefficients, 0.0)
            polynomial = PPoly.from_spline((basis.t, combined, basis.k))
            first, last = basis.k, len(basis.t) - basis.k - 1
            splines[field] = {
                "knots": polynomial.x[first:last + 1].tolist(),
                "coefficients": polynomial.c[:, first:last].T.tolist(),
            }

    return {
        "intercept": intercept,
        "log_target": log_target,
        "log_features": log_features or {},
        "interactions": list(interactions),
        "categories": categories,
        "linear": linear,
        "splines": splines,
    }


def export_pipeline(estimator, *, log_features=None, interactions=()):
    log_target = isinstance(estimator, TransformedTargetRegressor)
    pipeline = estimator.regressor_ if log_target else estimator
    steps = pipeline.named_steps
    # The M5 variants reuse the earlier pipeline with automatic step names.
    preprocessor = steps["pre"] if "pre" in steps else pipeline[0]
    scaler = steps["all"] if "all" in steps else steps.get("standardscaler")
    return export_regression(preprocessor, pipeline[-1], scaler=scaler, log_target=log_target,
                             log_features=log_features, interactions=interactions)


def export_models(fitted):
    models = {name: export_pipeline(fitted[name]) for name in ("M1", "M2", "M3", "M4", "M5", "M6")}
    m7 = fitted["M7"]
    models["M7"] = export_pipeline(
        m7, log_features={"log_dist": "dist", "log_metro_dist": "metro_dist"},
        interactions=m7.regressor_.named_steps["terms"].kw_args["interactions"],
    )
    for name in ("M5 expanded", "M5 Huber"):
        model = fitted[name].m_
        models[name] = export_pipeline(model.model, log_features={field: field for field in model.log_features},
                                       interactions=model.interactions())

    logs = {f"log_{field}": field for field in location.RAW}
    models["M8"] = export_pipeline(fitted["M8"].model_, log_features=logs,
                                   interactions=location.LOCAL_INTERACTIONS)

    m9 = fitted["M9"]
    cities = {}
    for city, regressor in m9.reg_.items():
        model = export_regression(m9.pre_[city], regressor, log_target=True,
                                  log_features=logs, interactions=location.LOCAL_INTERACTIONS)
        origin, scale, centers, widths = m9.geo_[city]
        model["gaussians"] = {
            "origin": origin.tolist(), "scale": scale.tolist(), "centers": centers.tolist(),
            "widths": widths.tolist(), "weights": regressor.coef_[-len(centers):].tolist(),
        }
        cities[city] = model

    previous = fitted["M5 previous calibration"].cal_
    mae = fitted["M5 MAE calibration"].cal_
    multipliers = {}
    for (city, day, room, band), value in mae.multipliers.items():
        multipliers.setdefault(city, {}).setdefault(day, {}).setdefault(room, {})[int(band)] = float(value)
    calibration = {
        "centers": previous.centers.tolist(),
        "shifts": previous.shifts.tolist(),
        "cutoffs": mae.cutoffs.tolist(),
        "multipliers": multipliers,
        "fallback": float(mae.global_multiplier),
    }
    return models, cities, calibration


def export_group_values(fitted, population):
    constants = {
        name: float(fitted[BASELINE_EXPORT_NAMES[name]].v_)
        for name in ("Training mean", "Training median")
    }
    medians = fitted[BASELINE_EXPORT_NAMES["City/day median"]].m_
    maxima = fitted["M8"].prep_.maxima_
    groups = {}
    for (city, day), segment in population.groupby(location.GROUP):
        scales = {}
        for field in location.RAW:
            ratios = segment[field] / segment[f"{field}_norm"]
            scale = float(ratios.median())
            if not np.isfinite(scale) or scale <= 0 or not np.allclose(ratios, scale, rtol=1e-12, atol=0):
                raise ValueError(f"Inconsistent accessibility scaling in {city}/{day}: {field}")
            scales[field] = scale
        groups.setdefault(city, {})[day] = {
            "median": float(medians.loc[city, day]),
            "scales": scales,
            "training_maxima": maxima.loc[(city, day)].to_dict(),
        }
    return constants, groups


def export_demo():
    ids = pd.read_csv(DATA / "lab1_demo_ids.csv")["id"]
    if len(ids) != 490 or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected 490 unique demo IDs.")

    population_path = DATA / "airbnb_prices_european_cities_processed.csv"
    if not population_path.is_file():
        raise FileNotFoundError("Generate the processed population with notebooks/analysis.ipynb.")
    population = location.load_population(population_path)
    if not population.index.is_unique:
        raise ValueError("Processed population IDs must be unique.")

    train, _, demo, _ = location.split_offers(population, ids)
    train = train.loc[location.within(train, location.price_fences(train))]
    if demo.groupby(location.GROUP).ngroups != 20 or demo.city.nunique() != 10:
        raise ValueError("Expected 20 city/day groups across 10 cities.")
    if not (np.isfinite(demo.realSum) & demo.realSum.gt(0)).all():
        raise ValueError("Demo prices must be finite and positive.")

    offered = (*PRIMARY, *VARIANTS, *BASELINE_NAMES)
    demo_features = demo.drop(columns="realSum")
    train_features = train[demo_features.columns]
    with threadpool_limits(limits=1):
        fitted = {
            name: estimator.fit(train_features, train.realSum)
            for name, (estimator, _) in location.make_models(sorted(population.city.unique())).items()
        }
        predictions = {
            name: fitted[BASELINE_EXPORT_NAMES.get(name, name)].predict(demo_features) for name in offered
        }
        models, cities, calibration = export_models(fitted)
        constants, groups = export_group_values(fitted, population)

    if any(values.shape != (len(demo),) or not np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("Every model must produce one finite price per demo ID.")

    rows = demo.rename(columns={"realSum": "actual"}).astype(dict.fromkeys(location.FLAGS, bool))
    records = rows.reset_index().to_dict(orient="records")
    for index, record in enumerate(records):
        record["predictions"] = {name: float(predictions[name][index]) for name in offered}
    demo_payload = {
        "models": PRIMARY, "variants": VARIANTS, "baselines": BASELINE_NAMES,
        "default_model": SELECTED, "rows": records,
    }
    limits = {
        field: [float(population[field].min()) if field in COUNTS else 0, float(population[field].max())]
        for field in (*COUNTS, *DISTANCES)
    }
    coordinates = {
        city: {
            field: [float(segment[field].min()), float(segment[field].max()), float(segment[field].median())]
            for field in COORDINATES
        }
        for city, segment in population.groupby("city")
    }
    model_payload = {
        "version": 2, "models": models, "m9_cities": cities, "m9_price_factor": fitted["M9"].price_factor,
        "calibration": calibration, "constants": constants, "groups": groups,
        "limits": limits, "coordinates": coordinates,
        "categories": {field: sorted(population[field].unique()) for field in location.CAT},
    }
    output = ROOT / "docs" / "assets"
    payloads = {"demo_predictions.json": demo_payload, "models.json": model_payload}
    serialized = {name: json.dumps(payload, allow_nan=False, separators=(",", ":")) for name, payload in payloads.items()}
    for filename, payload in serialized.items():
        (output / filename).write_text(payload + "\n", encoding="utf-8")
    print(f"Exported {len(records)} demo rows and {len(predictions)} browser predictors.")


if __name__ == "__main__":
    export_demo()
