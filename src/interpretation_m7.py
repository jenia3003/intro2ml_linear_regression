"""Reproduce and interpret the fitted M7 regression equation."""
import numpy as np
import pandas as pd

from random_split_protocol import PriceModel, build_splits, describe_scores, load_population, threadpool_limits


RATIO = 90
LOG_INPUTS = {"dist", "metro_dist"}


def export_equation(model):
    """Undo both standardizations while retaining each fitted design term."""
    preprocessor, scaler, regressor = model.model.regressor_.steps[0][1], model.model.regressor_.steps[1][1], model.model.regressor_.steps[2][1]
    encoder = preprocessor.named_transformers_["category"]
    category_keys = next(cols for name, _, cols in preprocessor.transformers_ if name == "category")
    numeric_keys = next(cols for name, _, cols in preprocessor.transformers_ if name == "linear")
    numeric_scaler = preprocessor.named_transformers_["linear"]

    coef = regressor.coef_ / scaler.scale_
    intercept = float(regressor.intercept_ - coef @ scaler.mean_)
    terms = []
    idx = 0
    for field, levels, dropped in zip(category_keys, encoder.categories_, encoder.drop_idx_, strict=True):
        for i, level in enumerate(levels):
            if i != dropped:
                terms.append({"term": f"{field}={level}", "gates": {field: str(level)}, "weight": float(coef[idx])})
                idx += 1

    weights = coef[idx:] / numeric_scaler.scale_
    intercept -= float(weights @ numeric_scaler.mean_)
    for key, weight in zip(numeric_keys, weights, strict=True):
        feature = key
        gates = {}
        if " x " in key:
            level, feature = key.split(" x ", maxsplit=1)
            gate_field = "city" if level in model.cities else "room_type"
            gates[gate_field] = level
        if feature == "weekend":
            gates["day_type"] = "weekends"
            feature = None
        terms.append({"term": key, "gates": gates, "feature": feature, "weight": float(weight),
                      "log_input": feature in LOG_INPUTS})
    assert len(terms) == model.dimension
    return {"intercept": intercept, "terms": terms}


def forecast_equation(equation, rows):
    log_prediction = np.full(len(rows), equation["intercept"])
    for term in equation["terms"]:
        active = np.ones(len(rows), dtype=bool)
        for field, value in term["gates"].items():
            active &= rows[field].eq(value).to_numpy()
        feature = term.get("feature")
        values = rows[feature].to_numpy(dtype=float) if feature else 1.0
        if term.get("log_input"):
            values = np.log1p(values)
        log_prediction += term["weight"] * active * values
    return np.expm1(log_prediction)


def choose_profiles(train):
    profiles = {}
    for bedroom_style in ("Private room", "Entire home/apt"):
        pool = train.loc[train.city.eq("barcelona") & train.day_type.eq("weekdays")
                         & train.room_type.eq(bedroom_style) & train.person_capacity.le(5)]
        typical_id = (pool.realSum - pool.realSum.median()).abs().idxmin()
        profiles[bedroom_style] = train.loc[[typical_id]].copy()
    return profiles


def scenario_report(model, profiles):
    changes = [
        ("Capacity +1", "person_capacity", lambda v: v + 1),
        ("Bedrooms +1", "bedrooms", lambda v: v + 1),
        ("Distance to center +1 km", "dist", lambda v: v + 1),
        ("Weekday to weekend", "day_type", lambda _: "weekends"),
        ("Attraction accessibility +10", "attr_index_norm", lambda v: v + 10),
    ]
    records = []
    for room, original in profiles.items():
        before = model.predict(original)[0]
        for change, field, modify in changes:
            result = original.copy()
            initial = result[field].iloc[0]
            new_value = modify(initial)
            if field == "attr_index_norm" and new_value > 100:
                continue
            result[field] = new_value
            after = model.predict(result)[0]
            records.append({"Room type": room, "Change": change, "From": initial, "To": new_value,
                            "Reference EUR": before, "New EUR": after, "Difference EUR": after - before})
    return pd.DataFrame(records)


def reproduce_m7():
    data, _ = load_population()
    plans, _, _ = build_splits(data)
    train, test = plans[RATIO]
    with threadpool_limits(limits=1):
        model = PriceModel("M7").fit(train)
        prediction = model.predict(test)
    equation = export_equation(model)
    np.testing.assert_allclose(forecast_equation(equation, test), prediction, rtol=1e-10, atol=1e-8)
    return model, equation, train, test, describe_scores(test, prediction)
