"""Reproducible within-city random splits, fitting and evaluation for Airbnb prices."""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits


GROUP = ["city", "day_type"]
CATEGORICAL = ["room_type", "city", "day_type"]
BASIC = ["person_capacity", "bedrooms", "host_is_superhost", "multi", "biz", "dist", "metro_dist"]
NORMAL = ["attr_index_norm", "rest_index_norm"]
RAW = ["attr_index", "rest_index"]
RATINGS = ["cleanliness_rating", "guest_satisfaction_overall"]
ALL = BASIC + NORMAL + RATINGS
RATIOS = (80, 85, 90)
TOLERANCES = (1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
PRIMARY = ("M3", "M4", "M5", "M6", "M7")
BASELINE_NAMES = ("Training mean", "Training median", "City/day median", "M1", "M2")
VARIANTS = ("M5 expanded", "M5 previous calibration", "M5 MAE calibration", "M5 Huber")
CANDIDATES = PRIMARY + VARIANTS
MEAN_GAP_LIMIT = 0.10
FOLD_GAP_LIMIT = 0.15


def load_population(source=None):
    filename = Path("data/processed/airbnb_prices_european_cities_processed.csv")
    if source is None:
        source = next((p / filename for p in (Path.cwd(), *Path.cwd().parents) if (p / filename).is_file()), None)
    if source is None:
        raise FileNotFoundError(f"Run from a checkout containing {filename}.")
    rows = pd.read_csv(source).sort_values("id", ignore_index=True)
    assert rows["id"].is_unique and rows["realSum"].gt(0).all()
    quartiles = rows.groupby(GROUP, sort=True)["realSum"].quantile([.25, .75]).unstack()
    iqr = quartiles[.75] - quartiles[.25]
    fences = pd.DataFrame({"q1": quartiles[.25], "q3": quartiles[.75]})
    fences["lower"] = (fences.q1 - 1.5 * iqr).clip(lower=0)
    fences["upper"] = fences.q3 + 1.5 * iqr
    marked = rows.join(fences[["lower", "upper"]], on=GROUP, validate="many_to_one")
    eligible = marked.loc[marked.realSum.between(marked.lower, marked.upper), rows.columns]
    demo = eligible.groupby(GROUP, sort=True).sample(frac=.01, random_state=42)
    development = eligible.loc[~eligible.id.isin(demo.id)].set_index("id", verify_integrity=True)
    counts = pd.concat({
        "Original": rows.groupby(GROUP).size(), "Retained by IQR": eligible.groupby(GROUP).size(),
        "Demo": demo.groupby(GROUP).size(), "Development": development.groupby(GROUP).size(),
    }, axis=1).join(fences)
    assert (len(rows), len(eligible), len(demo), len(development)) == (51707, 48970, 490, 48480)
    assert len(counts) == 20 and len(set(development.index) & set(demo.id)) == 0
    return development, counts


def build_splits(rows, seed=42):
    rng = np.random.default_rng(seed)
    train = {r: [] for r in RATIOS}
    test = {r: [] for r in RATIOS}
    validation = [[] for _ in range(3)]
    for _, group in rows.groupby(GROUP, sort=True):
        ids = rng.permutation(group.index.to_numpy())
        start = 0
        for i, end in enumerate(round(len(ids) * p) for p in (.08, .16, .24)):
            validation[i].extend(ids[start:end])
            start = end
        for r in RATIOS:
            stop = round(len(ids) * r / 100)
            train[r].extend(ids[:stop])
            test[r].extend(ids[stop:])
    plans = {r: (rows.loc[sorted(train[r])], rows.loc[sorted(test[r])]) for r in RATIOS}
    validation = [pd.Index(sorted(ids)) for ids in validation]
    common_test = plans[90][1]
    for r, (a, b) in plans.items():
        assert a.index.intersection(b.index).empty and len(a) + len(b) == len(rows)
        assert all(v.isin(a.index).all() for v in validation)
        assert not a.index.isin(common_test.index).any()
        assert a.groupby(GROUP).ngroups == b.groupby(GROUP).ngroups == 20
    assert sum(map(len, validation)) == len(set().union(*map(set, validation)))
    return plans, validation, common_test


def macro_by_city(rows, values):
    return pd.Series(values, index=rows.index).groupby(rows.city).mean().mean()


def describe_scores(rows, pred):
    actual = rows.realSum.to_numpy()
    error = pred - actual
    absolute = np.abs(error)
    assert len(pred) == len(rows) and np.isfinite(pred).all()
    return {
        "Macro MAE": macro_by_city(rows, absolute), "Pooled MAE": absolute.mean(),
        "Pooled RMSE": np.sqrt(np.mean(error**2)), "Pooled R2": r2_score(actual, pred),
        "Negative prices": int((pred < 0).sum()),
        **{f"hit{p}": 100 * macro_by_city(rows, absolute / actual <= p/100) for p in TOLERANCES},
    }


class PriceModel:
    def __init__(self, name):
        self.name = name
        self.numeric = {
            "M1": BASIC, "M2": BASIC + NORMAL, "M4": BASIC + RAW + RATINGS,
        }.get(name, ALL)
        self.log_scale = name not in {"M1", "M2", "M3", "M4"}
        self.expanded = name in {"M7", "M5 expanded", "M5 Huber"}
        self.city_slopes = name == "M7"

    @property
    def log_features(self):
        return ("dist", "metro_dist") if self.expanded else ()

    def interactions(self):
        if not self.expanded:
            return
        for room in ("Entire home/apt", "Shared room"):
            for field in ("person_capacity", "bedrooms"):
                yield f"{room} x {field}", {"room_type": room}, field
        for city in self.cities[1:]:
            yield f"{city} x weekend", {"city": city, "day_type": "weekends"}, None
            if self.city_slopes:
                for field in ("dist", "attr_index_norm", "person_capacity"):
                    yield f"{city} x {field}", {"city": city}, field

    def design(self, rows):
        design = rows[self.numeric + CATEGORICAL].copy()
        for field in self.log_features:
            design[field] = np.log1p(design[field])
        for name, conditions, field in self.interactions():
            match = np.logical_and.reduce([design[key].eq(value) for key, value in conditions.items()])
            design[name] = match if field is None else match * design[field]
        return design

    def fit(self, rows):
        self.cities = sorted(rows.city.unique())
        design = self.design(rows)
        numeric = [c for c in design if c not in CATEGORICAL]
        spline = ["dist", "metro_dist", *NORMAL] if self.name == "M6" else []
        transforms = [
            ("category", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False), CATEGORICAL),
            ("linear", StandardScaler(), [c for c in numeric if c not in spline]),
        ]
        if spline:
            transforms.append(("spline", make_pipeline(
                SplineTransformer(n_knots=5, degree=2, knots="quantile", include_bias=False,
                                  extrapolation="constant"),
                StandardScaler(),
            ), spline))
        if self.name == "M6":
            regressor = Ridge(alpha=12)
        elif self.name in {"M7", "M5 Huber"}:
            regressor = HuberRegressor(epsilon=1.35, alpha=8, max_iter=1200, tol=1e-4)
        else:
            regressor = LinearRegression()
        preprocessor = ColumnTransformer(transforms)
        if self.name in {"M7", "M5 Huber"}:
            pipeline = make_pipeline(preprocessor, StandardScaler(), regressor)
        else:
            pipeline = make_pipeline(preprocessor, regressor)
        self.model = (TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
                      if self.log_scale else pipeline)
        self.model.fit(design, rows.realSum)
        fitted = self.model.regressor_ if self.log_scale else self.model
        self.dimension = len(fitted[0].get_feature_names_out())
        return self

    def predict(self, rows):
        return self.model.predict(self.design(rows))


class Calibration:
    """Fit two postprocessing rules from five stratified OOF training folds only."""
    def fit(self, rows):
        oof = pd.Series(index=rows.index, dtype=float)
        strata = rows.city + "/" + rows.day_type
        folds = StratifiedKFold(5, shuffle=True, random_state=2042)
        for train, validation in folds.split(rows, strata):
            model = PriceModel("M5 expanded").fit(rows.iloc[train])
            oof.iloc[validation] = model.predict(rows.iloc[validation])
        assert oof.notna().all() and oof.gt(0).all()
        self.anchor = PriceModel("M5 expanded").fit(rows)
        raw = np.log1p(oof.to_numpy())
        shifts = np.linspace(-.12, .12, 17)
        self.centers = np.quantile(raw, np.linspace(.12, .88, 3))
        proximity = np.exp(-.5 * ((raw[None, :] - self.centers[:, None]) / .14)**2)
        relative = np.abs(np.expm1(raw[:, None] + shifts) / rows.realSum.to_numpy()[:, None] - 1)
        reward = sum(
            (w / target) * expit((band - relative) / width)
            for w, target, band, width in zip((.32, .31, .19, .18), (.038, .18, .48, .65),
                                               (.02, .1, .3, .45), (.005, .012, .024, .03))
        )
        strata_city = rows.city.to_numpy()
        portions = [np.flatnonzero(strata_city == city) for city in np.unique(strata_city)]
        local = np.stack([proximity[:, p] @ reward[p] / len(p) for p in portions])
        mass = np.stack([proximity[:, p].mean(axis=1) for p in portions])
        weights = mass / mass.sum(axis=0)
        gains = (local - local[:, :, [8]]) / np.maximum(mass[:, :, None], 1e-12)
        centered = gains - (weights[:, :, None] * gains).sum(axis=0)
        objective = local.sum(axis=0) / mass.sum(axis=0)[:, None] - .45 * abs(shifts)
        objective -= .20 * np.sqrt((weights[:, :, None] * centered**2).sum(axis=0))
        self.shifts = shifts[objective.argmax(axis=1)]

        # Minimize EUR absolute error for multiplicative shifts using weighted medians.
        ratios = rows.realSum / oof
        def best_multiplier(pred, ratio):
            index = np.argsort(ratio)
            weights = pred[index]
            position = np.searchsorted(weights.cumsum(), .5 * weights.sum())
            return np.clip(ratio[index[position]], .85, 1.15)

        self.global_multiplier = best_multiplier(oof.to_numpy(), ratios.to_numpy())
        self.multipliers = {}
        self.cutoffs = np.quantile(oof, [.25, .5, .75])
        bands = pd.Series(np.searchsorted(self.cutoffs, oof, side="right"), index=rows.index)
        for group, segment in rows.groupby([rows.city, rows.day_type, rows.room_type, bands], sort=True):
            ids = segment.index
            local = best_multiplier(oof.loc[ids].to_numpy(), ratios.loc[ids].to_numpy())
            weight = len(ids) / (len(ids) + 80)
            self.multipliers[group] = weight * local + (1 - weight) * self.global_multiplier
        return self

    def predict(self, rows, name):
        base = self.anchor.predict(rows)
        if name == "M5 previous calibration":
            log = np.log1p(base)
            return np.expm1(log + np.interp(log, self.centers, self.shifts))
        bands = np.searchsorted(self.cutoffs, base, side="right")
        groups = zip(rows.city, rows.day_type, rows.room_type, bands)
        multiplier = np.fromiter((self.multipliers.get(key, self.global_multiplier) for key in groups), dtype=float)
        return base * multiplier


def fit_predictors(rows, names):
    fitted = {}
    calibration = None
    for name in names:
        if name in {"M5 previous calibration", "M5 MAE calibration"}:
            if calibration is None:
                calibration = Calibration().fit(rows)
            fitted[name] = (partial(calibration.predict, name=name), calibration.anchor.dimension)
        else:
            model = PriceModel(name).fit(rows)
            fitted[name] = (model.predict, model.dimension)
    return fitted


def baseline_predictions(train, test):
    median = train.groupby(GROUP).realSum.median()
    return {
        "Training mean": np.full(len(test), train.realSum.mean()),
        "Training median": np.full(len(test), train.realSum.median()),
        "City/day median": median.reindex(pd.MultiIndex.from_frame(test[GROUP])).to_numpy(),
        **{name: PriceModel(name).fit(train).predict(test) for name in ("M1", "M2")},
    }


def baseline_report(plans):
    with threadpool_limits(limits=1):
        return pd.DataFrame([
            {"Ratio": ratio, "Baseline": name, **describe_scores(test, pred)}
            for ratio, (train, test) in plans.items()
            for name, pred in baseline_predictions(train, test).items()
        ]).set_index(["Ratio", "Baseline"])


def validate_models(plans, validation_ids):
    results = []
    with threadpool_limits(limits=1):
        for ratio, (pool, _) in plans.items():
            for fold, held_ids in enumerate(validation_ids, start=1):
                train = pool.loc[~pool.index.isin(held_ids)]
                validation = pool.loc[held_ids]
                assert train.index.intersection(validation.index).empty
                for name, (predict, dimension) in fit_predictors(train, CANDIDATES).items():
                    val = describe_scores(validation, predict(validation))
                    fit_mae = macro_by_city(train, np.abs(train.realSum.to_numpy() - predict(train)))
                    results.append({"Ratio": ratio, "Model": name, "Fold": fold, "Columns": dimension,
                                    "Fit MAE": fit_mae, **val, "Relative gap": val["Macro MAE"] / fit_mae - 1})
    return pd.DataFrame(results)


def rank_models(folds):
    summary = folds.groupby(["Ratio", "Model"]).agg(
        validation_mae=("Macro MAE", "mean"), fit_mae=("Fit MAE", "mean"),
        mean_gap=("Relative gap", "mean"), max_gap=("Relative gap", "max"),
        min_val=("Macro MAE", "min"), max_val=("Macro MAE", "max"),
        hit10=("hit10", "mean"), columns=("Columns", "max"),
    ).reset_index()
    summary["pass"] = (summary.mean_gap <= MEAN_GAP_LIMIT) & (summary.max_gap <= FOLD_GAP_LIMIT)
    return summary.sort_values(["validation_mae", "columns", "Ratio", "Model"], ignore_index=True)


def choose_models(ranking):
    passed = ranking.loc[ranking["pass"]]
    if passed.empty:
        raise RuntimeError("No candidate passed the validation overfit screen.")
    overall = passed.iloc[0]
    by_ratio = {int(r): block.iloc[0].Model for r, block in passed.groupby("Ratio", sort=True)}
    return (int(overall.Ratio), overall.Model), by_ratio


def evaluate_locked(plans, common_test, chosen, by_ratio):
    results, commons, final = [], [], {}
    with threadpool_limits(limits=1):
        for ratio, (train, test) in plans.items():
            names = tuple(dict.fromkeys(PRIMARY + ("M5 previous calibration", by_ratio[ratio])))
            predictors = fit_predictors(train, names)
            predictions = {name: predict(test) for name, (predict, _) in predictors.items()}
            predictions.update(baseline_predictions(train, test))
            results.extend({"Ratio": ratio, "Model": name, **describe_scores(test, pred)}
                           for name, pred in predictions.items())
            name = by_ratio[ratio]
            commons.append({"Ratio": ratio, "Model": name,
                            **describe_scores(common_test, predictors[name][0](common_test))})
            if (ratio, name) == chosen:
                predict, dimension = predictors[name]
                final = {"ratio": ratio, "name": name, "predict": predict, "dimensions": dimension,
                         "train": train, "test": test, "test_pred": predictions[name],
                         "train_mae": describe_scores(train, predict(train))["Macro MAE"]}
    return pd.DataFrame(results).set_index(["Ratio", "Model"]), pd.DataFrame(commons), final


def coordinate_and_residual_report(final):
    train, test, pred = final["train"], final["test"], final["test_pred"]
    keys = ["city", "lng", "lat"]
    known = pd.MultiIndex.from_frame(test[keys]).isin(pd.MultiIndex.from_frame(train[keys]))
    details = pd.DataFrame({
        "city": test.city, "day_type": test.day_type, "realSum": test.realSum,
        "prediction": pred, "residual": test.realSum.to_numpy() - pred, "seen_coordinate": known,
    })
    details["absolute_error"] = details.residual.abs()
    details["prediction_quartile"] = pd.qcut(details.prediction, 4, duplicates="drop")
    cohort = details.groupby("seen_coordinate").agg(n=("residual", "size"), pooled_mae=("absolute_error", "mean"))
    spread = details.groupby("prediction_quartile", observed=True).agg(
        n=("residual", "size"), mean_residual=("residual", "mean"),
        residual_std=("residual", "std"), pooled_mae=("absolute_error", "mean"),
    )
    return details, cohort, spread
