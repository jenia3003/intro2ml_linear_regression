"""M1–M9 + baselines on the location-grouped 80/20 protocol with shared IQR fences.

Usage: python src/location_split_analysis.py DATA_CSV DEMO_IDS_CSV OUT_DIR
(location_split_protocol.py is executed by the analysis script)
"""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge, HuberRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer, FunctionTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

GROUP = ["city", "day_type"]; COORD = ["city", "lng", "lat"]

# ---------------------------------------------------------------- split
def load_population(path):
    data = pd.read_csv(path).sort_values("id", ignore_index=True)
    for field in FLAGS:
        data[field] = data[field].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).astype(int)
    return data.set_index("id")

def locations(f): return pd.MultiIndex.from_frame(f[COORD])

def split_by_source(keys, seed, size=.2):
    held = []
    for _, cr in keys.groupby("city", sort=True):
        g = locations(cr).factorize()[0]; tot = cr["day_type"].value_counts()
        best_e = float("inf")
        for _, pos in GroupShuffleSplit(n_splits=64, test_size=size, random_state=seed).split(cr, groups=g):
            cnt = cr["day_type"].iloc[pos].value_counts().reindex(tot.index, fill_value=0)
            e = (cnt / tot - size).abs().max()
            if e < best_e: best_e, best = e, cr.index[pos]
        held.extend(best)
    m = keys.index.isin(held); return keys.index[~m], keys.index[m]

def split_offers(data, demo_ids):
    demo = data.loc[demo_ids]
    keys = data[[*COORD, "day_type"]]
    is_demo_loc = locations(keys).isin(locations(demo))
    reserved = keys.loc[is_demo_loc & ~keys.index.isin(demo_ids)].index
    dev = keys.loc[~is_demo_loc]
    train_ids, test_ids = split_by_source(dev, 42)
    train, test = data.loc[train_ids], data.loc[test_ids]
    for left, right in [(train, test), (train, demo), (test, demo)]:
        assert locations(left).intersection(locations(right)).empty
    return train, test, demo, reserved

def price_fences(r):
    q = r.groupby(GROUP)["realSum"].quantile([.25, .75]).unstack(); s = q[.75] - q[.25]
    return pd.DataFrame({"lower": (q[.25] - 1.5 * s).clip(lower=0), "upper": q[.75] + 1.5 * s})

def within(r, f):
    b = f.reindex(pd.MultiIndex.from_frame(r[GROUP])); assert b.notna().all().all()
    return r["realSum"].between(b["lower"].to_numpy(), b["upper"].to_numpy())

# ---------------------------------------------------------------- features
CAT = ["room_type", "city", "day_type"]; FLAGS = ["host_is_superhost", "multi", "biz"]
BASE_NUM = ["person_capacity", "bedrooms", "dist", "metro_dist"]
NORM = ["attr_index_norm", "rest_index_norm"]; RAW = ["attr_index", "rest_index"]
RATE = ["cleanliness_rating", "guest_satisfaction_overall"]
ROOMS = ["Entire home/apt", "Shared room"]      # as in src/random_split_protocol.py (main)

def ohe(): return OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False)

def additive(num, log):
    pre = ColumnTransformer([("cat", ohe(), CAT), ("num", StandardScaler(), num + FLAGS)])
    pipe = Pipeline([("pre", pre), ("reg", LinearRegression())])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1) if log else pipe

M1_NUM = BASE_NUM; M2_NUM = BASE_NUM + NORM; M3_NUM = M2_NUM + RATE; M4_NUM = BASE_NUM + RAW + RATE

def m6():
    spl = ["dist", "metro_dist", *NORM]
    pre = ColumnTransformer([
        ("cat", ohe(), CAT),
        ("spline", Pipeline([("s", SplineTransformer(n_knots=5, degree=2, knots="quantile", extrapolation="constant", include_bias=False)), ("z", StandardScaler())]), spl),
        ("num", StandardScaler(), ["person_capacity", "bedrooms", *FLAGS, *RATE])])
    return TransformedTargetRegressor(regressor=Pipeline([("pre", pre), ("reg", Ridge(alpha=12))]), func=np.log1p, inverse_func=np.expm1)

def m7_interactions(cities):
    for room in ROOMS:
        for label, field in [("cap", "person_capacity"), ("bed", "bedrooms")]:
            yield f"{room}×{label}", {"room_type": room}, field
    for city in cities[1:]:
        yield f"{city}×weekend", {"city": city, "day_type": "weekends"}, None
        for label, field in [("logdist", "log_dist"), ("attr", "attr_index_norm"), ("cap", "person_capacity")]:
            yield f"{city}×{label}", {"city": city}, field


def m7_terms(X, interactions):
    X = X.copy()
    X["log_dist"] = np.log1p(X["dist"]); X["log_metro_dist"] = np.log1p(X["metro_dist"])
    for name, conditions, field in interactions:
        match = np.logical_and.reduce([X[key].eq(value) for key, value in conditions.items()]).astype(float)
        X[name] = match if field is None else match * X[field]
    return X

def m7(cities):
    interactions = list(m7_interactions(cities))
    num = ["person_capacity", "bedrooms", "log_dist", "log_metro_dist", *NORM, *RATE]
    pre = ColumnTransformer([("cat", ohe(), CAT), ("num", StandardScaler(), num + FLAGS + [term[0] for term in interactions])])
    pipe = Pipeline([("terms", FunctionTransformer(m7_terms, kw_args={"interactions": interactions})), ("pre", pre), ("all", StandardScaler()),
                     ("reg", HuberRegressor(epsilon=1.35, alpha=8, max_iter=1200, tol=1e-4))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)

# ---- M8 / M9 (local M5 / M7): normalized indices recomputed from fitting maxima
HOST_T = ["person_capacity", "host_is_superhost", "biz"]; LOC_ROOMS = ["Entire home/apt", "Shared room"]
LOCAL_INTERACTIONS = [(f"{room} × {field}", {"room_type": room}, field) for room in LOC_ROOMS for field in HOST_T]
M8_NUM = ["person_capacity", "bedrooms", *FLAGS, "dist", "metro_dist", *NORM, *RATE] + \
         [term[0] for term in LOCAL_INTERACTIONS] + ["lat", "lng", "log_attr_index", "log_rest_index"]

class LocalPrep(BaseEstimator):
    def fit(self, X, y=None):
        self.maxima_ = X.groupby(GROUP)[RAW].max(); return self
    def transform(self, X):
        X = X.copy(); d = self.maxima_.reindex(pd.MultiIndex.from_frame(X[GROUP]))
        assert d.notna().all().all()
        for c in RAW:
            X[f"{c}_norm"] = 100 * X[c] / d[c].to_numpy(); X[f"log_{c}"] = np.log1p(X[c])
        for name, conditions, field in LOCAL_INTERACTIONS:
            X[name] = X.room_type.eq(conditions["room_type"]) * X[field]
        return X

class M8(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.prep_ = LocalPrep().fit(X)
        pre = ColumnTransformer([("cat", ohe(), CAT), ("num", StandardScaler(), M8_NUM)])
        self.model_ = TransformedTargetRegressor(regressor=Pipeline([("pre", pre), ("reg", LinearRegression())]), func=np.log1p, inverse_func=np.expm1)
        self.model_.fit(self.prep_.transform(X), y); return self
    def predict(self, X): return self.model_.predict(self.prep_.transform(X))

class M9(BaseEstimator, RegressorMixin):
    def __init__(self, n_centers=16, price_factor=1.0): self.n_centers, self.price_factor = n_centers, price_factor
    def _rbf(self, rows, c):
        o, sc, ce, w = self.geo_[c]; xy = (rows[["lng", "lat"]].to_numpy() - o) * sc
        return np.exp(-.5 * (cdist(xy, ce) / w) ** 2)
    def _design(self, rows, c):
        F = self.pre_[c].transform(rows)
        return np.column_stack([F, self._rbf(rows, c)]) if self.n_centers else F
    def fit(self, X, y):
        self.prep_ = LocalPrep().fit(X); X = self.prep_.transform(X)
        self.pre_, self.geo_, self.reg_ = {}, {}, {}
        for c in sorted(X.city.unique()):
            rows = X[X.city == c]
            self.pre_[c] = ColumnTransformer([("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ["room_type", "day_type"]),
                                              ("num", StandardScaler(), M8_NUM)]).fit(rows)
            if self.n_centers:
                ll = rows[["lng", "lat"]].to_numpy(); o = ll.mean(0); sc = 111.2 * np.array([np.cos(np.deg2rad(o[1])), 1.])
                ce = KMeans(n_clusters=self.n_centers, n_init=3, random_state=42).fit((ll - o) * sc).cluster_centers_
                sep = cdist(ce, ce); np.fill_diagonal(sep, np.inf); nn = sep.min(1)
                self.geo_[c] = (o, sc, ce, np.maximum(nn, np.median(nn)))
            self.reg_[c] = LinearRegression().fit(self._design(rows, c), np.log1p(y.loc[rows.index]))
        return self
    def predict(self, X):
        X = self.prep_.transform(X); p = np.full(len(X), np.nan)
        for c in self.reg_:
            m = (X.city == c).to_numpy()
            if m.any(): p[m] = np.expm1(self.reg_[c].predict(self._design(X[m], c)))
        return self.price_factor * p

# ---------------------------------------------------------------- baselines
class ConstMean(BaseEstimator, RegressorMixin):
    def fit(self, X, y): self.v_ = y.mean(); return self
    def predict(self, X): return np.full(len(X), self.v_)
class ConstMedian(BaseEstimator, RegressorMixin):
    def fit(self, X, y): self.v_ = y.median(); return self
    def predict(self, X): return np.full(len(X), self.v_)
class GroupMedian(BaseEstimator, RegressorMixin):
    def fit(self, X, y): self.m_ = y.groupby([X.city, X.day_type]).median(); return self
    def predict(self, X): return self.m_.reindex(pd.MultiIndex.from_frame(X[GROUP])).to_numpy()

# ---- four M5 variants: original code from src/random_split_protocol.py (main, 5115311)
if __package__:
    from . import random_split_protocol as rsp
else:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("rsp", Path(__file__).with_name("random_split_protocol.py"))
    rsp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rsp)


class Variant(BaseEstimator, RegressorMixin):
    def __init__(self, name="M5 expanded"): self.name = name
    def fit(self, X, y):
        rows = X.assign(realSum=y)
        if "calibration" in self.name.lower():
            self.cal_ = rsp.Calibration().fit(rows)
        else:
            self.m_ = rsp.PriceModel(self.name).fit(rows)
        return self
    def predict(self, X):
        if hasattr(self, "cal_"): return np.asarray(self.cal_.predict(X, self.name), dtype=float)
        return np.asarray(self.m_.predict(X), dtype=float)


def make_models(cities):
    return {
        "Global mean": (ConstMean(), "baseline"), "Global median": (ConstMedian(), "baseline"),
        "City–day median": (GroupMedian(), "baseline"),
        "M1": (additive(M1_NUM, False), "baseline"), "M2": (additive(M2_NUM, False), "baseline"),
        "M3": (additive(M3_NUM, False), "candidate"), "M4": (additive(M4_NUM, False), "candidate"),
        "M5": (additive(M3_NUM, True), "candidate"), "M6": (m6(), "candidate"), "M7": (m7(cities), "candidate"),
        "M8": (M8(), "candidate"), "M9": (M9(), "candidate"),
        **{name: (Variant(name), "candidate") for name in rsp.VARIANTS},
    }

def score(rows, pred):
    a = rows.realSum.to_numpy(); r = a - pred; ab = np.abs(r)
    d = pd.DataFrame({"city": rows.city.to_numpy(), "ab": ab, "rel": ab / a})
    g = d.groupby("city")
    out = {"N": len(rows), "MacroMAE": g.ab.mean().mean(), "PooledMAE": ab.mean(),
           "RMSE": float(np.sqrt(mean_squared_error(a, pred))), "R2": r2_score(a, pred),
           "MeanResid": r.mean(), "Neg": int((pred < 0).sum())}
    for t in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50):
        out[f"Macro{t}"] = 100 * g.rel.apply(lambda s: (s <= t / 100).mean()).mean()
    out["Pooled25"] = 100 * (d.rel <= .25).mean()
    return out

if __name__ in {"__main__", "location_split"}:
    DATA, DEMO, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_population(DATA)
    demo_ids = pd.read_csv(DEMO)["id"]
    train, test, demo, reserved = split_offers(data, demo_ids)
    fit_ids, val_ids = split_by_source(train, 2026)
    fit, val = train.loc[fit_ids], train.loc[val_ids]
    assert locations(fit).intersection(locations(val)).empty

    fit_f = price_fences(fit); fit_in = fit.loc[within(fit, fit_f)]; val_in = val.loc[within(val, fit_f)]
    train_f = price_fences(train); train_in = train.loc[within(train, train_f)]
    test_mask = within(test, train_f); test_in, test_out = test.loc[test_mask], test.loc[~test_mask]

    FEATS = [c for c in data.columns if c != "realSum"]
    MODELS = make_models(sorted(data.city.unique()))
    results = {}
    with threadpool_limits(1):
        # M9: choose number of centres by validation Macro MAE (kappa fixed at 1)
        k_rows = []
        for k in (0, 16, 48, 96, 192):
            mdl = M9(k, 1.0).fit(fit_in[FEATS], fit_in.realSum)
            k_rows.append({"K": k, "val_MacroMAE": score(val_in, mdl.predict(val_in[FEATS]))["MacroMAE"],
                           "fit_MacroMAE": score(fit_in, mdl.predict(fit_in[FEATS]))["MacroMAE"]})
        k_table = pd.DataFrame(k_rows); k_sel = int(k_table.sort_values(["val_MacroMAE", "K"]).iloc[0].K)
        MODELS["M9"] = (M9(k_sel, 1.0), "candidate")
        sel_rows = []
        for name, (est, role) in MODELS.items():
            m = clone(est).fit(fit_in[FEATS], fit_in.realSum)
            v = score(val_in, m.predict(val_in[FEATS])); f = score(fit_in, m.predict(fit_in[FEATS]))
            sel_rows.append({"model": name, "role": role, "val_MacroMAE": v["MacroMAE"], "fit_MacroMAE": f["MacroMAE"],
                             "gap": v["MacroMAE"] / f["MacroMAE"] - 1, "val_Macro25": v["Macro25"]})
        sel = pd.DataFrame(sel_rows)
        elig = sel[(sel.role == "candidate") & (sel.gap <= .10)]
        chosen = elig.sort_values("val_MacroMAE").iloc[0].model
        final, preds = {}, {}
        for name, (est, role) in MODELS.items():
            m = clone(est).fit(train_in[FEATS], train_in.realSum); final[name] = m
            p = m.predict(test[FEATS]); preds[name] = p
            results[name] = {"train": score(train_in, m.predict(train_in[FEATS])),
                             "test_in": score(test_in, p[test_mask.to_numpy()]),
                             "test_out": score(test_out, p[~test_mask.to_numpy()]) if len(test_out) else None,
                             "test_all": score(test, p),
                             "demo": score(demo, m.predict(demo[FEATS]))}
        demo_pred = pd.DataFrame({n: final[n].predict(demo[FEATS]) for n in MODELS}, index=demo.index)
        # M5 block ablation on validation (log R2 + Macro MAE)
        blocks = {"Market": ["city", "day_type"], "Accommodation": ["room_type", "person_capacity", "bedrooms"],
                  "Normalized accessibility": NORM, "Host": FLAGS, "Guest ratings": RATE, "Distance": ["dist", "metro_dist"]}
        def m5_without(drop):
            cat = [c for c in CAT if c not in drop]; num = [c for c in M3_NUM if c not in drop]; fl = [c for c in FLAGS if c not in drop]
            tr = [("num", StandardScaler(), num)] + ([("cat", ohe(), cat)] if cat else []) + ([("flag", "passthrough", fl)] if fl else [])
            return TransformedTargetRegressor(regressor=Pipeline([("pre", ColumnTransformer(tr)), ("reg", LinearRegression())]), func=np.log1p, inverse_func=np.expm1)
        def log_r2(rows, p): return r2_score(np.log1p(rows.realSum), np.log1p(np.clip(p, 0, None)))
        full = m5_without([]).fit(fit_in[FEATS], fit_in.realSum); pf = full.predict(val_in[FEATS])
        abl = []
        for b, cols in blocks.items():
            m = m5_without(cols).fit(fit_in[FEATS], fit_in.realSum); p = m.predict(val_in[FEATS])
            abl.append({"block": b, "dR2log": log_r2(val_in, pf) - log_r2(val_in, p),
                        "dMacroMAE": score(val_in, p)["MacroMAE"] - score(val_in, pf)["MacroMAE"]})

    counts = {"total": len(data), "demo": len(demo), "reserved_same_location": len(reserved), "train": len(train), "test": len(test),
              "fit": len(fit), "validation": len(val), "fit_in": len(fit_in), "val_in": len(val_in), "train_in": len(train_in),
              "test_in": len(test_in), "test_out": len(test_out), "chosen": chosen, "K_selected": k_sel}
    audit = pd.DataFrame({n: f.groupby(GROUP).size() for n, f in [("demo", demo), ("reserved", data.loc[reserved]), ("train", train), ("test", test),
                          ("train_in", train_in), ("test_in", test_in), ("test_out", test_out)]}).fillna(0).astype(int)
    audit["upper_fence"] = train_f["upper"]
    pickle.dump({"counts": counts, "sel": sel, "k_table": k_table, "results": results, "ablation": pd.DataFrame(abl), "audit": audit,
                 "test_ids": test.index.to_numpy(), "test_mask": test_mask.to_numpy(), "preds": preds, "demo_pred": demo_pred,
                 "final_chosen": final[chosen]}, open(OUT / "results.pkl", "wb"))
    print(json.dumps(counts, indent=1)); print(k_table.round(3)); print(sel.round(4))
    print(pd.DataFrame({n: r["test_in"] for n, r in results.items()}).T.round(3).to_string())
    print(pd.DataFrame(abl).round(4))
