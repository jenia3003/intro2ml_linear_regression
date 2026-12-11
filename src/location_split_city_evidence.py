"""City-specific evidence for M9 on the location-grouped 80/20 protocol.

The functions take the namespace returned by running ``location_split_protocol.py``
(for example ``runpy.run_path(...)``) and reproduce the two city tables of the report:
per-city slopes of the M8 inputs (``city_slopes``) and city MAE of the common
versus city-specific equations (``city_separation``).

Command line:
    python src/location_split_city_evidence.py DATA_CSV DEMO_IDS_CSV OUT_DIR
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SLOPE_INPUTS = ["person_capacity", "bedrooms", "host_is_superhost"]
SLOPE_LABELS = {"person_capacity": "Capacity", "bedrooms": "Bedrooms", "host_is_superhost": "Superhost"}


def run_protocol(data_csv, demo_ids_csv, out_dir):
    """Run the location-grouped protocol and return its namespace."""
    src = Path(__file__).with_name("location_split_protocol.py")
    old = sys.argv
    sys.argv = [str(src), str(data_csv), str(demo_ids_csv), str(out_dir)]
    try:
        return runpy.run_path(str(src), run_name="location_split_protocol")
    finally:
        sys.argv = old


def fit_m9_without_bases(ns):
    """Refit M9 with K=0 (no location bases) on the in-range training offers."""
    with threadpool_limits(1):
        return ns["M9"](0, 1.0).fit(ns["train_in"][ns["FEATS"]], ns["train_in"].realSum)


def _original_scale_slopes(ct, reg, num_cols):
    """Log-scale slopes per original unit for the selected numeric inputs."""
    scaler = ct.named_transformers_["num"]
    names = list(ct.get_feature_names_out())
    return {n: reg.coef_[names.index("num__" + n)] / scaler.scale_[num_cols.index(n)] for n in SLOPE_INPUTS}


def city_slopes(ns, m9_k0=None):
    """Percentage price change per unit: one row per city plus the pooled M8 row."""
    m9_k0 = m9_k0 if m9_k0 is not None else fit_m9_without_bases(ns)
    num_cols = ns["M8_NUM"]
    rows = {city: _original_scale_slopes(m9_k0.pre_[city], m9_k0.reg_[city], num_cols) for city in m9_k0.reg_}
    m8 = ns["final"]["M8"].model_.regressor_
    rows["Pooled M8"] = _original_scale_slopes(m8.named_steps["pre"], m8.named_steps["reg"], num_cols)
    table = 100 * (np.exp(pd.DataFrame(rows).T) - 1)
    return table.rename(columns=SLOPE_LABELS)


def city_separation(ns, m9_k0=None):
    """City MAE (EUR) on the in-range test offers for M7, M8, M9 with K=0 and M9."""
    m9_k0 = m9_k0 if m9_k0 is not None else fit_m9_without_bases(ns)
    test_in, mask = ns["test_in"], ns["test_mask"].to_numpy()
    preds = {"M7": ns["preds"]["M7"][mask], "M8": ns["preds"]["M8"][mask],
             "M9, K=0": m9_k0.predict(test_in[ns["FEATS"]]), "M9": ns["preds"]["M9"][mask]}
    y, city = test_in.realSum.to_numpy(), test_in.city.to_numpy()
    table = pd.DataFrame({n: pd.Series(np.abs(y - p)).groupby(city).mean() for n, p in preds.items()})
    table.loc["Macro MAE"] = table.mean()
    mean_resid = {n: float((y - p).mean()) for n, p in preds.items()}
    return table, mean_resid


if __name__ == "__main__":
    ns = run_protocol(*sys.argv[1:4])
    k0 = fit_m9_without_bases(ns)
    slopes = city_slopes(ns, k0)
    separation, resid = city_separation(ns, k0)
    print(slopes.round(1).to_string()); print(separation.round(2).to_string()); print(resid)
    out = Path(sys.argv[3])
    json.dump({"slopes_pct": slopes.round(3).to_dict(), "city_mae": separation.round(4).to_dict(), "mean_residual": resid},
              open(out / "city_evidence.json", "w"), indent=1)
