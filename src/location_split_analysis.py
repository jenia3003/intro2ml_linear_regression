"""Figures and summary for the location-grouped 80/20 report rerun.

Usage: python src/location_split_analysis.py data/processed/airbnb_prices_european_cities_processed.csv notebooks/lab1_demo_ids.csv reports/location_split
"""
import sys, json
from pathlib import Path
__file__ = str(Path(__file__).with_name("location_split_protocol.py"))
sys.argv = ["location_split_protocol.py", sys.argv[1], sys.argv[2], sys.argv[3]]
exec(Path(__file__).read_text(encoding="utf-8"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
TEAL, GREY, NAVY = "#0f7c7c", "#7a8792", "#1d3b4f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3ecec"})
CH = chosen; m9 = final[CH]
tm = test_mask.to_numpy(); p_in = preds[CH][tm]; y_in = test_in.realSum.to_numpy()
R = {}

# 1 tolerance curve
th = [1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
rel = np.abs(y_in - p_in) / y_in; cities = test_in.city.to_numpy()
cov = [100 * pd.Series(rel <= t / 100).groupby(cities).mean().mean() for t in th]
R["tolerance"] = dict(zip(th, cov))
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(th, cov, "-o", color=TEAL, ms=4)
for t in (10, 25, 50):
    ax.annotate(f"{cov[th.index(t)]:.2f}%", (t, cov[th.index(t)]), xytext=(4, -12), textcoords="offset points", color=NAVY)
ax.set(xlim=(0, 52), ylim=(0, 100), xlabel="Absolute relative error tolerance", ylabel="Macro share within tolerance",
       title=f"{CH} coverage across 14 error tolerances")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter()); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
fig.tight_layout(); fig.savefig(FIG / "m9_tolerance_80_20.png", dpi=220); plt.close(fig)

# 2 residual diagnostics
r_in = y_in - p_in; q = pd.qcut(p_in, 4, labels=[1, 2, 3, 4])
rq = pd.DataFrame({"q": q, "r": r_in}).groupby("q", observed=True).r.agg(["mean", "std"])
R["resid_quartiles"] = rq.round(2).to_dict()
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
lim = max(y_in.max(), p_in.max()) * 1.02
a.scatter(p_in, y_in, s=3, alpha=.2, color=TEAL, rasterized=True); a.plot([0, lim], [0, lim], "--", color=GREY, lw=.8)
a.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted price (EUR)", ylabel="Actual price (EUR)", title="Actual and predicted prices")
b.errorbar(rq.index.astype(int), rq["mean"], yerr=rq["std"], fmt="o", color=TEAL, ecolor=NAVY, capsize=4); b.axhline(0, ls="--", color=GREY, lw=.8)
b.set(xticks=[1, 2, 3, 4], xlabel="Predicted price quartile (low to high)", ylabel="Actual minus predicted (EUR)", title="Residual mean and standard deviation")
fig.suptitle(f"{CH} residual diagnostics on the in-range test", fontweight="bold"); fig.tight_layout()
fig.savefig(FIG / "m9_residual_diagnostics_80_20.png", dpi=220); plt.close(fig)

# 3 ablation figure
ab = pd.DataFrame(abl).sort_values("dMacroMAE")
fig, ax = plt.subplots(figsize=(6, 3)); cols = [TEAL if v > 5 else GREY for v in ab.dMacroMAE]
ax.barh(ab.block, ab.dMacroMAE, color=cols)
for y_, v in enumerate(ab.dMacroMAE): ax.text(v + .4, y_, f"{v:.2f}", va="center")
ax.set(xlabel="Increase in validation macro MAE when block is removed (EUR)", title="What each feature block adds to M5", xlim=(0, ab.dMacroMAE.max() * 1.15))
fig.tight_layout(); fig.savefig(FIG / "m5_block_ablation_80_20.png", dpi=220); plt.close(fig)

# 4 subgroup diagnostics for chosen model
def grp(rows, p, key):
    d = pd.DataFrame({"k": rows[key].to_numpy(), "y": rows.realSum.to_numpy(), "p": p})
    d["ab"] = (d.y - d.p).abs(); d["r"] = d.y - d.p; d["h"] = d.ab / d.y <= .25
    return d.groupby("k").agg(N=("ab", "size"), MAE=("ab", "mean"), MeanResid=("r", "mean"), Cov25=("h", "mean"))
R["city"] = grp(test_in, p_in, "city").round(4).reset_index().to_dict("records")
R["room"] = grp(test_in, p_in, "room_type").round(4).reset_index().to_dict("records")

# 5 outlier audit and primary vs outlier
R["outlier"] = {n: results[n]["test_out"] for n in ["M3", "M4", "M5", "M6", "M7", "M8", "M9"]}
po = preds[CH][~tm]; R["outlier_meanresid"] = float((test_out.realSum.to_numpy() - po).mean())
R["outlier_residsd"] = float((test_out.realSum.to_numpy() - po).std())

# 6 rank diagnostics per city for M9 + M8 rank
Xtr = m9.prep_.transform(train_in[FEATS]); ranks = {}
for c in m9.reg_:
    D = m9._design(Xtr[Xtr.city == c], c); Dc = D - D.mean(0)
    ranks[c] = (int(np.linalg.matrix_rank(Dc)), D.shape[1], int((np.abs(D).max(0) < 1e-12).sum() + (D.std(0) < 1e-12).sum()))
R["m9_rank"] = ranks
m8 = final["M8"]; D8 = m8.model_.regressor_.named_steps["pre"].transform(m8.prep_.transform(train_in[FEATS])); D8c = D8 - D8.mean(0)
R["m8_rank"] = (int(np.linalg.matrix_rank(D8c)), D8.shape[1])
m7f = final["M7"].regressor_; D7 = m7f[:-1].transform(train_in[FEATS]); R["m7_rank"] = (int(np.linalg.matrix_rank(D7 - D7.mean(0))), D7.shape[1])
R["m7_iter"] = int(m7f.named_steps["reg"].n_iter_)

# 7 conditional examples (Barcelona profiles) for chosen model
bar = train_in[(train_in.city == "barcelona")]
prof = {}
for room in ["Private room", "Entire home/apt"]:
    s = bar[bar.room_type == room]
    row = s.iloc[[0]].copy()
    for c in ["person_capacity", "bedrooms", "cleanliness_rating", "guest_satisfaction_overall"]: row[c] = s[c].median()
    for c in ["dist", "metro_dist", "attr_index", "rest_index", "attr_index_norm", "rest_index_norm", "lng", "lat"]: row[c] = s[c].median()
    for c in FLAGS: row[c] = 0
    row["day_type"] = "weekends"
    base = m9.predict(row[FEATS])[0]
    cap = row.copy(); cap["person_capacity"] += 1
    dst = row.copy(); dst["dist"] += 1
    prof[room] = {"base": base, "cap+1": m9.predict(cap[FEATS])[0] - base, "dist+1": m9.predict(dst[FEATS])[0] - base,
                  "capacity": float(row.person_capacity.iloc[0]), "bedrooms": float(row.bedrooms.iloc[0]), "dist": float(row.dist.iloc[0])}
R["conditional"] = prof

# 8 demo
d = demo.copy(); d["M9"] = demo_pred[CH]; d["M2"] = demo_pred["M2"]
R["demo_all_MAE"] = {n: float((demo.realSum - demo_pred[n]).abs().mean()) for n in demo_pred}
bw = d[(d.city == "barcelona") & (d.day_type == "weekends")]
R["demo_bw"] = {"n": len(bw)}
for n in [CH, "M2"]:
    R["demo_bw"][n] = {"MAE": float((bw.realSum - bw[n]).abs().mean()), "r": float(np.corrcoef(bw.realSum, bw[n])[0, 1])}
if 9761 in d.index: R["demo_9761"] = {"y": float(d.loc[9761, "realSum"]), CH: float(d.loc[9761, "M9"]), "M2": float(d.loc[9761, "M2"]),
                                     "room": d.loc[9761, "room_type"], "cap": int(d.loc[9761, "person_capacity"]), "bed": int(d.loc[9761, "bedrooms"])}
demo_pred.round(4).to_csv(OUT / "demo_predictions_80_20.csv")
R["counts"] = counts; R["sel"] = sel.round(5).to_dict("records"); R["k_table"] = k_table.round(4).to_dict("records")
R["results"] = {n: {k: v for k, v in r.items()} for n, r in results.items()}; R["ablation"] = pd.DataFrame(abl).round(5).to_dict("records")
R["audit"] = audit.reset_index().to_dict("records")
json.dump(R, open(OUT / "summary.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(json.dumps({k: R[k] for k in ["tolerance", "resid_quartiles", "m9_rank", "m8_rank", "m7_rank", "m7_iter", "conditional", "demo_all_MAE", "demo_bw", "outlier_meanresid", "outlier_residsd"] + (["demo_9761"] if "demo_9761" in R else [])}, indent=1, default=float))
print(pd.DataFrame(R["city"])); print(pd.DataFrame(R["room"])); print(pd.DataFrame(R["outlier"]).T.round(3).to_string()); print(audit)
