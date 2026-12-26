"""CSV export of the reviewed F1 scores for the owner's dashboard (board 2395). Reads the score files, the extracted station files and the reviewed tables;
no forecast fields, no new kind of score. Writes no observation or forecast value at a station, only CRPS and counts. From the evalml checkout:
  dashboard_export.py --inits ../lists/final_jfm2025_inits.txt --members 20 OUTDIR REF_RUN B_RUN
Stops, and leaves no CSV, unless its values reproduce the reviewed tables (cells JSON of 65/33/32; station CRPS of all 65)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent), "src", "tools/crps-improve", "workflow/scripts"]
import final_common as fc
import json, re, hashlib
import numpy as np, pandas as pd, xarray as xr
import station_scores as s, intensity_inca as ii, event_thresholds as et
assert fc.SUBSET == "all 65 inits" and fc.M == 20
out, runs = Path(sys.argv[1]), sys.argv[2:]; assert runs == ["forecaster-stormy-plateau-2a79/378d", "forecaster-5k-e2dc/1b96"]
T = Path("../diag/final_jfm2025/tables"); assert hashlib.sha256((T / "all65_cells.json").read_bytes()).hexdigest() == "80a1b8091097050717ae18cba6622bc8c08845932f750101ed6261c9cd1d2d5b"
assert not list(out.glob("*.csv")), "CSV files already there"
name = dict(zip(runs, ("reference", "B"))); L = list(fc.LEADS); W = {"+6..30h": slice(0, 5), "+36..72h": slice(5, 12)}; V = s.V; csv = {}
sub = {k: [fc.INITS.index(fc.stamp(t)) for t in v] for k, v in zip(("all65", "milestone33", "new32"), fc.SUBSETS.values())}

# 1. KENDA, region icon, per lead: mean over inits; spread = sqrt(mean ensemble variance), rmse_mean = sqrt(mean squared error of the ensemble mean)
D = {}
for r in runs:
    p = []
    for i in fc.INITS:
        f = list(Path(f"output/data/runs/{r}/{i}").glob("verif_028b.nc")); assert len(f) == 1, (r, i)
        with xr.open_dataset(f[0]) as d:
            x = d.sel(source=r, region="icon", step=[np.timedelta64(h, "h") for h in L]).sel(station_group="all").squeeze("forecast_reference_time")
            p.append([[x[f"{v}.{q}"].transpose("step").values.astype(float) for q in ("CRPS", "ENS_VAR", "MSE")] for v in V])
    D[r] = np.array(p); assert D[r].shape == (65, 4, 3, 12) and np.isfinite(D[r]).all()  # init, variable, score, lead
rows, worst = [], 0
for n, k in sub.items():
    cells = {(c["var"], c["window"]): c for c in json.load(open(T / f"{n}_cells.json"))["cells"] if c["region"] == "icon"}; assert len(cells) == 8
    for j, v in enumerate(V):
        m = {r: D[r][k, j].mean(0) for r in runs}
        for w, l in W.items():
            for r, q in zip(runs, ("crps_ref", "crps_B")): worst = max(worst, abs(m[r][0, l].mean() / cells[v, w][q] - 1))
        rows += [(name[r], n, v, h, m[r][0, i], m[r][1, i] ** .5, m[r][2, i] ** .5) for r in runs for i, h in enumerate(L)]
assert worst < 1e-9, worst; print("1: 24 cells x 2 runs reproduced, largest relative difference", worst)
csv["kenda_per_lead.csv"] = pd.DataFrame(rows, columns=["run", "subset", "var", "lead_h", "crps", "spread", "rmse_mean"])

# 2./3. stations: same stations, height correction, fair CRPS and missing windows as station_scores.table()
c = s.stations(); assert (c.data_owner == "MeteoSchweiz").all()
o = pd.read_csv(s.OBS); o["t"] = pd.to_datetime(o.termin.astype(str), format="%Y%m%d%H%M%S"); vt = [[pd.Timestamp(t) for t in ii.vts(i)] for i in fc.INITS]
Y = {v: np.stack([o.pivot(index="t", columns="station", values=v).reindex(index=t, columns=c.station).values for t in vt]) for v in V}; Y["T_2M"] = Y["T_2M"] + 273.15; Y["PMSL"] = Y["PMSL"] * 100
C = {}
for r in runs:
    z = [np.load(f"../diag/station_scores/st_{r.replace('/', '_')}_{i}.npz") for i in fc.INITS]; assert all(np.array_equal(x["station"], c.station) and x["f_T_2M"].shape[0] == 20 for x in z)
    for v in V: C[r, v] = s.fair(np.stack([x["f_" + v] for x in z], 1).astype("f8") + (s.GAMMA * c.dz_model.values if v == "T_2M" else 0), Y[v])  # init, lead, station
reg = et._region_masks(c.lat.values, c.lon.values); band = {"all": np.ones(len(c), bool), "alpensuedseite": reg["alpensuedseite"], "1000-2000 m": ((c.elev >= 1000) & (c.elev < 2000)).values}
def masked(r, v, b): return np.where(np.isfinite(Y[v]) & band[b] & c["use_" + v].values, C[r, v], np.nan)
def nm(a, ax):  # nanmean without a warning where nothing is observed
    n = np.isfinite(a).sum(ax); return np.where(n > 0, np.nansum(a, ax) / np.maximum(n, 1), np.nan)
ref = {}  # reviewed rows of all65_stations.txt: CRPS of the reference, change of B
for t in (T / "all65_stations.txt").read_text().splitlines():
    g = re.match(r"(T_2M|SP_10M|TOT_PREC6|PMSL) +(all|alpensuedseite|1000-2000 m) *(\+\d+\.\.\d+h) +n=(\d+) +CRPS (\S+) \| 5k-e2dc: CRPS +(\S+) \[", t)
    if g: ref[g[1], g[2], g[3]] = (int(g[4]), g[5], g[6])
seen = 0; per = []
for (v, b, w), (n, x, q) in ref.items():
    e = [nm(nm(masked(r, v, b)[:, W[w]], 1), 1) for r in runs]; assert np.isfinite(e).all(); a = [x_.mean() for x_ in e]; per += [(v, b, w, i, x_, y_) for i, x_, y_ in zip(fc.INITS, *e)]; k = int(np.isfinite(masked(runs[0], v, b)).any((0, 1)).sum())
    assert (k, f"{a[0]:.4g}", f"{100 * (a[1] / a[0] - 1):+.1f}") == (n, x, q), (v, b, w, k, a, n, x, q); seen += 1
assert {(v, "all", w) for v in V for w in W} | {("T_2M", "1000-2000 m", w) for w in W} | {("SP_10M", "alpensuedseite", w) for w in W} <= set(ref); print("2/3:", seen, "station rows of all65_stations.txt reproduced")
csv["station_rows_per_init.csv"] = pd.DataFrame(per, columns=["var", "group", "lead_range", "init", "crps_ref", "crps_b"])  # their plain mean over the 65 inits is the reviewed row
print("stations:", len(c), "in the frozen list, owner MeteoSchweiz:", int((c.data_owner == "MeteoSchweiz").sum()), "| used:", {v: int(c["use_" + v].sum()) for v in V}, "| station windows left out:", sorted(fc.EXCLUDED["station"]))
rows = []
for v in V:
    a, b = (masked(r, v, "all") for r in runs); assert np.array_equal(np.isnan(a), np.isnan(b))
    for w, l in W.items():
        n = np.isfinite(a[:, l]).sum((0, 1)); x, y = nm(a[:, l], (0, 1)), nm(b[:, l], (0, 1))
        rows += [(c.station[j], c["name"][j], c.lat[j], c.lon[j], c.elev[j], c.region[j], v, w, x[j], y[j], n[j]) for j in np.nonzero(n)[0]]
csv["station_crps.csv"] = pd.DataFrame(rows, columns=["station_id", "name", "lat", "lon", "height_m", "region", "var", "lead_range", "crps_ref", "crps_b", "n"])
rows = []
for v, b in (("T_2M", "1000-2000 m"), ("SP_10M", "alpensuedseite")):
    for r in runs:
        x = masked(r, v, b); m = nm(x, 2)  # init, lead: mean over the stations; then over the inits that have observations
        rows += [(name[r], v, b, h, np.nanmean(m[:, i]), int(np.isfinite(m[:, i]).sum()), int(np.isfinite(x[:, i]).sum())) for i, h in enumerate(L)]
csv["station_flags_per_lead.csv"] = pd.DataFrame(rows, columns=["run", "var", "group", "lead_h", "crps", "n_inits", "n"])

# 4. copied from the reviewed tables, nothing recomputed
rows = []; num = r"([\d.]+) \[([\d.]+),([\d.]+)\]"
for n in sub:
    k = 0
    for t in (T / f"{n}_p999.txt").read_text().splitlines():
        g = re.match(rf"(all|alpennordhang|alpensuedseite|<1000 m|>=1000 m) *(\+\S+h) +n=(\d+) +p([\d.]+) gauge +([\d.]+) mm \|.*\| stormy-platea {num} \| 5k-e2dc {num}$", t.rstrip())
        if g: k += 1; rows += [(m, n, g[1], g[2], "p" + g[4], *g.groups()[a:a + 3], g[3]) for m, a in (("reference", 5), ("B", 8))]
    assert k == 20, (n, k)
csv["gauge_quantile_ratio.csv"] = pd.DataFrame(rows, columns=["run", "subset", "region", "lead_range", "quantile", "ratio_to_gauge", "ci_low", "ci_high", "n"])

out.mkdir(exist_ok=True)
for f, d in csv.items(): d.to_csv(out / f, index=False, float_format="%.17g"); print(f, len(d), "rows")
(out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in csv))
