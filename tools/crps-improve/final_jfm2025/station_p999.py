"""Added after the first station table (board 1765 #3), info: 6-h precipitation p99 / p99.9 at the gauges, ratio to the gauges, 5-95 % block bootstrap.
usage: station_p999.py --inits FILE --members N OUTDIR REF_RUN B_RUN [..]   same stations, windows and data as station_scores.py (imported, unchanged)"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent), "src", "tools/crps-improve", "workflow/scripts"]
import final_common as fc
import numpy as np, pandas as pd, station_scores as s, intensity_rows as ir, intensity_inca as ii, event_thresholds as et
from evalml.crps_cells import block_ids, block_draws
from scipy.spatial import cKDTree
out, runs = sys.argv[1], sys.argv[2:]; ir.guard(runs); c = s.stations(); ini = fc.INITS; o = pd.read_csv(s.OBS); o["t"] = pd.to_datetime(o.termin.astype(str), format="%Y%m%d%H%M%S"); G = o.pivot(index="t", columns="station", values="TOT_PREC6")
Y = np.stack([G.reindex(index=[pd.Timestamp(t) for t in ii.vts(i)], columns=c.station).values for i in ini]); Z = {r: [np.load(f"{out}/st_{r.replace('/', '_')}_{i}.npz") for i in ini] for r in runs}
F = {r: np.stack([z["f_TOT_PREC6"] for z in Z[r]], 1) for r in runs}; K = np.stack([z["k_TOT_PREC6"] for z in Z[runs[0]]])
zi = np.load("../diag/intensity/inca_fields.npz"); k = et._kenda(); cs = np.cos(np.deg2rad(46.8)); n = zi["near"]; cell = cKDTree(np.c_[k["lon"][n] * cs, k["lat"][n]]).query(np.c_[c.lon * cs, c.lat])[1]
I = np.stack([[zi[t][cell] if t in zi.files else np.full(len(c), np.nan) for t in ii.vts(i)] for i in ini])
W = np.r_[[np.ones(len(ini))], block_draws(block_ids(ini))[:1000]]; reg = et._region_masks(c.lat.values, c.lon.values)
S = {"all": np.ones(len(c), bool), "alpennordhang": reg["alpennordhang"], "alpensuedseite": reg["alpensuedseite"], "<1000 m": (c.elev < 1000).values, ">=1000 m": (c.elev >= 1000).values}
def quant(x, g, q):  # weighted quantile (inverse cdf) for every draw; first row = the sample itself
    a = np.argsort(x); x, g = x[a], g[a]; r = np.empty((len(W), len(q)))
    for j, w in enumerate(W): u = np.cumsum(w[g]); r[j] = x[np.searchsorted(u, np.array(q) * u[-1])]
    return r
Q = [.99, .999]
for sn, sm in S.items():
    for wn, l in {"+6..30h": slice(0, 5), "+36..72h": slice(5, 12)}.items():
        m = (np.isfinite(Y) & np.isfinite(I) & sm & c.use_TOT_PREC6.values)[:, l]; g = np.nonzero(m)[0]; y = quant(Y[:, l][m], g, Q); src = {"INCA": [I[:, l][m]], "KENDA": [K[:, l][m]], **{r.split("/")[0][11:24]: [f[:, l][m] for f in F[r]] for r in runs}}; res = {a: np.mean([quant(x, g, Q) for x in v], 0) for a, v in src.items()}
        for i, q in enumerate(Q): print(f"{sn:<15}{wn:<9}n={len(g):<6}p{100*q:g} gauge {y[0, i]:5.1f} mm | " + " | ".join("{} {:.2f} [{:.2f},{:.2f}]".format(a, r[0, i] / y[0, i], *np.percentile(r[1:, i] / y[1:, i], [5, 95])) for a, r in res.items()), flush=True)
