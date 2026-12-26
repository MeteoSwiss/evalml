"""Station rows (board 1712-1719; plan approved in 1716 before any scoring), info only. From the evalml checkout:
  station_scores.py extract OUTDIR WORKERS RUN [RUN ..]   members, KENDA and INCA at the stations, one npz per run and init
  station_scores.py --inits FILE --members N table OUTDIR REF_RUN B_RUN [B_RUN ..]
Nearest KENDA node; T_2M corrected with evalml's 6.5 K/km; fair CRPS, ratio of means; equal weight per station (a station-window missing in the
observations is missing for every run); 7-day block bootstrap of evalml.crps_cells. Observations: the MeteoSchweiz-only file, frozen list 72500a18."""
import sys, os, glob, time, hashlib
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import final_common as fc
_d = Path(".venv/share/eccodes-cosmo-resources/definitions").resolve(); assert _d.is_dir(), _d; os.environ["ECCODES_DEFINITION_PATH"] = str(_d)  # as in workflow/rules/verification.smk; without it PMSL is not found
import numpy as np, pandas as pd
import intensity_rows as ir, intensity_inca as ii
LIST, OBS = "../diag/station_coverage/station_list_frozen.csv", "../stations/jfm2025_meteoschweiz/obs_selected.csv.gz"; COV = "../diag/station_coverage/stations_selected.csv"
SHA = {LIST: "72500a18514b7f1e282b2c1012b2425c2faffdf799becd2af312a93e1ad8809c", OBS: "082189821ec0e40b1d6b21975db1a24eeebfa42d68b0b097a35a656902000d13",
       COV: "eb4a26c317dfbd0da95c77aae64fd608c17fd21e1d09f83543d3c1a09b63dddd"}
V = ["T_2M", "SP_10M", "TOT_PREC6", "PMSL"]; L = ir.LEADS; M = ir.MEMBERS; GAMMA = 0.0065
def stations():
    for f, s in SHA.items(): assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == s, f
    l = pd.read_csv(LIST); c = pd.read_csv(COV).set_index("station").loc[sorted(l.station_id.unique())].reset_index()
    for v in V: c["use_" + v] = c.station.isin(l[l.variable == v].station_id)
    assert (c.data_owner == "MeteoSchweiz").all() and len(l) == 543 and {(v, x) for v in V for x in c.station[c["use_" + v]]} == set(zip(l.variable, l.station_id)), "stations differ from the frozen list"; return c
def one(out, run, init):
    import dask
    from verification_metrics import load_ensemble_forecast
    from data_input import load_truth_data
    from verification.spatial import map_forecast_to_truth
    f = Path(out) / f"st_{run.replace('/', '_')}_{init}.npz"
    if f.exists(): return f.name, 0.0
    dask.config.set(scheduler="threads", num_workers=5); t0 = time.time(); rt = datetime.strptime(init, "%Y%m%d%H%M"); st = [0] + L; c = stations(); node = c.node.values
    fc = load_ensemble_forecast(Path(f"output/data/runs/{run}/{init}/grib"), rt, st, V, M); tr = load_truth_data(ir.truth_root(), rt, st, V); fc = map_forecast_to_truth(fc, tr); tr = tr.sel(time=fc["valid_time"])
    lat, lon = tr["latitude"].values.ravel()[node], tr["longitude"].values.ravel()[node]; assert np.all(np.hypot((lat - c.lat) * 111.2, (lon - c.lon) * 76.1) < 1.1), "node index is not on the truth grid"
    r = {}
    for v in V:
        x = fc[v].isel(values=node).sel(step=[np.timedelta64(h, "h") for h in L]).squeeze(drop=True).transpose("member", "step", "values"); r["f_" + v] = x.values.astype("f4")
        r["k_" + v] = tr[v].isel(values=node).sel(step=[np.timedelta64(h, "h") for h in L]).squeeze(drop=True).transpose("step", "values").values.astype("f4")
        for q, sh in (("f_", (M, len(L), len(c))), ("k_", (len(L), len(c)))):  # every member, lead and station, never a silent gap
            z = r[q + v]; assert z.shape == sh and np.isfinite(z).all() and (z.min() >= 0 if v == "TOT_PREC6" else z.max() > z.min()), (q + v, z.shape, sh, int((~np.isfinite(z)).sum()), float(z.min()))
            if z.max() == 0: print("all-zero (dry init)", q + v, run, init, flush=True)
    tmp = f.with_name(f".st{os.getpid()}.npz"); np.savez(tmp, station=c.station.values, **r); tmp.rename(f); return f.name, time.time() - t0
def fair(x, y):  # x (m, ...), y (...)
    m = x.shape[0]; s = np.sort(x, 0); w = (2 * np.arange(1, m + 1) - m - 1).reshape(-1, *[1] * (x.ndim - 1)); return np.abs(x - y).mean(0) - (w * s).sum(0) / (m * (m - 1))
def table(out, runs):
    from evalml.crps_cells import block_ids, block_draws
    c = stations(); ini = fc.INITS; o = pd.read_csv(OBS); o["t"] = pd.to_datetime(o.termin.astype(str), format="%Y%m%d%H%M%S"); vt = [[pd.Timestamp(t) for t in ii.vts(i)] for i in ini]
    Y = {v: np.stack([o.pivot(index="t", columns="station", values=v).reindex(index=t, columns=c.station).values for t in vt]) for v in V}; Y["T_2M"] = Y["T_2M"] + 273.15; Y["PMSL"] = Y["PMSL"] * 100
    F, K = {}, {}
    for r in runs:
        z = [np.load(f"{out}/st_{r.replace('/', '_')}_{i}.npz") for i in ini]; assert all(np.array_equal(x["station"], c.station) and x["f_T_2M"].shape[0] == fc.M for x in z); F[r] = {v: np.stack([x["f_" + v] for x in z], 1).astype("f8") for v in V}; K = K or {v: np.stack([x["k_" + v] for x in z]).astype("f8") for v in V}
    from scipy.spatial import cKDTree
    zi = np.load("../diag/intensity/inca_fields.npz"); near = zi["near"]; import event_thresholds as et; s = et._kenda(); cs = np.cos(np.deg2rad(46.8)); g = np.c_[s["lon"][near] * cs, s["lat"][near]]; dd, cell = cKDTree(g).query(np.c_[c.lon * cs, c.lat]); print("INCA cell distance km max", round(dd.max() * 111.2, 2))
    I = np.stack([[zi[t][cell] if t in zi.files else np.full(len(c), np.nan) for t in ii.vts(i)] for i in ini]).astype("f8")
    dz = c.dz_model.values; lap = lambda x: x + GAMMA * dz  # dz = model - station height
    w = block_draws(block_ids(ini)); W = {"+6..30h": slice(0, 5), "+36..72h": slice(5, 12)}
    reg = et._region_masks(c.lat.values, c.lon.values); S = {"all": np.ones(len(c), bool), "alpennordhang": reg["alpennordhang"], "alpensuedseite": reg["alpensuedseite"], "<1000 m": (c.elev < 1000).values, "1000-2000 m": ((c.elev >= 1000) & (c.elev < 2000)).values, ">2000 m": (c.elev >= 2000).values}
    def ms(a, k, l): return np.nanmean(np.nanmean(np.where(k, a[:, l], np.nan), 1), 1)
    q = lambda a, b: "{:+6.1f} [{:+.1f},{:+.1f}]".format(100 * (a.mean() / b.mean() - 1), *np.percentile(100 * ((w @ a) / (w @ b) - 1), [5, 95])); name = [r.split("/")[0].replace("forecaster-", "")[:16] for r in runs]
    var = [("T_2M", "T_2M", None), ("T_2M no corr", "T_2M", "raw"), ("T_2M |dz|<=200", "T_2M", "dz"), ("SP_10M", "SP_10M", None), ("TOT_PREC6", "TOT_PREC6", None), ("PMSL", "PMSL", None)]
    for lab, v, mode in var:
        y = Y[v]; f = {r: lap(F[r][v]) if v == "T_2M" and mode != "raw" else F[r][v] for r in runs}; cr = {r: fair(f[r], y) for r in runs}
        for sn, sm in S.items():
            if mode and sn != "all": continue
            k = np.isfinite(y[:, :]) & (sm & c["use_" + v].values & ((np.abs(dz) <= 200) if mode == "dz" else True)); n = int((k.any((0, 1))).sum())
            if n < 5: continue
            for wn, l in W.items():
                kl = k[:, l]; a = {r: ms(cr[r], kl, l) for r in runs}; mae = {r: ms(np.abs(f[r].mean(0) - y), kl, l) for r in runs}; b = {r: ms(f[r].mean(0) - y, kl, l).mean() for r in runs}
                print(f"{lab:<15}{sn:<14}{wn:<9}n={n:<4} CRPS {a[runs[0]].mean():.4g} | " + " | ".join(f"{name[i]}: CRPS {q(a[r], a[runs[0]])} MAE {q(mae[r], mae[runs[0]])}" for i, r in enumerate(runs) if i) + " | bias " + " ".join(f"{b[r]:+.3f}" for r in runs))
    print("== precipitation at the gauges: ratio to the gauges (n station-windows); quantiles over all station-windows, members pooled")
    y = Y["TOT_PREC6"]
    for sn, sm in S.items():
        for wn, l in W.items():
            k = (np.isfinite(y) & np.isfinite(I) & sm & c["use_TOT_PREC6"].values)[:, l]; G = y[:, l][k]; src = {"INCA": I[:, l][k][None], "KENDA": K["TOT_PREC6"][:, l][k][None], **{name[i]: F[r]["TOT_PREC6"][:, :, l][:, k] for i, r in enumerate(runs)}}
            print(f"{sn:<14}{wn:<9}n={k.sum():<6} gauge mean {G.mean():.3f} wet0.1 {(G >= .1).mean():.3f} wet1 {(G >= 1).mean():.3f} p99 {np.percentile(G, 99):.1f} | " + " | ".join(f"{m}: mean {x.mean()/G.mean():.2f} wet0.1 {(x >= .1).mean()/(G >= .1).mean():.2f} wet1 {(x >= 1).mean()/(G >= 1).mean():.2f} p99 {np.mean([np.percentile(e, 99) for e in x])/np.percentile(G, 99):.2f}" for m, x in src.items()))
if __name__ == "__main__":
    mode, out = sys.argv[1:3]; assert mode == "table"
    if mode == "table": ir.guard(sys.argv[3:]); table(out, sys.argv[3:]); sys.exit()
    runs = sys.argv[4:]; ir.guard(runs); Path(out).mkdir(exist_ok=True); stations(); bad = 0
    with ProcessPoolExecutor(int(sys.argv[3])) as ex:
        fut = {ex.submit(one, out, r, i): (r, i) for i in ir.inits(runs[0]) for r in runs if not os.environ.get("ONLY") or i == os.environ["ONLY"]}
        for u in as_completed(fut):
            try: print("ok", *u.result(), flush=True)
            except Exception as e: bad += 1; print("FAILED", fut[u], type(e).__name__, str(e)[:300], flush=True); ex.shutdown(wait=False, cancel_futures=True); break
    print("failed", bad); sys.exit(bool(bad))
