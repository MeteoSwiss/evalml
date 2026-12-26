"""Precipitation quantiles and wet area against INCA (board 1693/1694), info only; from the evalml checkout:
  intensity_inca.py fields OUTDIR WORKERS RUN            6-h INCA amounts at the valid times of RUN's inits (windows with a missing field are dropped)
  intensity_inca.py extract OUTDIR WORKERS RUN [RUN ..]  per run and init: q (truth, ens mean, member max, mean of member quantiles) and wet area
  intensity_inca.py --inits FILE --members N table OUTDIR REF_RUN B_RUN      (this copy: table only)
Everything on the INCA cells: forecast (and KENDA) values are those of the nearest KENDA node, the mapping of event_thresholds.py; same region masks."""
import sys, os, glob, time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import final_common as fc
import numpy as np
import intensity_rows as ir
LEADS, Q, WET, M = ir.LEADS, ir.Q, ir.WET, ir.MEMBERS
def field(t):
    import event_thresholds as et
    from data_input.inca import INCA_VARIABLES, _read_analysis, analysis_file
    var = INCA_VARIABLES["TOT_PREC"]; tot = 0.0
    for s in et.slots(np.datetime64(t, "h")):
        f = analysis_file(et.INCA, var, s); da = _read_analysis(f, var.prefix) if f.exists() else None
        if da is None: return t, None, None
        assert da.attrs["units"] == "mm/h"; tot = tot + da.values.astype("f8"); xy = (da["x"].values, da["y"].values)
    return t, (tot.ravel() / 36 * 6).astype("f4"), xy
def vts(init): return [str(np.datetime64(datetime.strptime(init, "%Y%m%d%H%M"), "h") + np.timedelta64(h, "h")) for h in LEADS]
def one(out, run, init):
    import event_thresholds as et, dask
    from verification_metrics import load_ensemble_forecast
    from data_input import load_truth_data
    from verification.spatial import map_forecast_to_truth
    f = Path(out) / f"inca_{run.replace('/', '_')}_{init}.npz"
    if f.exists(): return f.name, 0.0
    dask.config.set(scheduler="threads", num_workers=5); t0 = time.time(); rt = datetime.strptime(init, "%Y%m%d%H%M"); st = [0] + LEADS
    fc = load_ensemble_forecast(Path(f"output/data/runs/{run}/{init}/grib"), rt, st, ["TOT_PREC6"], M); tr = load_truth_data(ir.truth_root(), rt, st, ["TOT_PREC6"])
    fc = map_forecast_to_truth(fc, tr); tr = tr.sel(time=fc["valid_time"]); z = np.load(Path(out) / "inca_fields.npz"); near, R = z["near"], list(z["regions"]); reg = z["masks"]
    res = np.full((len(LEADS), len(R), 5, len(Q)), np.nan); wet = np.full((len(LEADS), len(R), 4, len(WET)), np.nan)  # q: INCA, ens mean, member max, member, KENDA; wet: INCA, ens mean, member, KENDA
    for i, (h, t) in enumerate(zip(LEADS, vts(init))):
        if t not in z.files: continue
        o = z[t].astype("f8"); s = np.timedelta64(h, "h"); x = fc["TOT_PREC6"].sel(step=s).squeeze(drop=True).transpose("member", ...).values.reshape(M, -1)[:, near].astype("f8")
        k_ = tr["TOT_PREC6"].sel(step=s).squeeze(drop=True).values.ravel()[near].astype("f8"); mean, top = x.mean(0), x.max(0)
        for j in range(len(R)):
            k = reg[j]; res[i, j] = [np.percentile(o[k], Q), np.percentile(mean[k], Q), np.percentile(top[k], Q), np.percentile(x[:, k], Q, axis=1).mean(1), np.percentile(k_[k], Q)]
            wet[i, j] = [[(a >= w).mean() for w in WET] for a in (o[k], mean[k], x[:, k], k_[k])]
    tmp = f.with_name(f".{os.getpid()}.npz"); np.savez(tmp, q=res, wet=wet, regions=R); tmp.rename(f); return f.name, time.time() - t0
def table(O, REF, B):
    sys.path.insert(0, "src"); from evalml.crps_cells import block_ids, block_draws
    def load(run):
        fs = sorted(glob.glob(f"{O}/inca_{run.replace('/', '_')}_2*.npz")); fs = fc.keep(fs, lambda f: f[:-4].split("_")[-1]); d = [np.load(f) for f in fs]
        return [f[:-4].split("_")[-1] for f in fs], np.stack([x["q"] for x in d]), np.stack([x["wet"] for x in d]), list(d[0]["regions"])
    ini, r, rw, R = load(REF); i2, b, bw, _ = load(B); assert ini == i2 and np.array_equal(r[..., 0, :], b[..., 0, :], equal_nan=True)
    w = block_draws(block_ids(ini)); W = {"+6..30h": range(0, 5), "+36..72h": range(5, 12)}; used = np.isfinite(r[..., 0, 0, 0]); assert used.size - used.sum() == fc.LOST["inca"]; print("init x lead windows used", int(used.sum()), "of", used.size)
    def pct(x, t):  # sums over used leads, so dropped windows drop for truth and forecasts alike
        a, c = np.nansum(x, 1), np.nansum(t, 1); q = np.percentile(100 * ((w @ a) / (w @ c) - 1), [5, 95]); return f"{100*(a.sum()/c.sum()-1):+6.1f} [{q[0]:+.1f},{q[1]:+.1f}]"
    for j, g in enumerate(R):
        for n, l in W.items():
            l = list(l)
            for qi, q in enumerate(("p90", "p98", "p99.9")):
                f = lambda d, s: d[:, l, j, s, qi]; t = f(r, 0); m = lambda d, s: 100 * (np.nansum(f(d, s)) / np.nansum(t) - 1)
                print(f"{g:<16}{n:<9}{q:<6} INCA {np.nanmean(t):6.2f} | KENDA {pct(f(r,4),t)} | member: ref {pct(f(r,3),t)}  B {pct(f(b,3),t)} | mean: ref {m(r,1):+6.1f} B {m(b,1):+6.1f} | max: ref {m(r,2):+6.1f} B {m(b,2):+6.1f}")
            for wi, th in enumerate(WET):
                f = lambda d, s: np.nansum(d[:, l, j, s, wi]) / np.nansum(d[:, l, j, 0, wi]); print(f"{g:<16}{n:<9}wet >= {th} mm INCA {np.nanmean(rw[:, l, j, 0, wi]):.3f} | ratio KENDA {f(rw,3):.2f} | member: ref {f(rw,2):.2f} B {f(bw,2):.2f} | mean: ref {f(rw,1):.2f} B {f(bw,1):.2f}")
if __name__ == "__main__":
    mode, out = sys.argv[1:3]; assert mode == "table"
    if mode == "table": table(out, *sys.argv[3:5]); sys.exit()
    n, runs = int(sys.argv[3]), sys.argv[4:]; ir.guard(runs); bad = 0
    if mode == "fields":
        import event_thresholds as et
        V = sorted({t for i in ir.inits(runs[0]) for t in vts(i)})
        with ProcessPoolExecutor(n) as ex: got = list(ex.map(field, V, chunksize=4))
        xy = [g[2] for g in got if g[2] is not None]; assert all(np.array_equal(a[0], xy[0][0]) and np.array_equal(a[1], xy[0][1]) for a in xy)
        m = et._inca_masks(*xy[0]); s = et._kenda(); from pyproj import Transformer; from scipy.spatial import cKDTree
        X, Y = np.meshgrid(*xy[0]); lon, lat = Transformer.from_crs("EPSG:21781", "EPSG:4326", always_xy=True).transform(X.ravel(), Y.ravel()); c = np.cos(np.deg2rad(46.8))
        near = cKDTree(np.c_[s["lon"] * c, s["lat"]]).query(np.c_[lon * c, lat])[1]; assert np.array_equal(s["land"][near], m["land"])
        six = [r for r in et.REGIONS if r != "icon"]; reg = {"swiss-6-regions": np.any([m["reg"][r] for r in six], axis=0), "alpennordhang": m["reg"]["alpennordhang"], "alpensuedseite": m["reg"]["alpensuedseite"]}
        np.savez(Path(out) / "inca_fields.npz", near=near, regions=list(reg), masks=np.array(list(reg.values())), **{t: a for t, a, _ in got if a is not None})
        print("windows", len(V), "dropped", [t for t, a, _ in got if a is None], "cells", {k: int(v.sum()) for k, v in reg.items()})
    else:
        with ProcessPoolExecutor(n) as ex:
            fut = {ex.submit(one, out, r, i): (r, i) for i in ir.inits(runs[0]) for r in runs if not os.environ.get("ONLY") or i == os.environ["ONLY"]}
            for u in as_completed(fut):
                try: print("ok", *u.result(), flush=True)
                except Exception as e: bad += 1; print("FAILED", fut[u], type(e).__name__, str(e)[:300], flush=True)
    print("failed", bad); sys.exit(bool(bad))
