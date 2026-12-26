"""Intensity rows of milestone runs (board 1634/1635/1637): info only, no gate.

extract:  intensity_rows.py extract OUTDIR WORKERS RUN [RUN ...]   one npz per run and init (kept if present), run from the evalml checkout
          intensity_rows.py inca OUTDIR WORKERS RUN                INCA event statistic at the valid times of RUN's inits
Per init, 6-hourly lead +6..+72 h and region (icon, six Swiss regions), on the truth (KENDA-CH1) nodes:
  q[...]    p90/p98/p99.9 over the region of SP_10M and TOT_PREC6: truth, ensemble mean, member maximum, mean over members of each member's quantile
  wet[...]  fraction of nodes with TOT_PREC6 >= 0.1 / 1 mm: truth, ensemble mean, mean over members
  ev[...]   event statistic of the frozen thresholds: W = p99 SP_10M over land <= 2000 m, P = p95 TOT_PREC6 over all cells: truth, ensemble mean, each member
Masks, statistic and INCA reader are imported from tools/crps-improve/event_thresholds.py; forecast and truth are loaded with evalml's own functions."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
sys.dont_write_bytecode = True
for p in ("tools/crps-improve", "workflow/scripts", "src"): sys.path.insert(0, str(Path(p).resolve()))
import numpy as np
LEADS = list(range(6, 73, 6)); Q = [90, 98, 99.9]; WET = [0.1, 1.0]; MEMBERS = 10

MAX_VALID = np.datetime64("2025-04-03T00", "h")  # board 1652: JFM 2025 only; Apr-Dec 2025 stays unread until the event evaluation

def guard(runs):
    last = max(np.datetime64(datetime.strptime(i, "%Y%m%d%H%M"), "h") for r in runs for i in inits(r)) + np.timedelta64(LEADS[-1], "h")
    print(f"max valid time {last} (limit {MAX_VALID})", flush=True)
    assert last <= MAX_VALID, "valid times beyond the allowed period"

def truth_root():
    import yaml
    return Path(yaml.safe_load(open("../configs/B2k/milestone-jfm2025-B-2k.yaml"))["truth"]["root"])

def one(out, run, init):
    import event_thresholds as et, dask
    from verification_metrics import load_ensemble_forecast
    from data_input import load_truth_data
    from verification.spatial import map_forecast_to_truth
    dask.config.set(scheduler="threads", num_workers=6)
    f = Path(out) / f"{run.replace('/', '_')}_{init}.npz"
    if f.exists(): return f.name, 0.0
    t0 = time.time(); rt = datetime.strptime(init, "%Y%m%d%H%M"); par = ["SP_10M", "TOT_PREC6"]; steps = [0] + LEADS
    fc = load_ensemble_forecast(Path(f"output/data/runs/{run}/{init}/grib"), rt, steps, par, MEMBERS)
    tr = load_truth_data(truth_root(), rt, steps, par)
    fc = map_forecast_to_truth(fc, tr); tr = tr.sel(time=fc["valid_time"])
    s = et._kenda()
    assert np.allclose(tr["latitude"].values.ravel(), s["lat"], atol=1e-4) and np.allclose(tr["longitude"].values.ravel(), s["lon"], atol=1e-4), "truth is not on the mask grid"
    R = list(et.REGIONS); nL, nR = len(LEADS), len(R); res = {}
    for v in par: res[f"q_{v}"] = np.full((nL, nR, 4, len(Q)), np.nan)      # truth, ens mean, member max, mean of member quantiles
    res["wet"] = np.full((nL, nR, 3, len(WET)), np.nan)                       # truth, ens mean, mean over members
    res["ev_W"] = np.full((nL, nR, 2 + MEMBERS), np.nan); res["ev_P"] = res["ev_W"].copy()  # truth, ens mean, members
    for i, h in enumerate(LEADS):
        st = np.timedelta64(h, "h")
        for v in par:
            x = fc[v].sel(step=st).squeeze(drop=True).transpose("member", ...).values.reshape(MEMBERS, -1).astype("f8")
            o = tr[v].sel(step=st).squeeze(drop=True).values.ravel().astype("f8")
            assert x.shape[1] == o.size == s["lat"].size and np.isfinite(x).all() and np.isfinite(o).all(), (v, h, x.shape, o.shape)
            mean, top = x.mean(0), x.max(0)
            for j, r in enumerate(R):
                k = s["reg"][r]
                mq = np.percentile(x[:, k], Q, axis=1)
                res[f"q_{v}"][i, j] = [np.percentile(o[k], Q), np.percentile(mean[k], Q), np.percentile(top[k], Q), mq.mean(1)]
                e = s["masks"][("land2000", r)] if v == "SP_10M" else k
                p = 99 if v == "SP_10M" else 95
                res["ev_W" if v == "SP_10M" else "ev_P"][i, j] = np.r_[np.percentile(o[e], p), np.percentile(mean[e], p), np.percentile(x[:, e], p, axis=1)]
                if v == "TOT_PREC6":
                    res["wet"][i, j] = [[(a >= w).mean() for w in WET] for a in (o[k], mean[k])] + [[(x[:, k] >= w).mean() for w in WET]]
    tmp = f.with_suffix(f".{os.getpid()}.tmp.npz"); np.savez(tmp, regions=R, leads=LEADS, **res); tmp.rename(f)
    return f.name, time.time() - t0

def inca(t):
    import event_thresholds as et
    try: return t, et.inca_window(np.datetime64(t, "h"))
    except Exception as e: return t, {"lost": [f"{type(e).__name__}: {e}"]}

def inits(run): return sorted(p.name for p in Path(f"output/data/runs/{run}").glob("2*") if (p / "ic_label.json").exists())

if __name__ == "__main__":
    mode, out, n, runs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    Path(out).mkdir(parents=True, exist_ok=True); bad = 0; guard(runs)
    with ProcessPoolExecutor(n) as ex:
        if mode == "extract":
            only = os.environ.get("ONLY"); todo = [(r, i) for i in inits(runs[0]) for r in runs if not only or i == only]
            fut = {ex.submit(one, out, *k): k for k in todo}
            for u in as_completed(fut):
                try: print("ok", *u.result(), flush=True)
                except Exception as e: bad += 1; print("FAILED", fut[u], type(e).__name__, str(e)[:400], flush=True)
        else:
            import event_thresholds as et
            vt = sorted({str(np.datetime64(datetime.strptime(i, "%Y%m%d%H%M"), "h") + np.timedelta64(h, "h")) for i in inits(runs[0]) for h in LEADS})
            got = dict(ex.map(inca, vt, chunksize=4))
            np.savez(Path(out) / "inca.npz", times=vt, regions=list(et.REGIONS), p95=np.array([[got[t].get(f"precip/inca/{r}", np.nan) for r in et.REGIONS] for t in vt]), lost=[len(got[t]["lost"]) for t in vt])
            print("inca windows", len(vt), "dropped", sum(bool(got[t]["lost"]) for t in vt), [ (t, got[t]["lost"][:1]) for t in vt if got[t]["lost"]][:8])
    print("failed", bad); sys.exit(bool(bad))
