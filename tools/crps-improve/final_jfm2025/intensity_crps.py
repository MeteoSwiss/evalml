"""TOT_PREC6 fair CRPS and ensemble-mean MAE against INCA on the INCA cells of intensity_inca.py (same windows, regions and nearest KENDA node); info only.
  intensity_crps.py extract OUTDIR WORKERS RUN [RUN ..]     (ONLY=init for one init)
  intensity_crps.py --inits FILE --members N table OUTDIR WORKERS REF_RUN B_RUN [..]  REA-L and KENDA are single fields: their CRPS is their MAE"""
import sys, os, time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import final_common as fc
_d = Path(".venv/share/eccodes-cosmo-resources/definitions").resolve(); assert _d.is_dir(); os.environ["ECCODES_DEFINITION_PATH"] = str(_d)
import numpy as np
import intensity_rows as ir, intensity_inca as ii
L, M = ir.LEADS, ir.MEMBERS
def fair(x, y): w = (2 * np.arange(1, M + 1) - M - 1)[:, None]; return np.abs(x - y).mean(0) - (w * np.sort(x, 0)).sum(0) / (M * (M - 1))
def one(out, run, init):
    import dask
    from verification_metrics import load_ensemble_forecast
    from data_input import load_truth_data
    from verification.spatial import map_forecast_to_truth
    f = Path(out) / f"crps_{run.replace('/', '_')}_{init}.npz"
    if f.exists(): return f.name, 0.0
    dask.config.set(scheduler="threads", num_workers=5); t0 = time.time(); rt = datetime.strptime(init, "%Y%m%d%H%M"); st = [0] + L
    fc = load_ensemble_forecast(Path(f"output/data/runs/{run}/{init}/grib"), rt, st, ["TOT_PREC6"], M); fc = map_forecast_to_truth(fc, load_truth_data(ir.truth_root(), rt, st, ["TOT_PREC6"])); z = np.load(Path(out) / "inca_fields.npz"); near, reg = z["near"], z["masks"]
    r = np.full((len(L), len(reg), 4), np.nan)  # CRPS, MAE of the ensemble mean, bias, INCA mean
    for i, (h, t) in enumerate(zip(L, ii.vts(init))):
        if t not in z.files: continue
        o = z[t].astype("f8"); x = fc["TOT_PREC6"].sel(step=np.timedelta64(h, "h")).squeeze(drop=True).transpose("member", ...).values.reshape(M, -1)[:, near].astype("f8"); assert np.isfinite(x).all() and x.min() >= 0
        for j, k in enumerate(reg): e = x[:, k].mean(0) - o[k]; r[i, j] = fair(x[:, k], o[k]).mean(), np.abs(e).mean(), e.mean(), o[k].mean()
    tmp = f.with_name(f".c{os.getpid()}.npz"); np.savez(tmp, r=r, regions=list(z["regions"])); tmp.rename(f); return f.name, time.time() - t0
def single(a):
    import intensity_real as re
    out, t = a; z = np.load(f"{out}/inca_fields.npz"); o = z[t].astype("f8"); near = z["near"]; v = [re.get(n, t, "tp")[near] - o for n in re.Z]; return t, np.array([[[np.abs(e[k]).mean(), np.abs(e[k]).mean(), e[k].mean(), o[k].mean()] for k in z["masks"]] for e in v])
def table(out, n, runs):
    import evalml.crps_cells as cc
    ini = fc.INITS; z = np.load(f"{out}/inca_fields.npz"); T = sorted({t for i in ini for t in ii.vts(i) if t in z.files}); R = list(z["regions"]); D = {}
    for r in runs: D[r.split("/")[0].replace("forecaster-", "")[:16]] = np.stack([np.load(f"{out}/crps_{r.replace('/', '_')}_{i}.npz")["r"] for i in ini])
    with ProcessPoolExecutor(n) as ex: s = dict(ex.map(single, [(out, t) for t in T]))
    nan = np.full((2, len(R), 4), np.nan); a = np.stack([[s.get(t, nan) for t in ii.vts(i)] for i in ini]); D["REA-L"], D["KENDA"] = a[:, :, 0], a[:, :, 1]
    f0 = np.isfinite(next(iter(D.values()))); assert all(np.array_equal(np.isfinite(d), f0) for d in D.values()); names = list(D); w = cc.block_draws(cc.block_ids(ini)); assert f0[..., 0, 0].size - f0[..., 0, 0].sum() == fc.LOST["inca"]; print("init x lead windows", int(f0[..., 0, 0].sum()), "| change against", names[0])
    for j, r in enumerate(R):
        for wn, l in {"+6..30h": slice(0, 5), "+36..72h": slice(5, 12)}.items():
            g = lambda n, k: np.nansum(D[n][:, l, j, k], 1); N = f0[:, l, j, 0].sum(1)
            for k, lab in ((0, "CRPS"), (1, "MAE")):
                b = g(names[0], k); c = lambda n: "{:+.1f} [{:+.1f},{:+.1f}]".format(100 * (g(n, k).sum() / b.sum() - 1), *np.percentile(100 * ((w @ g(n, k)) / (w @ b) - 1), [5, 95])); print(f"{r:<16}{wn:<9}{lab:<5}{names[0]} {b.sum()/N.sum():.4f} mm | " + " | ".join(f"{n} {c(n)}" for n in names[1:]))
            print(f"{r:<16}{wn:<9}mean amount / INCA ({g(names[0], 3).sum()/N.sum():.3f} mm): " + " | ".join(f"{n} {1 + g(n, 2).sum() / g(n, 3).sum():.2f}" for n in names))
if __name__ == "__main__":
    mode, out, n, runs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]; ir.guard(runs); bad = 0; assert mode == "table"
    if mode == "table": table(out, n, runs); sys.exit()
    with ProcessPoolExecutor(n) as ex:
        fut = {ex.submit(one, out, r, i): (r, i) for i in ir.inits(runs[0]) for r in runs if not os.environ.get("ONLY") or i == os.environ["ONLY"]}
        for u in as_completed(fut):
            try: print("ok", *u.result(), flush=True)
            except Exception as e: bad += 1; print("FAILED", fut[u], type(e).__name__, str(e)[:300], flush=True); ex.shutdown(wait=False, cancel_futures=True); break
    print("failed", bad); sys.exit(bool(bad))
