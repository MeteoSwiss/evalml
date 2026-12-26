"""One read of the forecast and KENDA files for all four info extractions of a checkpoint (board 1820, lever 1). From the evalml checkout:
  extras_extract.py extract STATION_DIR INTENSITY_DIR WORKERS RUN      (ONLY=init[,init..] for some inits)
  extras_extract.py compare NEW_STATION_DIR NEW_INTENSITY_DIR OLD_STATION_DIR OLD_INTENSITY_DIR RUN     every array against the stored one; ONLY as above; 4 files per init or it fails
The reviewed functions one() of station_scores, intensity_rows, intensity_inca and intensity_crps are called unchanged; only the two file loaders they
import are replaced, by a selection from fields loaded once. INTENSITY_DIR must hold inca_fields.npz."""
import sys, os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent)]
import numpy as np
import station_scores as ss, intensity_rows as ir, intensity_inca as ii, intensity_crps as ic   # station_scores sets ECCODES_DEFINITION_PATH
P = ["T_2M", "SP_10M", "TOT_PREC6", "PMSL"]
def files(sd, idr, run, init): r = run.replace("/", "_"); return [Path(sd) / f"st_{r}_{init}.npz", Path(idr) / f"{r}_{init}.npz", Path(idr) / f"inca_{r}_{init}.npz", Path(idr) / f"crps_{r}_{init}.npz"]
def one(sd, idr, run, init):
    import dask, verification_metrics as vm, data_input as di
    dask.config.set(scheduler="threads", num_workers=5); t0 = time.time(); steps = [0] + ir.LEADS; real_f, real_t = vm.load_ensemble_forecast, di.load_truth_data; held = {}; asked = {"f": 0, "t": 0}; read = {"f": 0, "t": 0}
    todo = sum(not f.exists() for f in files(sd, idr, run, init))
    if not todo: return init, "all four files exist"
    def fc(root, rt, st, par, m):
        assert list(st) == steps and set(par) <= set(P) and m == ir.MEMBERS, (st, par, m); k = ("f", str(root), rt); asked["f"] += 1
        if k not in held: read["f"] += 1; held[k] = real_f(root, rt, steps, P, m).load()
        return held[k][list(par)].copy(deep=True)
    def tr(root, rt, st, par):
        assert list(st) == steps and set(par) <= set(P), (st, par); k = ("t", str(root), rt); asked["t"] += 1
        if k not in held: read["t"] += 1; held[k] = real_t(root, rt, steps, P).load()
        return held[k][list(par)].copy(deep=True)
    vm.load_ensemble_forecast, di.load_truth_data = fc, tr
    try: ss.one(sd, run, init); ir.one(idr, run, init); ii.one(idr, run, init); ic.one(idr, run, init)
    finally: vm.load_ensemble_forecast, di.load_truth_data = real_f, real_t
    assert len(held) == 2 and read == {"f": 1, "t": 1} and asked == {"f": todo, "t": todo}, (len(held), read, asked, todo)  # every function used the shared read
    assert all(f.exists() for f in files(sd, idr, run, init)); return init, round(time.time() - t0, 1), f"real reads {read}, requests {asked}"
def compare(ns, ni, os_, oi, run):
    bad = n = 0; only = [i for i in os.environ.get("ONLY", "").split(",") if i]; I = [i for i in ir.inits(run) if not only or i in only]; assert I and set(only) <= set(I), "unknown init"
    for init in I:
        for a, b in zip(files(ns, ni, run, init), files(os_, oi, run, init)):
            if not a.exists() or not b.exists(): print("MISSING", a if not a.exists() else b); continue
            x, y = np.load(a), np.load(b); assert sorted(x.files) == sorted(y.files), a.name; n += 1; d = 0.0
            for k in x.files:
                assert x[k].shape == y[k].shape and x[k].dtype == y[k].dtype, (a.name, k); same = np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"); bad += not same
                if x[k].dtype.kind == "f": d = max(d, float(np.nanmax(np.abs(x[k].astype("f8") - y[k])))); 
                if not same: print("DIFFERENT", a.name, k)
            print(f"{a.name}: {len(x.files)} arrays, max |d| = {d}")
    print("files", n, "expected", 4 * len(I), "arrays that differ", bad); sys.exit(bool(bad or n != 4 * len(I)))
if __name__ == "__main__":
    if sys.argv[1] == "compare": compare(*sys.argv[2:7])
    sd, idr, n, run = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]; ir.guard([run]); ss.stations(); assert (Path(idr) / "inca_fields.npz").exists(); only = [i for i in os.environ.get("ONLY", "").split(",") if i]; todo = [i for i in ir.inits(run) if not only or i in only]; bad = 0
    with ProcessPoolExecutor(n) as ex:
        fut = {ex.submit(one, sd, idr, run, i): i for i in todo}
        for u in as_completed(fut):
            try: print("ok", *u.result(), flush=True)
            except Exception as e: bad += 1; print("FAILED", fut[u], type(e).__name__, str(e)[:300], flush=True); ex.shutdown(wait=False, cancel_futures=True); break
    print("inits", len(todo), "failed", bad); sys.exit(bool(bad))
