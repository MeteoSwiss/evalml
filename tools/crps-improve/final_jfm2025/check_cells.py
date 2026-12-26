"""Separate recomputation of the CRPS cells and mean T_2M/PMSL biases, straight from the per-init verif files.
usage: check_cells.py --inits FILE --members N REF_RUN B_RUN   (run from the evalml checkout)"""
import sys, glob, numpy as np, xarray as xr, pandas as pd
import final_common as fc
ref, b = sys.argv[1:3]
def load(run, v, reg):
    out = {}
    for f in fc.keep(sorted(glob.glob(f"output/data/runs/{run}/2*/verif_*.nc")), lambda f: f.split("/")[-2]):
        with xr.open_dataset(f) as d:
            a = d[v].sel(source=run, region=reg).squeeze(drop=True)
            h = (a.step.values / np.timedelta64(1, "h")).astype(int)
            out[f.split("/")[-2]] = dict(zip(h, a.values))
    return pd.DataFrame(out).T.sort_index()
W = {"+6..30h": range(6, 31, 6), "+36..72h": range(36, 73, 6)}
rng = np.random.default_rng(1)
for v in ("SP_10M", "TOT_PREC6", "T_2M", "PMSL"):
    R, B = load(ref, f"{v}.CRPS", "icon"), load(b, f"{v}.CRPS", "icon")
    assert list(R.index) == list(B.index) and list(R.index) == fc.INITS
    t = pd.to_datetime(R.index, format="%Y%m%d%H%M"); g = ((t - pd.Timestamp("2025-01-01")).days // 7).values
    for n, l in W.items():
        r, x = R[list(l)].mean(axis=1).values, B[list(l)].mean(axis=1).values
        assert np.isfinite(r).all() and np.isfinite(x).all()
        ids = np.unique(g); S = np.array([[r[g == i].sum(), x[g == i].sum()] for i in ids])
        k = rng.integers(0, len(ids), (20000, len(ids))); s = S[k].sum(axis=1)
        lo, hi = np.percentile(100 * (s[:, 1] / s[:, 0] - 1), [5, 95])
        print(f"{v:<10}{n:<9} {100*(x.mean()/r.mean()-1):+7.2f} [{lo:+.2f}, {hi:+.2f}]  inits better {int((x<r).sum())}/{len(fc.INITS)}")
for v in ("T_2M", "PMSL"):
    for reg in ("icon", "alpennordhang", "alpensuedseite"):
        R, B = load(ref, f"{v}.BIAS", reg), load(b, f"{v}.BIAS", reg)
        print(f"bias {v:<5} {reg:<15}", "  ".join(f"{n}: ref {R[list(l)].values.mean():+.3f} B {B[list(l)].values.mean():+.3f}" for n, l in W.items()))
