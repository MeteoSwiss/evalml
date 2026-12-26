"""Mean error or spread? Ensemble-mean RMSE/MAE and spread of two runs, region icon, from the per-init verif files.
usage: crps_split.py REF_RUN B_RUN   (run from the evalml checkout)"""
import sys, glob, numpy as np, xarray as xr
sys.dont_write_bytecode = True; sys.path.insert(0, "src")
from evalml.crps_cells import block_ids, block_draws
ref, b = sys.argv[1:3]
W = {"+6..30h": range(6, 31, 6), "+36..72h": range(36, 73, 6)}
SC = ("MSE", "MAE", "BIAS", "ENS_VAR", "MEMBER_MSE")
def load(run):
    out = {}
    fs = sorted(glob.glob(f"output/data/runs/{run}/2*/verif_*.nc")); assert len(fs) == 33
    for f in fs:
        with xr.open_dataset(f) as d:
            d = d.sel(source=run, region="icon").squeeze(drop=True); h = (d.step.values / np.timedelta64(1, "h")).astype(int)
            for v in ("SP_10M", "TOT_PREC6", "T_2M", "PMSL"):
                for s in SC:
                    for n, l in W.items(): out.setdefault((v, n, s), []).append(d[f"{v}.{s}"].values[np.isin(h, list(l))].mean())
    return {k: np.array(x) for k, x in out.items()}
R, B = load(ref), load(b)
w = block_draws(block_ids([f.split("/")[-2] for f in sorted(glob.glob(f"output/data/runs/{ref}/2*/verif_*.nc"))]))
print("change B vs ref; CI: paired 7-day block bootstrap as in crps_cells, 90 %")
for v in ("SP_10M", "TOT_PREC6", "T_2M", "PMSL"):
    for n in W:
        g = lambda s: (R[v, n, s], B[v, n, s])
        (r, x), (ra, xa), (rv, xv), (rb, xb), (rm, xm) = g("MSE"), g("MAE"), g("ENS_VAR"), g("BIAS"), g("MEMBER_MSE")
        q = np.percentile(100 * (np.sqrt((w @ x) / (w @ r)) - 1), [5, 95]); qa = np.percentile(100 * ((w @ xa) / (w @ ra) - 1), [5, 95])
        print(f"{v:<10}{n:<9} RMSE mean {r.mean()**.5:9.4g} -> {x.mean()**.5:9.4g} {100*((x.mean()/r.mean())**.5-1):+6.1f}% [{q[0]:+.1f},{q[1]:+.1f}] | MAE mean {100*(xa.mean()/ra.mean()-1):+6.1f}% [{qa[0]:+.1f},{qa[1]:+.1f}] | spread {rv.mean()**.5:8.4g} -> {xv.mean()**.5:8.4g} ({(xv.mean()/rv.mean())**.5:.2f}x) | member RMSE {100*((xm.mean()/rm.mean())**.5-1):+.1f}%")
