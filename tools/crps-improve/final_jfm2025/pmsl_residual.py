"""Station PMSL change B - reference, split into the part a changed T_2M gives through the reduction to sea level and the rest (info). From the evalml checkout:
  pmsl_residual.py --inits FILE --members N STATION_DIR REF_RUN B_RUN
The station part of ../pmsl_reduction.py with the same formula, stations and bootstrap; reads only the extracted station files (T_2M, PMSL), no surface pressure."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent), "src", "tools/crps-improve", "workflow/scripts"]
import final_common as fc
import numpy as np, station_scores as s
from evalml.crps_cells import block_ids, block_draws
out, a, b = sys.argv[1:4]; c = s.stations(); u = c.use_PMSL.values; h = (c.elev + c.dz_model).values[u]; w = block_draws(block_ids(fc.INITS))
def load(r):
    z = [np.load(f"{out}/st_{r.replace('/', '_')}_{i}.npz") for i in fc.INITS]; assert all(x["f_PMSL"].shape[0] == fc.M for x in z)
    return {v: np.stack([x["f_" + v].mean(0)[:, u] for x in z]).astype(float) for v in ("T_2M", "PMSL")}
A, B = load(a), load(b); print("stations", int(u.sum()), "model node height: median", np.median(h).round(), "range", h.min().round(), h.max().round())
ci = lambda x: "{:+6.1f} [{:+.1f},{:+.1f}]".format(x.mean(), *np.percentile(w @ x / w.sum(1), [5, 95])); G, Rd, g = 9.80665, 287.05, .0065
for n, l in {"+6..30h": slice(0, 5), "+36..72h": slice(5, 12)}.items():
    ta, tb, p = A["T_2M"][:, l], B["T_2M"][:, l], A["PMSL"][:, l]; red = lambda T: G * h / (Rd * (T + g * h / 2)); exp = p * (np.exp(red(tb) - red(ta)) - 1)  # same surface pressure, T_2M of B
    o = B["PMSL"][:, l] - p; print(f"{n:<9} dT {(tb - ta).mean():+.2f} K | dPMSL {ci(o.mean((1, 2)))} Pa | from the reduction {ci(exp.mean((1, 2)))} | rest {ci((o - exp).mean((1, 2)))}")
