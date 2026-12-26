"""Sensitivity of the 24 CRPS cells to the block length (task F1), info only. From the evalml checkout:
  cells_blocks.py --inits FILE --members N CONFIG REF_RUN B_RUN CELLS.json
The means come from the same loader, bootstrap draws and cell() as evalml.crps_cells; only the block ids change. The 7-day intervals must reproduce
CELLS.json exactly, otherwise it stops; then the 14-day intervals are printed beside them (blocks counted from 2025-01-01)."""
import json, sys
from datetime import datetime
from pathlib import Path
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent), "src"]
import final_common as fc
import numpy as np, yaml
from evalml import crps_cells as cc

cfg, ref, b, cells = sys.argv[1:5]
old = json.load(open(cells)); assert old["reference"]["inits"] == old["B"]["inits"] == fc.INITS and (old["reference"]["run"], old["B"]["run"]) == (ref, b)
c = yaml.safe_load(Path(cfg).read_text()); ident = {**cc.experiment_identity(c), "inits": list(fc.INITS)}
(ri, r), (bi, x) = (cc.load_run(Path(c["locations"]["output_root"]), run, ident) for run in (ref, b)); assert ri["members"] == bi["members"] == fc.M
def blocks(days): return np.array([(datetime.strptime(i, "%Y%m%d%H%M") - cc.BLOCK_ORIGIN).days // days for i in fc.INITS])
assert np.array_equal(blocks(7), cc.block_ids(fc.INITS)); W = {d: cc.block_draws(blocks(d)) for d in (7, 14)}
print("blocks", {d: len(set(blocks(d).tolist())) for d in W}, "| change B vs reference in %, 90 % CI")
for o in old["cells"]:
    sel = [cc.LEADS.index(h) for h in cc.WINDOWS[o["window"]]]
    n = {d: cc.cell(r[o["region"]][o["var"]]["CRPS"][:, sel], x[o["region"]][o["var"]]["CRPS"][:, sel], w) for d, w in W.items()}
    assert n[7]["change_pct"] == n[14]["change_pct"] == o["change_pct"] and n[7]["ci90_pct"] == o["ci90_pct"], o
    (a, e), (f, g) = n[7]["ci90_pct"], n[14]["ci90_pct"]
    print(f"{o['region']:<15}{o['var']:<11}{o['window']:<10}{o['change_pct']:>+8.2f}  7-day [{a:+.2f}, {e:+.2f}]  14-day [{f:+.2f}, {g:+.2f}]  width x{(g - f) / (e - a):.2f}")
