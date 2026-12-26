"""CRPS cells of evalml.crps_cells for one init file (task F1), info only: the 8-cell rule is registered for the 2k milestone alone. From the evalml checkout:
  cells_subset.py --inits FILE --members N CONFIG_REF CONFIG_B REF_RUN B_RUN OUT.json
Same functions, checks, bootstrap and cells as `python -m evalml.crps_cells`; only the init list of both runs is reduced to FILE before loading."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path[:0] = [str(Path(__file__).parent), "src"]
import final_common as fc
import yaml
from evalml import crps_cells as cc, gate

cr, cb, ref, b, out = sys.argv[1:6]
out = Path(out); assert not out.exists(), out
commit = cc.check_commit(gate.evalml_commit())
ids, data = [], []
for cfg, run in ((cr, ref), (cb, b)):
    c = yaml.safe_load(Path(cfg).read_text())
    ident = cc.experiment_identity(c)
    assert set(fc.INITS) <= set(ident["inits"])
    i, d = cc.load_run(Path(c["locations"]["output_root"]), run, {**ident, "inits": list(fc.INITS)})
    assert i["members"] == fc.M
    ids.append(i); data.append(d)
res = cc.table(ids[0], data[0], ids[1], data[1])
lines = cc.report(res).split("\n"); del res["verdict"]
lines[0] = f"{len(res['failed_cells'])} of {res['n_gate_cells']} would fail (info) {res['failed_cells'] or ''}"
res = {"info_only": "the rule is registered for the 2k milestone only", "subset": fc.SUBSET, **res,
       "configs": {k: {"path": str(Path(p).resolve()), "sha256": gate._file_sha(Path(p))} for k, p in (("reference", cr), ("B", cb))}, "evalml": commit}
out.write_text(json.dumps(res, indent=1) + "\n")
print("\n".join(lines)); print(f"wrote {out} sha256 {fc.sha(out)}")
