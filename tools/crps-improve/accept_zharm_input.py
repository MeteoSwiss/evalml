"""Acceptance test for the `test-zharm` anemoi-inference input (task 5 item 4).

For each of the 10 task-5 inits: build the prognostic input state with the real anemoi-inference
runner (stormy-plateau checkpoint, the KENDA-ICs run config, device cpu, no forecast) twice:
plain `test` input (raw KENDA) and `test-zharm` input. Then
  - every z_<level> on the LAM points must equal the overlay zarr (eval/data/kenda-ich1-zharm-task5.zarr)
    bit for bit, both input steps;
  - every other field must equal the plain `test` state bit for bit (incl. global points);
  - z_<level> on global points must equal the plain state.
Run inside the inference venv (anemoi-inference 0.11.1) with the plugin's src on PYTHONPATH; the
plugin is registered by hand here (the entry point is exercised by the real evalml run)."""
import copy, datetime as dt, logging, sys, yaml
import numpy as np, zarr
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
from anemoi.inference.inputs import input_registry
from vci_anemoi_inference.inputs import TestZHarmInput
input_registry.register("test-zharm", TestZHarmInput)
from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner

BASE = "/scratch/mch/cosuna/varda-crps-improve/eval"
cfg0 = yaml.safe_load(open(f"{BASE}/output/data/runs/forecaster-stormy-plateau-0953/364c/202502100000/config_001.yaml"))
OPS = "/scratch/mch/cosuna/varda-crps-improve/ops/vci_harmonise.py"
O = zarr.open(f"{BASE}/data/kenda-ich1-zharm-task5.zarr", mode="r")
ov, od = list(O.attrs["variables"]), O["dates"][:].astype("datetime64[s]")
INITS = ["2025-01-03T00", "2025-01-11T12", "2025-01-20T00", "2025-01-28T12", "2025-02-06T00",
         "2025-02-14T12", "2025-02-23T00", "2025-03-03T12", "2025-03-12T00", "2025-03-20T12"]

def runner_for(input_cfg, date):
    c = copy.deepcopy(cfg0)
    c["input"] = input_cfg; c["date"] = date; c["device"] = "cpu"
    c["patch_metadata"] = f"{BASE}/output/data/runs/forecaster-stormy-plateau-0953/364c/202502100000/" + c["patch_metadata"]
    for k in ("output", "post_processors"): c.pop(k, None)
    c["output"] = "none"
    return create_runner(RunConfiguration.load(c))

worst = {}; other_ok = True; glob_ok = True; nlog = 0
for init in INITS:
    date = init.replace("T", " ") + ":00"
    st = {}
    for key, icfg in (("raw", {"test": {"use_original_paths": True}}),
                      ("zharm", {"test-zharm": {"use_original_paths": True, "vci_harmonise_path": OPS, "expect_sha256": "1b40bfe70e67aecc73fd662ab66260510f063e4861dcb3a79055cab53a589908"}})):
        r = runner_for(icfg, date)
        ds = list(r.prognostics_inputs)[0]
        inp = r.prognostics_inputs[ds]
        st[key] = inp.create_input_state(date=dt.datetime.fromisoformat(date))
        if key == "zharm":
            assert inp.n_states_harmonised == 1, inp.n_states_harmonised
            n_lam = int(inp.ds.grids[0])
    fr, fz = st["raw"]["fields"], st["zharm"]["fields"]
    assert set(fr) == set(fz)
    t1 = np.datetime64(init); steps = [t1 - np.timedelta64(6, "h"), t1]
    for v in fz:
        if v.startswith("z_") and v[2:].isdigit():
            for s, t in enumerate(steps):
                ref = O["data"][int(np.where(od == t)[0][0]), ov.index(v), 0, :]
                d = float(np.max(np.abs(fz[v][s, :n_lam].astype("f8") - ref.astype("f8"))))
                same = bool(np.array_equal(fz[v][s, :n_lam], ref))
                worst[v] = max(worst.get(v, 0.0), d) if same or d else worst.get(v, 0.0)
                if not same: worst[v] = max(worst.get(v, 0.0), d if d else float("inf"))
            glob_ok &= bool(np.array_equal(fz[v][:, n_lam:], fr[v][:, n_lam:]))
        else:
            other_ok &= bool(np.array_equal(fz[v], fr[v]))
    print(f"{init}: checked {sum(1 for v in fz if v.startswith('z_'))} z levels x 2 steps, n_lam={n_lam}, grid={fz['sp'].shape}", flush=True)
print("RESULT max|state - overlay| per z level (LAM, 10 inits x 2 steps):", {k: worst.get(k, 0.0) for k in sorted(worst, key=lambda s: int(s[2:]))})
print("RESULT all other fields identical to plain `test` input:", other_ok, "; z on global points unchanged:", glob_ok)
