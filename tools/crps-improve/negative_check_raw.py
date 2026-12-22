"""Negative check: in the evalml-built venv WITH the vci-anemoi-inference plugin installed (entry
points only, nothing registered by hand), a plain `test` input config must not harmonise:
the input is the stock TestInput, no [vci-zharm] line is logged, and every z_<level> equals the raw
KENDA zarr. Also shows that `test-zharm` is resolvable via the entry point in that venv."""
import copy, datetime as dt, io, logging, yaml
import numpy as np, zarr
buf = io.StringIO(); logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(buf)])
from anemoi.inference.inputs import input_registry
from anemoi.inference.inputs.dataset import TestInput
from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner
BASE = "/scratch/mch/cosuna/varda-crps-improve/eval"
RD = f"{BASE}/output/data/runs/forecaster-stormy-plateau-0953/364c/202502100000"
c = yaml.safe_load(open(f"{RD}/config_001.yaml"))
c.update(device="cpu", output="none", patch_metadata=f"{RD}/" + c["patch_metadata"], date="2025-03-03 12:00")
c.pop("post_processors", None)
print("input config:", c["input"])
cls = input_registry.lookup("test-zharm")
print("entry point resolves test-zharm ->", f"{cls.__module__}.{cls.__qualname__}")
r = create_runner(RunConfiguration.load(c)); inp = r.prognostics_inputs[list(r.prognostics_inputs)[0]]
print("prognostics input class:", f"{type(inp).__module__}.{type(inp).__qualname__}", "is stock TestInput:", type(inp) is TestInput)
st = inp.create_input_state(date=dt.datetime(2025, 3, 3, 12))
K = zarr.open("/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr", mode="r")
kv = list(K.attrs["variables"]); kd = K["dates"][:].astype("datetime64[s]")
n_lam = int(inp.ds.grids[0]); ok = True
for s, t in enumerate([np.datetime64("2025-03-03T06"), np.datetime64("2025-03-03T12")]):
    row = K["data"][int(np.where(kd == t)[0][0]), :, 0, :]
    for v, a in st["fields"].items():
        if v.startswith("z_") and v[2:].isdigit():
            ok &= bool(np.array_equal(a[s, :n_lam], row[kv.index(v)]))
print("all z_<level> on LAM equal the RAW KENDA zarr (both steps):", ok)
print("[vci-zharm] lines logged:", sum("[vci-zharm]" in l for l in buf.getvalue().splitlines()))
