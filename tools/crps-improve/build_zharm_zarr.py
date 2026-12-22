"""Build a sparse 'z-harmonised' overlay of the KENDA-CH1 ifsnames zarr for inference tests.

Every array, attribute and data chunk of the source zarr is reused unchanged (symlinks), except the
data chunks of the requested times, which are rewritten with below-ground geopotential harmonised
by the shared team function /scratch/mch/cosuna/varda-crps-improve/ops/vci_harmonise.py
(harmonise_z_fields: for every pressure level with sp < p, z_p := z_surf + 98.0665 m^2 s^-2, the
REA-L-CH1 convention). Same shape, chunking, compressor, dates and variables as the source, so
anemoi-datasets/-inference open it exactly like the original; only the listed times differ.
Data chunks are one time step each (chunks (1, nvar, 1, ngrid)), so a time is one file.

usage: build_zharm_zarr.py <dest.zarr> <time> [<time> ...]   (times as 2025-02-10T00)
"""
import json, os, sys
from pathlib import Path
import numpy as np, zarr

sys.path.insert(0, "/scratch/mch/cosuna/varda-crps-improve/ops")
import vci_harmonise as H  # noqa: E402  (team-shared rule; read-only use)

SRC = Path("/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr")
dst = Path(sys.argv[1]); times = sys.argv[2:]
src = zarr.open(str(SRC), mode="r")
assert src["data"].chunks[0] == 1 and src["data"].chunks[1:] == src["data"].shape[1:], src["data"].chunks
dates = src["dates"][:].astype("datetime64[s]")
tidx = {t: int(np.where(dates == np.datetime64(t))[0][0]) for t in times}
targets = {f"{i}.0.0.0" for i in tidx.values()}

dst.mkdir(parents=True, exist_ok=False)
for entry in SRC.iterdir():                      # everything but data/: symlink as is
    if entry.name != "data":
        (dst / entry.name).symlink_to(entry)
(dst / "data").mkdir()
for meta in (".zarray", ".zattrs"):
    if (SRC / "data" / meta).exists():
        (dst / "data" / meta).write_bytes((SRC / "data" / meta).read_bytes())
n = 0
for f in os.scandir(SRC / "data"):
    if not f.name.startswith(".") and f.name not in targets:
        os.symlink(f.path, dst / "data" / f.name); n += 1
print(f"symlinked {n} unchanged chunks; rewriting {len(targets)}")

out = zarr.open_array(str(dst / "data"), mode="r+")
variables = list(src.attrs["variables"])
report = {}
for t, i in tidx.items():
    p = dst / "data" / f"{i}.0.0.0"
    assert not p.exists() and not p.is_symlink(), p        # never write through a symlink
    x = src["data"][i]                                     # (var, 1, grid), raw values
    fields = {v: x[k, 0] for k, v in enumerate(variables)}
    new = H.harmonise_z_fields(fields)
    y = np.stack([new[v] for v in variables])[:, None, :].astype(x.dtype)
    out[i] = y
    report[t] = {v: int((y[k] != x[k]).sum()) for k, v in enumerate(variables) if (y[k] != x[k]).any()}
    assert set(report[t]) <= {f"z_{lev}" for lev in H.LEVELS_HPA}, report[t]
    print(t, "changed points per variable:", report[t], flush=True)
(dst / "HARMONISED.json").write_text(json.dumps(dict(source=str(SRC), function="ops/vci_harmonise.py:harmonise_z_fields",
    Z_OFFSET=H.Z_OFFSET, levels=list(H.LEVELS_HPA), times=times, changed_points=report), indent=1))
