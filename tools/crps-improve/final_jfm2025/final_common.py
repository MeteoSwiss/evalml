"""Shared by the table scripts of this folder (final JFM 2025, task F1). Each takes  --inits FILE --members N  besides its own arguments and stops at
start-up unless: FILE is the final list b2dddb15 or its even-k / odd-k subset; every run has exactly N members at those inits (and, for N = 20, exactly
the 65 inits); the windows missing from the observation files are exactly those of the exclusion file 98f49f53. Run from the evalml checkout."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

LIST, LIST_SHA = "../lists/final_jfm2025_inits.txt", "b2dddb154cccbc4f5ad47666e0c5ede96d7b126a2ce71006f5375562bc7474b6"
EXCL, EXCL_SHA = "../diag/final_jfm2025_excluded_windows.json", "98f49f53e8aaf9bac1b5efa63eb047385eb848f37c20b71baaf9cea49da54c9a"
LEADS = range(6, 73, 6)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp(t): return t.replace("-", "").replace("T", "").replace(":", "")  # 2025-01-02T06:00 -> 202501020600
def read(p): return [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]


_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--inits", required=True)
_p.add_argument("--members", type=int, required=True)
_a, _rest = _p.parse_known_args(sys.argv[1:])
sys.argv[1:] = _rest
M = _a.members

# inits
assert sha(LIST) == LIST_SHA
_all = read(LIST)
assert len(_all) == len(set(_all)) == 65 and _all == sorted(_all)
_k = [(np.datetime64(t, "h") - np.datetime64("2025-01-01T00", "h")).astype(int) / 30 for t in _all]
assert all(k == int(k) for k in _k)
SUBSETS = {"all 65 inits": _all,
           "33 milestone inits (even k)": [t for t, k in zip(_all, _k) if k % 2 == 0],
           "32 new inits (odd k)": [t for t, k in zip(_all, _k) if k % 2 == 1]}
assert [len(s) for s in SUBSETS.values()] == [65, 33, 32]
_iso = read(_a.inits)
_n = [n for n, s in SUBSETS.items() if s == _iso]
assert len(_n) == 1, f"{_a.inits} is neither the final list nor one of its two subsets"
SUBSET, INITS = _n[0], [stamp(t) for t in _iso]

# observation windows: missing in the files (absent or NaN) == listed in the exclusion file
assert sha(EXCL) == EXCL_SHA
_x = json.load(open(EXCL))
for _f, _s in _x["inputs"].items(): assert sha("../" + _f) == _s, _f
_vt = {(t, h): str(np.datetime64(t, "h") + np.timedelta64(h, "h")) for t in _all for h in LEADS}
assert len(_vt) == _x["n_windows"] == 780
_st = pd.to_datetime(pd.read_csv("../stations/jfm2025_meteoschweiz/obs_selected.csv.gz", usecols=["termin"]).termin.unique().astype(str), format="%Y%m%d%H%M%S")
_ev = np.load("../diag/intensity/inca.npz")
_have = {"station": {str(np.datetime64(t, "h")) for t in _st},
         "inca": set(np.load("../diag/intensity/inca_fields.npz").files),
         "inca_events": {t for t, q in zip(_ev["times"].tolist(), _ev["p95"]) if np.isfinite(q).all()}}
EXCLUDED = {}
for _name, _h in _have.items():
    _want = {(t, h) for t, _, h in _x["station_excluded" if _name == "station" else "inca_excluded"]}
    _got = {k for k, v in _vt.items() if v not in _h}
    assert _got == _want, (_name, sorted(_got ^ _want))
    EXCLUDED[_name] = {(stamp(t), h) for t, h in _want if t in _iso}
LOST = {n: len(e) for n, e in EXCLUDED.items()}

# runs
RUNS = [a for a in sys.argv[1:] if a.startswith("forecaster-")]
assert len(RUNS) >= 2
for _r in RUNS:
    _d = Path("output/data/runs") / _r
    _i = sorted(p.name for p in _d.glob("2*") if (p / "ic_label.json").exists())
    assert set(INITS) <= set(_i) and (M != 20 or _i == [stamp(t) for t in _all]), (_r, len(_i))
    for _t in INITS: assert sum(p.is_dir() for p in (_d / _t / "grib").iterdir()) == M, (_r, _t)


def keep(files, init):
    """Of files, those of INITS: exactly one per init, in order. init(f) gives the init of a file."""
    out = [f for f in files if init(f) in INITS]
    assert [init(f) for f in out] == INITS, (len(out), len(INITS))
    return out


print(f"# {Path(sys.argv[0]).name} | {SUBSET} x {M} members | windows left out of {len(INITS) * len(LEADS)}: KENDA rows 0, "
      f"station rows {LOST['station']}, INCA rows {LOST['inca']}, INCA event rows {LOST['inca_events']}", flush=True)
