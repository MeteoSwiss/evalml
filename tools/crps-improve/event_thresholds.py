"""Event thresholds from calendar 2024 only (improve_varda-crps item 4b; board 1015/1018/1022/1025).

    python tools/crps-improve/event_thresholds.py --out ../diag/event_thresholds_2024.json --workers 64

Per region and 6 h valid time (00/06/12/18 UTC, 2024-01-01T00 .. 2024-12-31T18) a spatial statistic gives one series:
  wind    p99 of SP_10M (KENDA-CH1 v1.0, from U_10M/V_10M) over nodes with FIS/g <= 2000 m (sensitivity 1500 m);
          summits apart: nodes > 2000 m, and the nearest node of each named summit station;
  precip  p95 of the 6 h amount ending at the valid time: INCA (mean of the 36 10-min rates x 6 h, on the INCA grid,
          only with all 36 fields present) and KENDA-CH1 v1.0 TOT_PREC_6H.
The threshold is that series' 2024 p98 (sensitivity p99; never below p97). Precipitation candidates must also reach
10 mm/6 h. A time is a candidate if series > quantile (and >= floor). Declustering: candidates less than 48 h apart
form one episode; episodes longer than 5 days are split at the lowest value in between (board 434).
Times are matched by timestamp, never by index; nothing after 2024 is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

KENDA = "/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-v1.0.zarr"
INCA = "/store_new/mch/msclim/INCA"
SHAPES = "/store_new/mch/msopr/ml/regions/Prognoseregionen_LV95_20220517"
SPEC_REGIONS = ("icon", "alpennordhang", "alpensuedseite")  # the scored regions
EXTRA_REGIONS = ("jura", "mittelland", "voralpen", "innerealpentaeler")  # rest of the 6-region event design (429/433)
REGIONS = SPEC_REGIONS + EXTRA_REGIONS
G = 9.80665
FLOOR_MM = 10.0
Q_MAIN, Q_SENS, Q_MIN = 98, 99, 97
SEP = np.timedelta64(48, "h")
CAP = np.timedelta64(120, "h")
YEAR = [np.datetime64("2024-01-01T00") + np.timedelta64(6 * k, "h") for k in range(366 * 4)]
# name: (lat, lon, station height m); approximate coordinates, only used to pick the nearest node
SUMMITS = {"Saentis": (47.249, 9.343, 2501), "Jungfraujoch": (46.547, 7.985, 3571), "Guetsch": (46.653, 8.616, 2286),
           "Pilatus": (46.979, 8.252, 2105), "Gornergrat": (45.984, 7.786, 3129),
           "Weissfluhjoch": (46.833, 9.806, 2691), "Corvatsch": (46.418, 9.821, 3294), "Moleson": (46.546, 7.018, 1974)}


# --- pure functions (unit tested) ----------------------------------------------------------------------------------
def slots(t: np.datetime64) -> list[datetime]:
    """The 36 10-min stamps in (t - 6 h, t]; a rate stamped s holds for (s - 10 min, s] (data_input.inca)."""
    end = t.astype("datetime64[s]").item()
    return [end - timedelta(minutes=10 * k) for k in range(35, -1, -1)]


def candidates(x: np.ndarray, q: float, floor: float | None) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        c = x > q
        return c if floor is None else c & (x >= floor)


def episodes(times: np.ndarray, x: np.ndarray, cand: np.ndarray, sep=SEP, cap=CAP) -> tuple[list, list]:
    """(runs, split): lists of (first, last, peak time, peak value). runs: gaps < sep merged. split: runs longer than
    cap cut at the lowest value strictly between first and last candidate, repeatedly."""
    idx = np.flatnonzero(cand)
    runs, cur = [], []
    for i in idx:
        if cur and times[i] - times[cur[-1]] >= sep:
            runs.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        runs.append(cur)

    def split(r):
        if times[r[-1]] - times[r[0]] <= cap:
            return [r]
        inner = np.arange(r[0] + 1, r[-1])
        low = inner[np.nanargmin(x[inner])]
        left, right = [i for i in r if i < low], [i for i in r if i > low]
        return split(left) + split(right)

    def rec(r):
        p = max(r, key=lambda i: x[i])
        return times[r[0]], times[r[-1]], times[p], float(x[p])

    return [rec(r) for r in runs], [rec(s) for r in runs for s in split(r)]


def row(times: np.ndarray, x: np.ndarray, floor: float | None) -> dict:
    """Quantiles, thresholds and 2024 counts of one series (NaN = window missing)."""
    ok = np.isfinite(x)
    v = x[ok]
    q = {k: float(np.percentile(v, k)) for k in (Q_MIN, Q_MAIN, Q_SENS)}
    out = {"n_windows": int(ok.sum()), "n_missing": int((~ok).sum()), "p97": q[Q_MIN], "max": float(v.max()),
           "time_of_max": str(times[ok][v.argmax()])}
    for k, role in ((Q_MAIN, "primary"), (Q_SENS, "sensitivity")):
        thr = q[k] if floor is None else max(q[k], floor)
        if thr < q[Q_MIN]:
            raise ValueError(f"threshold {thr} below p{Q_MIN}")
        e = {"temporal_q": f"p{k}", "role": role, "quantile_value": q[k], "threshold": thr}
        for name, fl in (("", floor),) + ((("_no_floor", None),) if floor is not None else ()):
            c = candidates(x, q[k], fl)
            runs, cut = episodes(times, x, c)
            e.update({f"n_exceed{name}": int(c.sum()), f"n_episodes_48h{name}": len(runs),
                      f"n_episodes_48h_cap5d{name}": len(cut)})
            if not name:
                e["episode_peaks"] = [[str(p), round(pv, 3)] for _, _, p, pv in cut]
        if floor is not None:
            e.update({"floor_mm": floor, "floor_binds": bool(q[k] < floor)})
        out[f"p{k}"] = e
    return out


# --- readers (one window per call, run in worker processes) --------------------------------------------------------
_W: dict = {}


def _region_masks(lat, lon):
    import xarray as xr

    from evalml.config import PREDEFINED_REGIONS
    from verification import ShapefileSpatialAggregationMasks

    specs = [{"type": "bbox", "name": r, "bbox": PREDEFINED_REGIONS[r]} if r in PREDEFINED_REGIONS
             else {"type": "shp", "name": r, "path": f"{SHAPES}/{r}.shp"} for r in REGIONS]
    m = ShapefileSpatialAggregationMasks(regions=specs).get_masks(
        lat=xr.DataArray(lat, dims="v"), lon=xr.DataArray(lon, dims="v"))
    return {r: m.sel(region=r).values.astype(bool) for r in REGIONS}


def _kenda_setup():
    import zarr

    z = zarr.open(KENDA, mode="r")
    v = list(z.attrs["variables"])
    dates = z["dates"][:].astype("datetime64[h]")
    missing = {np.datetime64(d, "h") for d in z.attrs["missing_dates"]}
    lat, lon = z["latitudes"][:], z["longitudes"][:]
    index = {d: i for i, d in enumerate(dates)}
    height = z["data"].oindex[index[YEAR[1]], [v.index("FIS")], 0, :][0] / G
    reg = _region_masks(lat, lon)
    masks = {("le2000", r): m & (height <= 2000) for r, m in reg.items()}
    masks |= {("le1500", r): m & (height <= 1500) for r, m in reg.items()}
    masks |= {("gt2000", r): m & (height > 2000) for r, m in reg.items()}
    st = {}
    for n, (la, lo, h) in SUMMITS.items():
        d2 = (lat - la) ** 2 + ((lon - lo) * np.cos(np.deg2rad(la))) ** 2
        k = int(np.argmin(d2))
        st[n] = {"node": k, "distance_km": float(np.sqrt(d2[k]) * 111.2), "node_height_m": float(height[k]), "station_height_m": h}
    return {"z": z, "ix": [v.index(n) for n in ("U_10M", "V_10M", "TOT_PREC_6H")], "index": index, "missing": missing,
            "reg": reg, "masks": masks, "stations": st, "ix1h": v.index("TOT_PREC_1H")}


def _kenda():
    if "k" not in _W:
        _W["k"] = _kenda_setup()
    return _W["k"]


def kenda_window(t):
    s = _kenda()
    if t in s["missing"]:
        return None
    d = s["z"]["data"].oindex[s["index"][t], s["ix"], 0, :]
    if not np.isfinite(d).all():
        raise ValueError(f"KENDA {t}: non-finite values at a date not listed as missing")
    sp = np.hypot(d[0], d[1])
    out = {f"wind/{m}/{r}": float(np.percentile(sp[k], 99)) if k.any() else np.nan for (m, r), k in s["masks"].items()}
    out |= {f"wind/station/{n}": float(sp[i["node"]]) for n, i in s["stations"].items()}
    return out | {f"precip/kenda/{r}": float(np.percentile(d[2][k], 95)) * 1000 for r, k in s["reg"].items()}


def kenda_1h_check(t):
    """max |TOT_PREC_6H - sum of the 6 hourly amounts| in mm at t."""
    s = _kenda()
    hours = [t - np.timedelta64(k, "h") for k in range(6)]
    if any(h in s["missing"] or h not in s["index"] for h in hours):
        return None
    tot = sum(s["z"]["data"].oindex[s["index"][h], [s["ix1h"]], 0, :][0] for h in hours)
    return float(np.abs(tot - s["z"]["data"].oindex[s["index"][t], [s["ix"][2]], 0, :][0]).max() * 1000)


def inca_window(t):
    """Only complete windows: all 36 fields present, readable and finite in the regions."""
    from data_input.inca import INCA_VARIABLES, _read_analysis, analysis_file

    var = INCA_VARIABLES["TOT_PREC"]
    files = [analysis_file(INCA, var, s) for s in slots(t)]
    absent = sum(not f.exists() for f in files)
    if absent:
        return {"n_absent": absent}
    tot = 0.0
    for f in files:
        da = _read_analysis(f, var.prefix)
        if da is None:
            return {"n_absent": 0, "unreadable": str(f)}
        if da.attrs["units"] != "mm/h":
            raise ValueError(f"{f}: units {da.attrs['units']}")
        tot = tot + da.values.astype("f8") / 6.0
    if "i" not in _W:
        from pyproj import Transformer

        x, y = np.meshgrid(da["x"].values, da["y"].values)
        lon, lat = Transformer.from_crs("EPSG:21781", "EPSG:4326", always_xy=True).transform(x.ravel(), y.ravel())
        _W["i"] = _region_masks(lat, lon)
    f = tot.ravel()
    if not all(np.isfinite(f[k]).all() for k in _W["i"].values()):
        return {"n_absent": 0, "unreadable": f"NaN in window {t}"}
    return {f"precip/inca/{r}": float(np.percentile(f[k], 95)) for r, k in _W["i"].items()} | \
        {"n_nodes": {r: int(k.sum()) for r, k in _W["i"].items()}}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="only every N-th window (timing test; no output file)")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"REFUSED: {a.out} exists", file=sys.stderr)
        return 3
    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()  # noqa: E731
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    if a.limit is None and (dirty or not commit):
        print("REFUSED: commit first, the file records the code commit", file=sys.stderr)
        return 3
    times = YEAR[:: a.limit or 1]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fi = [ex.submit(inca_window, t) for t in times]
        fk = [ex.submit(kenda_window, t) for t in times]
        fc = [ex.submit(kenda_1h_check, t) for t in times[1::30]]
        inca, kenda, chk = [f.result() for f in fi], [f.result() for f in fk], [f.result() for f in fc]
    print(f"read {len(times)} windows in {time.time() - t0:.0f} s", flush=True)
    s = _kenda_setup()
    arr = np.array(times)
    series = {}
    for res in (kenda, inca):
        keys = sorted({k for r in res if r for k in r if "/" in k})
        for k in keys:
            series[k] = np.array([(r or {}).get(k, np.nan) for r in res], dtype="f8")
    if a.limit:
        print({k: round(float(np.nanmax(v)), 2) for k, v in series.items()}, [c for c in chk if c is not None])
        return 0

    rows = []
    for k, x in series.items():
        kind, sub, reg = k.split("/")
        base = {"variable": "SP_10M" if kind == "wind" else "TOT_PREC6", "region": reg,
                "in_spec": reg in SPEC_REGIONS or sub == "station"}
        if kind == "wind":
            n = 1 if sub == "station" else int(s["masks"][(sub, reg)].sum())
            if n == 0:
                continue
            base |= {"truth": "KENDA-CH1 v1.0", "n_nodes": n,
                     "role": {"le2000": "primary", "le1500": "sensitivity (1500 m)", "gt2000": "summits",
                              "station": "summit station node"}[sub],
                     "spatial_stat": {"le2000": "p99 SP_10M non-summit (<= 2000 m)", "le1500": "p99 SP_10M non-summit (<= 1500 m)",
                                      "gt2000": "p99 SP_10M summits (> 2000 m)", "station": "SP_10M at nearest node"}[sub]}
            floor = None
        else:
            n = int(s["reg"][reg].sum()) if sub == "kenda" else next(r["n_nodes"][reg] for r in inca if "n_nodes" in r)
            base |= {"truth": "KENDA-CH1 v1.0" if sub == "kenda" else "INCA", "n_nodes": n,
                     "role": "secondary" if sub == "kenda" else "primary", "spatial_stat": "p95 TOT_PREC6"}
            floor = FLOOR_MM
        rows.append(base | row(arr, x, floor))

    bad = [(str(t), r) for t, r in zip(times, inca) if "n_nodes" not in r]
    by_month = {}
    for t, _ in bad:
        by_month[t[:7]] = by_month.get(t[:7], 0) + 1
    npz = a.out.with_suffix(".series.npz")
    np.savez_compressed(npz, times=arr, **{k.replace("/", "__"): v for k, v in series.items()})
    chk = [c for c in chk if c is not None]
    rec = {
        "status": "DRAFT: for review, not frozen", "definition": __doc__, "code_commit": commit, "code_dirty": dirty,
        "script_sha256": _sha(__file__), "valid_times": [str(times[0]), str(times[-1])],
        "quantile_method": "numpy percentile (linear)", "exceedance": "series > quantile, and >= floor_mm for TOT_PREC6",
        "sources": {"kenda": {"path": KENDA, "uuid": s["z"].attrs["uuid"]}, "inca": INCA, "regions": SHAPES,
                    "shp_sha256": {r: _sha(f"{SHAPES}/{r}.shp") for r in REGIONS if r != "icon"}},
        "kenda_missing": sorted(str(t) for t in times if t in s["missing"]),
        "kenda_6h_vs_sum_1h_mm": {"windows_checked": len(chk), "max_abs_diff": max(chk)},
        "inca_windows": {"complete": len(times) - len(bad), "dropped": len(bad), "dropped_by_month": by_month,
                         "dropped_unreadable_or_nan": [r["unreadable"] for _, r in bad if "unreadable" in r],
                         "dropped_missing_1_slot": sum(r["n_absent"] == 1 for _, r in bad), "list": [t for t, _ in bad]},
        "summit_stations": s["stations"], "series_file": {"path": str(npz.resolve()), "sha256": _sha(npz)}, "rows": rows}
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {a.out.resolve()} sha256 {_sha(a.out)} commit {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
