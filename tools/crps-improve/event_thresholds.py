"""Event thresholds from calendar 2024 only (improve_varda-crps item 4b; board 1015/1018/1022/1025).

    python tools/crps-improve/event_thresholds.py --out ../diag/event_thresholds_2024.json --workers 64

Per region and 6 h valid time (00/06/12/18 UTC, 2024-01-01T00 .. 2024-12-31T18) a spatial statistic gives one series:
  wind    p99 of SP_10M (KENDA-CH1 v1.0, from U_10M/V_10M) over land nodes (lsm >= 0.5) with FIS/g <= 2000 m
          (sensitivity: 1500 m; land and water <= 2000 m, sea-dominated for icon). Summits apart: nodes > 2000 m;
  precip  p95 of the 6 h amount ending at the valid time: INCA (mean of the 36 10-min rates x 6 h, on the INCA grid,
          only with all 36 fields present; sensitivity: one missing field allowed, i.e. sum x 36/35) and KENDA-CH1
          v1.0 TOT_PREC_6H. All cells of the region; land cells only as a sensitivity row.
Land is the checkpoint's own field, lsm of the KENDA ifsnames v1.0 zarr (the LAM input), on the INCA grid the value of
the nearest KENDA node.
The threshold is that series' 2024 p98 (sensitivity p99; p97 as the lowest allowed alternative). Precipitation candidates must also reach
10 mm/6 h. A time is a candidate if series > quantile (and >= floor). Declustering: candidates less than 48 h apart
form one episode; episodes longer than 5 days are split at the lowest value in between (board 434).
National events (board 429/433/1235): the episode peaks of the six Swiss regions (not icon), sorted in time; peaks at
most 24 h after the previous one join the same event. W and P are kept apart.
`--finalise DRAFT.json --out FINAL.json` adds the ruled metadata (board 1268/1274) to a reviewed draft and changes no
number: rows, national events, masks and sources are copied as they are.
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
KENDA_IFS = "/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr"
INCA = "/store_new/mch/msclim/INCA"
SHAPES = "/store_new/mch/msopr/ml/regions/Prognoseregionen_LV95_20220517"
SPEC_REGIONS = ("icon", "alpennordhang", "alpensuedseite")  # the scored regions
EXTRA_REGIONS = ("jura", "mittelland", "voralpen", "innerealpentaeler")  # rest of the 6-region event design (429/433)
REGIONS = SPEC_REGIONS + EXTRA_REGIONS
INCA_ICON = "icon∩INCA-grid"  # the icon box covers the whole INCA grid: another footprint than KENDA's icon
MIN_EVENTS = 30
G = 9.80665
FLOOR_MM = 10.0
Q_MAIN, Q_SENS, Q_MIN = 98, 99, 97
SEP = np.timedelta64(48, "h")
CAP = np.timedelta64(120, "h")
YEAR = [np.datetime64("2024-01-01T00") + np.timedelta64(6 * k, "h") for k in range(366 * 4)]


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


def national(peaks: list[tuple], tol=np.timedelta64(24, "h")) -> list[dict]:
    """peaks: (time, region, value). Merge peaks whose gap to the previous one is <= tol."""
    out = []
    for t, r, v in sorted(peaks, key=lambda p: (p[0], p[1])):
        if out and t - out[-1]["last"] <= tol:
            out[-1]["last"] = t
            out[-1]["regions"].append([r, str(t), round(v, 2)])
        else:
            out.append({"first": t, "last": t, "regions": [[r, str(t), round(v, 2)]]})
    return out


def row(times: np.ndarray, x: np.ndarray, floor: float | None) -> dict:
    """Quantiles, thresholds and 2024 counts of one series (NaN = window missing)."""
    ok = np.isfinite(x)
    v = x[ok]
    q = {k: float(np.percentile(v, k)) for k in (Q_MIN, Q_MAIN, Q_SENS)}
    out = {"n_windows": int(ok.sum()), "n_missing": int((~ok).sum()), "max": float(v.max()),
           "time_of_max": str(times[ok][v.argmax()])}
    for k, role in ((Q_MAIN, "primary"), (Q_SENS, "sensitivity"), (Q_MIN, "alternative (lowest allowed)")):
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
        out.setdefault("by_q", {})[f"p{k}"] = e
    return out


ROLES = {  # sub key: (variable, truth, role, spatial statistic)
    "land2000": ("SP_10M", "KENDA-CH1 v1.0", "primary", "p99 SP_10M, land <= 2000 m"),
    "land1500": ("SP_10M", "KENDA-CH1 v1.0", "sensitivity (1500 m)", "p99 SP_10M, land <= 1500 m"),
    "all2000": ("SP_10M", "KENDA-CH1 v1.0", "sensitivity (land and water)", "p99 SP_10M, all nodes <= 2000 m"),
    "gt2000": ("SP_10M", "KENDA-CH1 v1.0", "summits", "p99 SP_10M, all nodes > 2000 m"),
    "inca": ("TOT_PREC6", "INCA", "primary", "p95 TOT_PREC6"),
    "inca1": ("TOT_PREC6", "INCA", "sensitivity (<= 1 missing field, x 36/35)", "p95 TOT_PREC6"),
    "incaland": ("TOT_PREC6", "INCA", "sensitivity (land cells)", "p95 TOT_PREC6, land"),
    "kenda": ("TOT_PREC6", "KENDA-CH1 v1.0", "secondary", "p95 TOT_PREC6"),
    "kendaland": ("TOT_PREC6", "KENDA-CH1 v1.0", "sensitivity (land cells)", "p95 TOT_PREC6, land")}


def national_counts(rows: list[dict], sub: str) -> dict:
    sel = [r for r in rows if r["key"].split("/")[1] == sub and not r["key"].endswith("/icon")]
    if len(sel) != 6:
        raise ValueError(f"{sub}: {len(sel)} Swiss regions, need 6")
    var, truth, role, _ = ROLES[sub]
    res = {"variable": var, "truth": truth, "role": role, "regions": [r["region"] for r in sel]}
    for q in ("p97", "p98", "p99"):
        ev = national([(np.datetime64(t), r["region"], v) for r in sel for t, v in r["by_q"][q]["episode_peaks"]])
        month = [0] * 12
        for e in ev:
            month[int(str(e["first"])[5:7]) - 1] += 1
        span = [int((e["last"] - e["first"]) / np.timedelta64(1, "h")) for e in ev]
        res[q] = {"n_2024": len(ev), "n_apr_dec_pro_rata": round(len(ev) * 275 / 366, 1), "n_apr_dec_2024": sum(month[3:]),
                  "by_month": month, "max_span_h": max(span, default=0),
                  "events": [{**e, "first": str(e["first"]), "last": str(e["last"])} for e in ev]}
    return res


def choose_quantile(nat: dict, count: str = "n_apr_dec_pro_rata") -> dict:
    """Board 1239/1244: p98 if it gives >= 30 national events, else p97 if >= 30, else p97 with "insufficient"."""
    n98, n97 = nat["p98"][count], nat["p97"][count]
    q = "p98" if n98 >= MIN_EVENTS else "p97"
    ok = nat[q][count] >= MIN_EVENTS
    return {"count": count, "n_p98": n98, "n_p97": n97, "chosen": q,
            "verdict": "enough events" if ok else f"insufficient evidence expected (n = {n97})"}


def summarise(times: np.ndarray, series: dict, n_nodes: dict) -> tuple[list, dict, dict]:
    """rows per series, national events per truth/role, quantile choice per type."""
    rows = []
    for key, x in series.items():
        _, sub, reg = key.split("/")
        if n_nodes[key] == 0:
            continue
        var, truth, role, stat = ROLES[sub]
        if (sub, reg) == ("all2000", "icon"):
            role += ", sea-dominated"
        base = {"key": key, "variable": var, "region": INCA_ICON if reg == "icon" and truth == "INCA" else reg,
                "in_spec": reg in SPEC_REGIONS, "truth": truth, "role": role, "spatial_stat": stat, "n_nodes": n_nodes[key]}
        if reg == "icon" and var == "TOT_PREC6":
            base["note"] = "information only; INCA and KENDA icon rows have different footprints and are never compared"
        rows.append(base | row(times, x, FLOOR_MM if var == "TOT_PREC6" else None))
    nat = {sub: national_counts(rows, sub) for sub in ("land2000", "inca", "inca1", "kenda")}
    rule = {t: {c: choose_quantile(nat[sub], c) for c in ("n_apr_dec_pro_rata", "n_apr_dec_2024")}
            for t, sub in (("W", "land2000"), ("P", "inca"), ("P_secondary_KENDA", "kenda"))}
    return rows, nat, rule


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
    zi = zarr.open(KENDA_IFS, mode="r")
    if not (np.array_equal(zi["latitudes"][:], lat) and np.array_equal(zi["longitudes"][:], lon)):
        raise ValueError("lsm is not on the KENDA v1.0 grid")
    k0 = int(np.flatnonzero(zi["dates"][:].astype("datetime64[h]") == YEAR[1])[0])
    land = zi["data"].oindex[k0, [list(zi.attrs["variables"]).index("lsm")], 0, :][0] >= 0.5
    reg = _region_masks(lat, lon)
    masks = {("land2000", r): m & land & (height <= 2000) for r, m in reg.items()}
    masks |= {("land1500", r): m & land & (height <= 1500) for r, m in reg.items()}
    masks |= {("all2000", r): m & (height <= 2000) for r, m in reg.items()}
    masks |= {("gt2000", r): m & (height > 2000) for r, m in reg.items()}
    return {"z": z, "ix": [v.index(n) for n in ("U_10M", "V_10M", "TOT_PREC_6H")], "index": index, "missing": missing,
            "reg": reg, "masks": masks, "land": land, "lat": lat, "lon": lon, "ix1h": v.index("TOT_PREC_1H")}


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
    for r, k in s["reg"].items():
        out[f"precip/kenda/{r}"] = float(np.percentile(d[2][k], 95)) * 1000
        out[f"precip/kendaland/{r}"] = float(np.percentile(d[2][k & s["land"]], 95)) * 1000
    return out


def kenda_1h_check(t):
    """max |TOT_PREC_6H - sum of the 6 hourly amounts| in mm at t."""
    s = _kenda()
    hours = [t - np.timedelta64(k, "h") for k in range(6)]
    if any(h in s["missing"] or h not in s["index"] for h in hours):
        return None
    tot = sum(s["z"]["data"].oindex[s["index"][h], [s["ix1h"]], 0, :][0] for h in hours)
    return float(np.abs(tot - s["z"]["data"].oindex[s["index"][t], [s["ix"][2]], 0, :][0]).max() * 1000)


def _inca_masks(x, y):
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    xx, yy = np.meshgrid(x, y)
    lon, lat = Transformer.from_crs("EPSG:21781", "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
    s = _kenda()
    c = np.cos(np.deg2rad(46.8))
    dist, near = cKDTree(np.c_[s["lon"] * c, s["lat"]]).query(np.c_[lon * c, lat])
    return {"reg": _region_masks(lat, lon), "land": s["land"][near], "max_distance_km": float(dist.max() * 111.2)}


def inca_window(t):
    """precip/inca/* only with all 36 fields; precip/inca1/* also with exactly one missing or unreadable field."""
    from data_input.inca import INCA_VARIABLES, _read_analysis, analysis_file

    var = INCA_VARIABLES["TOT_PREC"]
    files = [analysis_file(INCA, var, s) for s in slots(t)]
    lost = [f.name for f in files if not f.exists()]
    if len(lost) > 1:
        return {"lost": lost}
    tot = 0.0
    for f in files:
        da = _read_analysis(f, var.prefix) if f.name not in lost else None
        if da is None:
            lost = sorted({*lost, f.name})
            continue
        if da.attrs["units"] != "mm/h":
            raise ValueError(f"{f}: units {da.attrs['units']}")
        tot, x, y = tot + da.values.astype("f8"), da["x"].values, da["y"].values
    if len(lost) > 1:
        return {"lost": lost}
    if "i" not in _W:
        _W["i"] = _inca_masks(x, y)
    m = _W["i"]
    amount = tot.ravel() / (36 - len(lost)) * 6.0
    if not all(np.isfinite(amount[k]).all() for k in m["reg"].values()):
        raise ValueError(f"INCA {t}: non-finite values")
    out = {"lost": lost}
    for r, k in m["reg"].items():
        out[f"precip/inca1/{r}"] = float(np.percentile(amount[k], 95))
        if not lost:
            out[f"precip/inca/{r}"] = out[f"precip/inca1/{r}"]
            out[f"precip/incaland/{r}"] = float(np.percentile(amount[k & m["land"]], 95))
    return out


def _inca_axes():
    from data_input.inca import INCA_VARIABLES, _read_analysis, analysis_file

    da = _read_analysis(analysis_file(INCA, INCA_VARIABLES["TOT_PREC"], datetime(2024, 1, 1)), "RR")
    return da["x"].values, da["y"].values


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# keys that finalise may add or change; everything else must equal the draft
FINAL_KEYS = {"status", "supersedes", "finalised_from", "rulings", "wind_5day_split"}


def split_episodes(draft: dict, series: dict, sub: str, q: str) -> list[dict]:
    """Episodes of the six Swiss regions that the 5-day cap cuts, with the peaks before and after the cut."""
    t = series["times"].astype("datetime64[h]")
    out = []
    for r in draft["rows"]:
        if r["key"].split("/")[1] != sub or r["region"] == "icon":
            continue
        x = series[r["key"].replace("/", "__")]
        runs, cut = episodes(t, x, candidates(x, r["by_q"][q]["quantile_value"], r["by_q"][q].get("floor_mm")))
        for a, b, p, v in runs:
            parts = [c for c in cut if a <= c[0] and c[1] <= b]
            if len(parts) > 1:
                out.append({"region": r["region"], "quantile": q, "first": str(a), "last": str(b),
                            "peak_unsplit": [str(p), round(v, 3)],
                            "peaks_after_split": [[str(c[2]), round(c[3], 3)] for c in parts]})
    return out


def finalise(draft: dict, series: dict, draft_sha: str, commit: str) -> dict:
    w, p = draft["national_events"]["land2000"], draft["national_events"]["inca"]
    n, pro = w["p97"]["n_apr_dec_2024"], w["p97"]["n_apr_dec_pro_rata"]
    final = {**draft,
             "status": "approved for freeze (board 1268/1274); frozen by the board post that cites this file's sha256",
             "supersedes": f"drafts e4d222e2 (board 1232) and {draft_sha[:8]} (board 1263)",
             "finalised_from": {"sha256": draft_sha, "metadata_commit": commit},
             "rulings": {
                 "W": {"quantile": "p97", "label": f"W: p97 (floor); 2024 analogue n = {n} (Apr-Dec actual), {pro} pro-rata -> "
                                                   "borderline, insufficient evidence expected"},
                 "P": {"quantile": "p98", "label": f"P (INCA): p98; 2024 analogue n = {p['p98']['n_apr_dec_2024']} (Apr-Dec "
                                                   f"actual), {p['p98']['n_apr_dec_pro_rata']} pro-rata"},
                 "verdict_label": "from the realised Apr-Dec 2025 national event count: >= 30 -> verdict, < 30 -> "
                                  "insufficient evidence (n = ...); no quantile is lowered after the fact",
                 "precedence": "these rulings replace the pro-rata verdict texts under quantile_choice",
                 "P_mask": "primary P uses all cells of the region; the land-only P rows are information only"},
             "wind_5day_split": split_episodes(draft, series, "land2000", "p97")}
    changed = {k for k in final if k not in draft or final[k] != draft[k]}
    if changed - FINAL_KEYS or set(draft) - set(final):
        raise ValueError(f"finalise touched {changed - FINAL_KEYS}")
    return final


def _mask_sha(m):
    return hashlib.sha256(np.packbits(m.astype(bool)).tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="only every N-th window (timing test; no output file)")
    ap.add_argument("--finalise", type=Path, default=None, metavar="DRAFT", help="add the ruled metadata to a draft")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"REFUSED: {a.out} exists", file=sys.stderr)
        return 3
    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()  # noqa: E731
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    if a.limit is None and (dirty or not commit):
        print("REFUSED: commit first, the file records the code commit", file=sys.stderr)
        return 3
    if a.finalise:
        draft = json.loads(a.finalise.read_text())
        npz = draft["series_file"]
        if _sha(npz["path"]) != npz["sha256"]:
            raise ValueError(f"{npz['path']} is not the draft's series file")
        rec = finalise(draft, dict(np.load(npz["path"])), _sha(a.finalise), commit)
        a.out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {a.out.resolve()} sha256 {_sha(a.out)} metadata commit {commit}")
        return 0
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

    x0, y0 = _inca_axes()
    im = _inca_masks(x0, y0)
    n_nodes = {f"wind/{m}/{r}": int(k.sum()) for (m, r), k in s["masks"].items()}
    for r in REGIONS:
        n_nodes |= {f"precip/kenda/{r}": int(s["reg"][r].sum()), f"precip/kendaland/{r}": int((s["reg"][r] & s["land"]).sum()),
                    f"precip/inca/{r}": int(im["reg"][r].sum()), f"precip/inca1/{r}": int(im["reg"][r].sum()),
                    f"precip/incaland/{r}": int((im["reg"][r] & im["land"]).sum())}
    rows, nat, rule = summarise(arr, series, n_nodes)

    bad = [(str(t), r) for t, r in zip(times, inca) if r["lost"]]
    by_month = {}
    for t, _ in bad:
        by_month[t[:7]] = by_month.get(t[:7], 0) + 1
    npz = a.out.with_suffix(".series.npz")
    np.savez_compressed(npz, times=arr, **{k.replace("/", "__"): v for k, v in series.items()})
    chk = [c for c in chk if c is not None]
    rec = {
        "status": "DRAFT: for review, not frozen", "supersedes": "draft e4d222e2 (board 1232)", "definition": __doc__, "code_commit": commit, "code_dirty": dirty,
        "script_sha256": _sha(__file__), "valid_times": [str(times[0]), str(times[-1])],
        "quantile_method": "numpy percentile (linear)", "exceedance": "series > quantile, and >= floor_mm for TOT_PREC6",
        "sources": {"kenda": {"path": KENDA, "uuid": s["z"].attrs["uuid"]}, "lsm": KENDA_IFS, "inca": INCA, "regions": SHAPES,
                    "shp_sha256": {r: _sha(f"{SHAPES}/{r}.shp") for r in REGIONS if r != "icon"}},
        "kenda_missing": sorted(str(t) for t in times if t in s["missing"]),
        "kenda_6h_vs_sum_1h_mm": {"windows_checked": len(chk), "max_abs_diff": max(chk)},
        "inca_windows": {"complete": len(times) - len(bad), "dropped": len(bad), "dropped_by_month": by_month,
                         "dropped_missing_1_field": sum(len(r["lost"]) == 1 for _, r in bad),
                         "list": {t: len(r["lost"]) for t, r in bad}},
        "land_mask": {"field": "lsm >= 0.5", "source": KENDA_IFS,
                      "kenda_sha256": _mask_sha(s["land"]), "kenda_n_land": int(s["land"].sum()), "kenda_n": int(s["land"].size),
                      "inca_sha256": _mask_sha(im["land"]), "inca_n_land": int(im["land"].sum()), "inca_n": int(im["land"].size),
                      "inca_regrid": "nearest KENDA node", "inca_max_distance_km": im["max_distance_km"],
                      "sha256_of": "numpy.packbits of the mask in grid order (INCA: y, x as stored)"},
        "rules": {
            "inca_completeness": "a window counts only with all 36 fields; in the test period the same rule drops the "
                                 "window for the truth and for both models alike",
            "count": f">= {MIN_EVENTS} national declustered events per type and verdict set (432 #4, 1239/1244)",
            "quantile": "p98 if the Apr-Dec pro-rata count is >= 30, else p97 if >= 30, else p97 and insufficient "
                        "evidence expected; never below p97; the 10 mm floor stays",
            "bootstrap": {"event-conditioned scores (peak ratio, hits, misses)": "cluster bootstrap over declustered national events",
                          "all-init threshold scores (twCRPS, Brier, frequency bias, > 10/20 mm)": "7-day block bootstrap"}},
        "quantile_choice": rule, "national_events": nat, "series_file": {"path": str(npz.resolve()), "sha256": _sha(npz)}, "rows": rows}
    a.out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {a.out.resolve()} sha256 {_sha(a.out)} commit {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
