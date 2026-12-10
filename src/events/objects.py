"""Object-based precipitation verification: rain cells as objects, matched between a
model and the truth (event size vs. detection).

Works on any pair of fields on the same 2-D grid (e.g. a model mapped onto the
CombiPrecip radar grid), so it applies to any model with precipitation output:

1. ``find_objects``: threshold the field, label connected regions (8-connected)
   and drop objects smaller than ``min_size`` cells.
2. ``compare``: for each threshold, two kinds of matching:

   - ``matched`` (lenient): an observed object is detected if any model object
     lies within ``buffer`` cells of it, and vice versa. One large model object
     can "detect" several observed ones.
   - ``pair`` (one to one by overlap, as in S. Abramian's object evaluation):
     pairs are formed in order of decreasing IoU (overlap area / combined area),
     down to ``min_iou`` (default 0.1); no distance criterion. ``pair_iou`` is
     the pair's IoU. A pair needs real overlap AND similar sizes.
   - ``pair_c`` (one to one by centroid distance, as in Ritvanen et al. 2025,
     GMD): Hungarian algorithm on centroid distance, pairs farther apart than
     ``max_dist`` cells dropped; ``pair_dist`` is the distance. Can pair objects
     of very different size.

   - ``cover`` / ``covered`` (by coverage, the default for detection in
     Level 2): ``cover`` is the share of an object's cells covered by objects
     of the other side; ``covered`` = cover >= ``min_cover`` (default 0.5). An
     observed object that is covered is a hit, a model object that is not
     covered a false alarm. Unlike IoU pairs, one large model object can find
     several observed ones, and a small observed object inside a large model
     object counts as found; a large model object over mostly dry truth is
     still a false alarm.

   Pair ids are the same on both sides, -1 for unpaired objects. Unpaired
   observed objects are misses, unpaired model objects false alarms. The pairs
   are needed for the per-pair errors (``pair_errors``).
3. ``summarise``: per size bin, counts of observed and model objects, detection
   rate (POD) and false-alarm ratio (FAR), lenient and one to one.
   ``scores``: one-to-one hits, misses, false alarms, POD, FAR, CSI, BIAS.
   ``pair_errors``: per pair, model vs observed area, peak, mean and total rain,
   with the split ln(total) = ln(area) + ln(mean intensity).

Object size is ``size`` (cells) or ``L`` = sqrt(size) (a length, in grid
spacings; km on a 1 km grid).

Only cells where ``valid`` is True are used (inside the area and covered by the
radar), for model and truth alike, so both are seen through the same window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
DEFAULT_SIZE_BINS = (4, 10, 25, 50, 100, 250, 500, 1000, 2500, np.inf)
# log-spaced bands of L = sqrt(area) on a 1 km grid, from the 4 km2 minimum (2 km)
L_BINS = (2, 4, 8, 16, 32, 64, 128, 256, np.inf)
OBJECT_COLUMNS = ["size", "L", "max", "mean", "total", "cy", "cx"]
FEATURES = ["size", "max", "mean", "total"]
FEATURES_ALL = ["size", "L", "max", "mean", "total"]


def find_objects(
    field: np.ndarray, valid: np.ndarray, threshold: float, min_size: int = 4
) -> tuple[np.ndarray, pd.DataFrame]:
    """Label the objects of ``field >= threshold`` within ``valid``.

    Returns the label array (0 = no object; labels renumbered 1..n after
    dropping small objects) and one row per object: ``size`` (cells),
    ``L`` = sqrt(size), ``max``, ``mean`` and ``total`` (sum over the object's cells, e.g. mm x km2)
    of the field, and the centroid ``cy``, ``cx`` (cells).
    """
    wet = valid & (np.nan_to_num(field, nan=0.0) >= threshold)
    labels, n = ndimage.label(wet, structure=EIGHT_CONNECTED)
    if n == 0:
        return labels, _empty_objects()
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = np.flatnonzero(sizes >= min_size)
    keep = keep[keep > 0]
    relabel = np.zeros(n + 1, dtype=labels.dtype)
    relabel[keep] = np.arange(1, len(keep) + 1)
    labels = relabel[labels]
    if len(keep) == 0:
        return labels, _empty_objects()

    idx = np.arange(1, len(keep) + 1)
    vals = np.where(labels > 0, field, 0.0)
    centroids = np.array(ndimage.center_of_mass(labels > 0, labels, idx)).reshape(-1, 2)
    size = np.bincount(labels.ravel())[1:]
    table = pd.DataFrame(
        {
            "size": size,
            "L": np.sqrt(size),
            "max": ndimage.maximum(vals, labels, idx),
            "mean": ndimage.mean(vals, labels, idx),
            "total": ndimage.sum(vals, labels, idx),
            "cy": centroids[:, 0],
            "cx": centroids[:, 1],
        }
    )
    return labels, table


def _empty_objects() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in OBJECT_COLUMNS})


def matched(labels: np.ndarray, other: np.ndarray, buffer: float) -> np.ndarray:
    """For each object of ``labels``: is any object of ``other`` within ``buffer``
    cells (Euclidean distance between cells)? Overlap counts as distance 0."""
    n = int(labels.max())
    if n == 0:
        return np.zeros(0, dtype=bool)
    if not (other > 0).any():
        return np.zeros(n, dtype=bool)
    near = ndimage.distance_transform_edt(other == 0) <= buffer
    hits = np.bincount(labels[near & (labels > 0)], minlength=n + 1)[1:]
    return hits > 0


def coverage(labels: np.ndarray, other: np.ndarray) -> np.ndarray:
    """For each object of ``labels``: the share of its cells where ``other``
    (a label array or mask of the other side's objects) is set."""
    n = int(labels.max())
    if n == 0:
        return np.zeros(0)
    size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    inside = np.bincount(labels[(other > 0) & (labels > 0)], minlength=n + 1)[1:]
    return inside / size


def pair_objects(
    obs: pd.DataFrame, fcst: pd.DataFrame, max_dist: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one pairing of observed and model objects on centroid distance.

    Minimises the summed distance (Hungarian algorithm) and drops pairs farther
    apart than ``max_dist`` cells. Returns the pair id per observed and per model
    object (-1 = unpaired) and the centroid distance per observed object (NaN
    if unpaired).
    """
    pair_o = np.full(len(obs), -1)
    pair_f = np.full(len(fcst), -1)
    dist_o = np.full(len(obs), np.nan)
    if len(obs) == 0 or len(fcst) == 0:
        return pair_o, pair_f, dist_o
    d = np.hypot(
        obs["cy"].to_numpy()[:, None] - fcst["cy"].to_numpy()[None, :],
        obs["cx"].to_numpy()[:, None] - fcst["cx"].to_numpy()[None, :],
    )
    # pairs beyond max_dist must not be preferred over leaving objects unpaired
    cost = np.where(d <= max_dist, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    ok = d[rows, cols] <= max_dist
    rows, cols = rows[ok], cols[ok]
    pair_o[rows] = np.arange(len(rows))
    pair_f[cols] = np.arange(len(rows))
    dist_o[rows] = d[rows, cols]
    return pair_o, pair_f, dist_o


def pair_iou(
    lab_o: np.ndarray, lab_f: np.ndarray, min_iou: float = 0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one pairing by overlap: candidate pairs are taken in order of
    decreasing IoU = overlap / (area_o + area_f - overlap), each object used at
    most once, down to ``min_iou``.

    ``lab_o``, ``lab_f``: label arrays (0 = none, objects 1..n). Returns the pair
    id per observed and per model object (-1 = unpaired) and the IoU per
    observed object (NaN if unpaired).
    """
    n_o, n_f = int(lab_o.max()), int(lab_f.max())
    pair_o, pair_f = np.full(n_o, -1), np.full(n_f, -1)
    iou_o = np.full(n_o, np.nan)
    both = (lab_o > 0) & (lab_f > 0)
    if not both.any():
        return pair_o, pair_f, iou_o
    size_o = np.bincount(lab_o.ravel(), minlength=n_o + 1)
    size_f = np.bincount(lab_f.ravel(), minlength=n_f + 1)
    code = lab_o[both].astype(np.int64) * (n_f + 1) + lab_f[both]
    codes, inter = np.unique(code, return_counts=True)
    io, jf = codes // (n_f + 1), codes % (n_f + 1)
    iou = inter / (size_o[io] + size_f[jf] - inter)
    k = 0
    for c in np.argsort(-iou, kind="stable"):
        if iou[c] < min_iou:
            break
        i, j = io[c] - 1, jf[c] - 1
        if pair_o[i] < 0 and pair_f[j] < 0:
            pair_o[i], pair_f[j], iou_o[i] = k, k, iou[c]
            k += 1
    return pair_o, pair_f, iou_o


def compare(
    obs: np.ndarray,
    fcst: np.ndarray,
    valid: np.ndarray,
    thresholds: list[float],
    buffer: float = 10.0,
    min_size: int = 4,
    max_dist: float = 20.0,
    min_iou: float = 0.1,
    min_cover: float = 0.5,
) -> pd.DataFrame:
    """Objects of the truth (``role="obs"``) and the model (``role="fcst"``) per
    threshold, each with ``matched``, ``cover`` / ``covered`` (by coverage),
    ``pair`` / ``pair_iou`` (by overlap) and ``pair_c`` / ``pair_dist`` (by
    centroid distance, in cells); see the module docstring. ``pair_iou`` and ``pair_dist`` are set on both sides of a pair."""
    parts = []
    for thr in thresholds:
        lab_o, tab_o = find_objects(obs, valid, thr, min_size)
        lab_f, tab_f = find_objects(fcst, valid, thr, min_size)
        tab_o["matched"] = matched(lab_o, lab_f, buffer)
        tab_f["matched"] = matched(lab_f, lab_o, buffer)
        tab_o["cover"] = coverage(lab_o, lab_f)
        tab_f["cover"] = coverage(lab_f, lab_o)
        tab_o["covered"] = tab_o["cover"] >= min_cover
        tab_f["covered"] = tab_f["cover"] >= min_cover
        for col, val_col, (p_o, p_f, v_o) in (
            ("pair", "pair_iou", pair_iou(lab_o, lab_f, min_iou)),
            ("pair_c", "pair_dist", pair_objects(tab_o, tab_f, max_dist)),
        ):
            tab_o[col], tab_f[col], tab_o[val_col] = p_o, p_f, v_o
            by_pair = dict(zip(p_o[p_o >= 0], v_o[p_o >= 0]))
            tab_f[val_col] = [by_pair.get(p, np.nan) for p in p_f]
        for role, tab in (("obs", tab_o), ("fcst", tab_f)):
            parts.append(tab.assign(role=role, threshold=thr))
    nonempty = [p for p in parts if not p.empty]  # concat warns on empty frames
    return pd.concat(nonempty or parts[:1], ignore_index=True)


def summarise(
    objects: pd.DataFrame,
    by: list[str] | None = None,
    size_bins=DEFAULT_SIZE_BINS,
    size_col: str = "size",
    pair_col: str = "pair",
    hit_col: str = "matched",
) -> pd.DataFrame:
    """Per size bin of ``size_col`` (``size`` or ``L``; and per ``by`` columns,
    e.g. source and threshold), with detection from ``hit_col`` (``matched`` or
    ``covered``) and one-to-one pairs from ``pair_col``:

    - ``n_obs``, ``n_detected``, ``pod`` = n_detected / n_obs
    - ``n_fcst``, ``n_false_alarm``, ``far`` = n_false_alarm / n_fcst
    - the same one to one: ``n_paired_obs``, ``pod_1to1``, ``n_unpaired_fcst``,
      ``far_1to1``

    Observed and model objects are binned by their own size.
    """
    by = list(by or [])
    obj = objects.assign(
        size_bin=pd.cut(objects[size_col], list(size_bins), right=False)
    )
    keys = [*by, "size_bin"]
    obj["paired"] = obj[pair_col] >= 0 if pair_col in obj else False
    o = obj[obj["role"] == "obs"].groupby(keys, observed=False)
    f = obj[obj["role"] == "fcst"].groupby(keys, observed=False)
    out = (
        pd.DataFrame(
            {
                "n_obs": o.size(),
                "n_detected": o[hit_col].sum(),
                "n_paired_obs": o["paired"].sum(),
                "n_fcst": f.size(),
                "n_false_alarm": f.size() - f[hit_col].sum(),
                "n_unpaired_fcst": f.size() - f["paired"].sum(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pod"] = out["n_detected"] / out["n_obs"].replace(0, np.nan)
        out["far"] = out["n_false_alarm"] / out["n_fcst"].replace(0, np.nan)
        out["pod_1to1"] = out["n_paired_obs"] / out["n_obs"].replace(0, np.nan)
        out["far_1to1"] = out["n_unpaired_fcst"] / out["n_fcst"].replace(0, np.nan)
    return out.reset_index()


def scores(
    objects: pd.DataFrame,
    by: list[str] | None = None,
    pair_col: str = "pair",
    hit_col: str | None = None,
) -> pd.DataFrame:
    """Contingency scores over all sizes, per ``by`` group, with the pairs from
    ``pair_col``, or with ``hit_col`` (e.g. ``covered``) if given: then hits are
    the observed objects with ``hit_col`` set and false alarms the model objects
    without it.

    hits (pairs), misses (unpaired observed), false alarms (unpaired model),
    POD = hits / n_obs, FAR = false alarms / n_fcst,
    CSI = hits / (hits + misses + false alarms), BIAS = n_fcst / n_obs.
    """
    by = list(by or [])
    is_obs, is_fcst = objects["role"] == "obs", objects["role"] == "fcst"
    if hit_col is None:
        hit = is_obs & (objects[pair_col] >= 0)
        good_fcst = is_fcst & (objects[pair_col] >= 0)
    else:
        hit = is_obs & objects[hit_col].astype(bool)
        good_fcst = is_fcst & objects[hit_col].astype(bool)
    obj = objects.assign(n_obs=is_obs, n_fcst=is_fcst, hits=hit, good_fcst=good_fcst)
    cols = ["n_obs", "n_fcst", "hits", "good_fcst"]
    out = obj.groupby(by)[cols].sum() if by else obj[cols].sum().to_frame().T
    out = out.astype(int)
    out["misses"] = out["n_obs"] - out["hits"]
    out["false_alarms"] = out["n_fcst"] - out.pop("good_fcst")
    n_obs, n_fcst = out["n_obs"], out["n_fcst"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pod"] = out["hits"] / n_obs.replace(0, np.nan)
        out["far"] = out["false_alarms"] / n_fcst.replace(0, np.nan)
        out["csi"] = out["hits"] / (
            out["hits"] + out["misses"] + out["false_alarms"]
        ).replace(0, np.nan)
        out["bias"] = n_fcst / n_obs.replace(0, np.nan)
    return out.reset_index() if by else out.reset_index(drop=True)


def pair_errors(
    objects: pd.DataFrame, keys: list[str], pair_col: str = "pair"
) -> pd.DataFrame:
    """One row per one-to-one pair (from ``pair_col``): observed and model
    features side by side (``obs_<f>``, ``fcst_<f>`` for f in size, L, max,
    mean, total), their ratio ``ratio_<f>`` = model / observed, the pair's IoU
    and centroid distance where available, and the error split

        dln_rain = ln(total ratio) = dln_area + dln_intensity,
        dln_area = ln(size ratio), dln_intensity = ln(mean ratio)

    (rain = area x mean intensity; 0 = right, ln 2 = twice too large).
    ``keys`` identify one comparison (e.g. init, window_end, source); the
    threshold is added automatically.
    """
    keys = [*keys, "threshold", pair_col]
    paired = objects[objects[pair_col] >= 0]
    o = paired[paired["role"] == "obs"].set_index(keys)
    f = paired[paired["role"] == "fcst"].set_index(keys)
    feats = [c for c in FEATURES_ALL if c in objects]
    extra = [c for c in ("pair_iou", "pair_dist") if c in objects]
    out = (
        o[feats + extra]
        .add_prefix("obs_")
        .join(f[feats].add_prefix("fcst_"), how="inner")
    )
    out = out.rename(columns={f"obs_{c}": c for c in extra})
    with np.errstate(invalid="ignore", divide="ignore"):
        for feat in feats:
            out[f"ratio_{feat}"] = out[f"fcst_{feat}"] / out[f"obs_{feat}"]
        out["dln_area"] = np.log(out["ratio_size"])
        out["dln_intensity"] = np.log(out["ratio_mean"])
        out["dln_rain"] = np.log(out["ratio_total"])
    return out.reset_index()


def obs_ids(objects: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Number the observed systems of each comparison 0, 1, ... in table order
    (-1 for model rows). ``keys`` identify one comparison without the source
    (e.g. init, window_end); the threshold is added. The observed systems are
    the same for every source (same truth field, same labelling), so
    (keys, threshold, obs_id) names one observed system across all sources.
    """
    obs = objects["role"] == "obs"
    ids = pd.Series(-1, index=objects.index, dtype=int)
    group = [*keys, "threshold", "source"]
    ids[obs] = objects[obs].groupby(group, sort=False).cumcount()
    return ids


def member_agreement(
    objects: pd.DataFrame,
    keys: list[str],
    pair_col: str = "pair",
    hit_col: str | None = None,
) -> pd.DataFrame:
    """For every observed system and model, how many of the model's sources
    (ensemble members; the model is the source name before '/') find it: a
    one-to-one partner from ``pair_col``, or ``hit_col`` set (e.g. ``covered``). One row per (keys, threshold, obs_id, model)
    with the system's ``L`` and ``mean`` and ``n_sources``, ``n_hits``,
    ``frac_hits``.
    """
    obs = objects[objects["role"] == "obs"].assign(
        obs_id=obs_ids(objects, keys),
        model=lambda d: d["source"].str.split("/").str[0],
        hit=lambda d: d[hit_col].astype(bool) if hit_col else d[pair_col] >= 0,
    )
    g = obs.groupby([*keys, "threshold", "obs_id", "model"], sort=False)
    out = g.agg(
        L=("L", "first"),
        L_spread=("L", lambda s: s.max() - s.min()),
        mean=("mean", "first"),
        n_sources=("source", "nunique"),
        n_hits=("hit", "sum"),
    ).reset_index()
    if (out["L_spread"] > 1e-9).any():
        raise ValueError("observed systems differ between sources: ids do not line up")
    out["frac_hits"] = out["n_hits"] / out["n_sources"]
    return out.drop(columns="L_spread")


def fit_horizon(lead_h, hits, n, group=None) -> dict:
    """Fit POD(t) = a_g * exp(-t / T) to detection counts at several leads.

    ln POD is linear in the lead with one intercept per ``group`` (e.g. the
    hour of day of the window, which sets how much convection there is) and
    one shared slope -1/T: the e-folding time T (hours) is the *horizon* of S.
    Abramian's scale-aware analysis. Weighted least squares on
    ln p, p = (hits + 0.5) / (n + 1) (keeps 0 and 1), weight n p / (1 - p)
    (inverse variance of ln p of a binomial share); the standard errors are
    scaled up when the scatter exceeds binomial noise.

    Returns dict(T, T_se, slope, slope_se, intercepts {group: a}, n_points).
    T is inf when detection does not decay (slope >= 0).
    """
    t = np.asarray(lead_h, float)
    h = np.asarray(hits, float)
    n = np.asarray(n, float)
    g = np.zeros(len(t), int) if group is None else np.asarray(group)
    keep = n > 0
    t, h, n, g = t[keep], h[keep], n[keep], g[keep]
    levels = list(pd.unique(g))
    nan = dict(
        T=np.nan,
        T_se=np.nan,
        slope=np.nan,
        slope_se=np.nan,
        intercepts={},
        n_points=int(len(t)),
    )
    if len(t) < len(levels) + 2 or len(np.unique(t)) < 2:
        return nan
    p = (h + 0.5) / (n + 1)
    y = np.log(p)
    w = n * p / (1 - p)
    X = np.column_stack([(g == lev).astype(float) for lev in levels] + [t])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    resid = y - X @ coef
    dof = len(t) - X.shape[1]
    scale = max(1.0, float(np.sum(w * resid**2) / dof)) if dof > 0 else 1.0
    cov = np.linalg.inv((X * w[:, None]).T @ X) * scale
    slope, slope_se = coef[-1], float(np.sqrt(cov[-1, -1]))
    T = -1.0 / slope if slope < 0 else np.inf
    return dict(
        T=T,
        T_se=slope_se / slope**2 if slope < 0 else np.nan,
        slope=float(slope),
        slope_se=slope_se,
        intercepts={lev: float(np.exp(c)) for lev, c in zip(levels, coef[:-1])},
        n_points=int(len(t)),
    )


def fit_power_law(L, T, T_se=None) -> dict:
    """Fit T = c * L**alpha in log-log space (weighted by (T / T_se)^2 when the
    standard errors are given; non-finite or non-positive T are skipped).
    Returns dict(alpha, alpha_se, c, n_points)."""
    L, T = np.asarray(L, float), np.asarray(T, float)
    se = np.ones_like(T) * np.nan if T_se is None else np.asarray(T_se, float)
    ok = np.isfinite(T) & (T > 0) & np.isfinite(L) & (L > 0)
    if T_se is not None:
        ok &= np.isfinite(se) & (se > 0)
    L, T, se = L[ok], T[ok], se[ok]
    if len(L) < 2:
        return dict(alpha=np.nan, alpha_se=np.nan, c=np.nan, n_points=int(len(L)))
    w = np.ones_like(T) if T_se is None else (T / se) ** 2
    X = np.column_stack([np.ones_like(L), np.log(L)])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], np.log(T) * sw, rcond=None)
    resid = np.log(T) - X @ coef
    dof = len(L) - 2
    s2 = float(np.sum(w * resid**2) / dof) if dof > 0 else np.nan
    if T_se is not None and np.isfinite(s2):
        s2 = max(1.0, s2)
    cov = np.linalg.inv((X * w[:, None]).T @ X) * s2
    return dict(
        alpha=float(coef[1]),
        alpha_se=float(np.sqrt(cov[1, 1])),
        c=float(np.exp(coef[0])),
        n_points=int(len(L)),
    )
