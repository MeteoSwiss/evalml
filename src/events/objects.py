"""Object-based precipitation verification: rain cells as objects, matched between a
model and the truth (event size vs. detection).

Works on any pair of fields on the same 2-D grid (e.g. a model mapped onto the
CombiPrecip radar grid), so it applies to any model with precipitation output:

1. ``find_objects``: threshold the field, label connected regions (8-connected)
   and drop objects smaller than ``min_size`` cells.
2. ``compare``: for each threshold, every observed object is "matched"
   (detected) if a model object lies within ``buffer`` cells of it; every model
   object is "matched" if an observed object lies within ``buffer`` cells.
   Unmatched model objects are false alarms: cells where none were observed.
3. ``summarise``: per size bin, counts of observed and model objects, the
   detection rate (POD) and the false-alarm ratio (FAR).

Only cells where ``valid`` is True are used (inside the area and covered by the
radar), for model and truth alike, so both are seen through the same window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
DEFAULT_SIZE_BINS = (4, 10, 25, 50, 100, 250, 500, 1000, 2500, np.inf)


def find_objects(
    field: np.ndarray, valid: np.ndarray, threshold: float, min_size: int = 4
) -> tuple[np.ndarray, pd.DataFrame]:
    """Label the objects of ``field >= threshold`` within ``valid``.

    Returns the label array (0 = no object; labels renumbered 1..n after
    dropping small objects) and one row per object: ``size`` (cells),
    ``max`` and ``mean`` of the field, and the centroid ``cy``, ``cx`` (cells).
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
    table = pd.DataFrame(
        {
            "size": np.bincount(labels.ravel())[1:],
            "max": ndimage.maximum(vals, labels, idx),
            "mean": ndimage.mean(vals, labels, idx),
            "cy": centroids[:, 0],
            "cx": centroids[:, 1],
        }
    )
    return labels, table


def _empty_objects() -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series(dtype=float) for c in ["size", "max", "mean", "cy", "cx"]}
    )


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


def compare(
    obs: np.ndarray,
    fcst: np.ndarray,
    valid: np.ndarray,
    thresholds: list[float],
    buffer: float = 10.0,
    min_size: int = 4,
) -> pd.DataFrame:
    """Objects of the truth (``role="obs"``) and the model (``role="fcst"``) per
    threshold, each with ``matched`` (see module docstring)."""
    parts = []
    for thr in thresholds:
        lab_o, tab_o = find_objects(obs, valid, thr, min_size)
        lab_f, tab_f = find_objects(fcst, valid, thr, min_size)
        tab_o["matched"] = matched(lab_o, lab_f, buffer)
        tab_f["matched"] = matched(lab_f, lab_o, buffer)
        for role, tab in (("obs", tab_o), ("fcst", tab_f)):
            parts.append(tab.assign(role=role, threshold=thr))
    nonempty = [p for p in parts if not p.empty]  # concat warns on empty frames
    return pd.concat(nonempty or parts[:1], ignore_index=True)


def summarise(
    objects: pd.DataFrame,
    by: list[str] | None = None,
    size_bins=DEFAULT_SIZE_BINS,
) -> pd.DataFrame:
    """Per size bin (and per ``by`` columns, e.g. source and threshold):

    - ``n_obs``, ``n_detected``, ``pod`` = n_detected / n_obs
    - ``n_fcst``, ``n_false_alarm``, ``far`` = n_false_alarm / n_fcst

    Observed and model objects are binned by their own size.
    """
    by = list(by or [])
    obj = objects.assign(size_bin=pd.cut(objects["size"], list(size_bins), right=False))
    keys = [*by, "size_bin"]
    o = obj[obj["role"] == "obs"].groupby(keys, observed=False)["matched"]
    f = obj[obj["role"] == "fcst"].groupby(keys, observed=False)["matched"]
    out = (
        pd.DataFrame(
            {
                "n_obs": o.size(),
                "n_detected": o.sum(),
                "n_fcst": f.size(),
                "n_false_alarm": f.size() - f.sum(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pod"] = out["n_detected"] / out["n_obs"].replace(0, np.nan)
        out["far"] = out["n_false_alarm"] / out["n_fcst"].replace(0, np.nan)
    return out.reset_index()
