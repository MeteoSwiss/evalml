"""Event catalogue from the CombiPrecip radar: classify 6 h windows as convective or
synoptic precipitation.

Two steps, so thresholds can change without re-reading the radar:

1. ``window_stats`` / ``build_table``: per 6 h window (00-06, 06-12, 12-18,
   18-24 UTC) inside an area (default Switzerland + 50 km), the peak 6 h and 1 h
   rain, the mean rain and the fraction of the area that is wet.
2. ``classify``: label each window from that table.

Rules (see ``classify``):

- convective: a high 6 h peak (``peak6_mm`` >= 30 mm) AND a high hourly peak
  (``peak1_mm`` >= 20 mm/h), whatever the wet area. Such hourly rates are typical
  of convection; the area is no criterion because organised storm systems wet a
  large area too (a first area-based rule labelled the largest summer 2024 storms
  synoptic or nothing).
- synoptic: a large part of the area is wet (``wet_frac`` >= 30 %) and the
  window is not convective: widespread rain from a large-scale system.

Peaks are taken from 3 x 3 km means, not single radar pixels, to damp single-pixel
artefacts (clutter, hail spikes). Radar timestamps mark the END of their hour, so
the window ending at T holds the hours T-5h .. T. Run as a script:

    python -m events.radar_catalogue --start 2024-01-01 --end 2025-04-01 --out table.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

LOG = logging.getLogger(__name__)

RADAR_ZARR = Path(
    "/store_new/mch/msopr/ml/datasets/mch-radar-mlcast-1km-2016-2026-1h-v1.zarr"
)
REGION_ROOT = Path("/store_new/mch/msopr/ml/regions/Prognoseregionen_LV95_20220517")
# switzerland.shp is not readable for every group; its union of the five forecast
# regions covers ~40 000 of 41 285 km2.
SWISS_REGIONS = [
    "mittelland",
    "jura",
    "alpennordhang",
    "innerealpentaeler",
    "alpensuedseite",
]
# LV95 centres of the radar grid (640 x 710, 1 km): x grows east, y shrinks south.
GRID_X0, GRID_Y0, GRID_DX = 2_255_500.0, 1_479_500.0, 1000.0

PEAK_BOX = 3  # km; peaks are maxima of PEAK_BOX x PEAK_BOX means
WET_MM = 5.0  # a cell is "wet" with at least this much rain in 6 h
WINDOW_H = 6


def box_mean(field: np.ndarray, size: int = PEAK_BOX) -> np.ndarray:
    """Mean over ``size`` x ``size`` boxes, ignoring NaN; NaN where fewer than half
    of the box is valid."""
    valid = np.isfinite(field)
    total = uniform_filter(np.where(valid, field, 0.0), size, mode="constant")
    frac = uniform_filter(valid.astype(float), size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(frac >= 0.5, total / frac, np.nan)


def _peak(field: np.ndarray, valid: np.ndarray) -> float:
    vals = box_mean(np.where(valid, field, np.nan))[valid]
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if vals.size else np.nan


def window_stats(hourly: np.ndarray, area: np.ndarray) -> dict:
    """Statistics of one 6 h window.

    hourly: (6, ny, nx) hourly rain in mm, NaN = no data.
    area: (ny, nx) bool, the area to look at.

    A window with an hour that has no data anywhere in the area is incomplete:
    its statistics are NaN, so it is never classified.
    """
    if hourly.shape[0] != WINDOW_H:
        raise ValueError(f"expected {WINDOW_H} hours, got {hourly.shape[0]}")
    in_area = hourly[:, area]
    complete = bool(np.isfinite(in_area).any(axis=1).all())
    rain6 = hourly.sum(axis=0)  # NaN if any hour is NaN at that cell
    valid = area & np.isfinite(rain6)
    out = {"complete": complete, "valid_frac": valid.sum() / area.sum()}
    if not complete or not valid.any():
        return out | dict.fromkeys(
            ["peak6_mm", "peak1_mm", "mean6_mm", "wet_frac"], np.nan
        )
    return out | {
        "peak6_mm": _peak(rain6, valid),
        "peak1_mm": max(_peak(h, valid) for h in hourly),
        "mean6_mm": float(rain6[valid].mean()),
        "wet_frac": float((rain6[valid] >= WET_MM).mean()),
    }


def classify(
    table: pd.DataFrame,
    peak_mm: float = 30.0,
    peak1_mm: float = 20.0,
    large_frac: float = 0.30,
) -> pd.Series:
    """Label windows "convective", "synoptic" or "" (neither, or incomplete)."""
    ok = table["complete"].astype(bool)
    convective = ok & (table["peak6_mm"] >= peak_mm) & (table["peak1_mm"] >= peak1_mm)
    synoptic = ok & ~convective & (table["wet_frac"] >= large_frac)
    labels = pd.Series("", index=table.index)
    labels[synoptic] = "synoptic"
    labels[convective] = "convective"
    return labels


def area_mask(buffer_km: float = 50.0, region_root: Path = REGION_ROOT) -> np.ndarray:
    """Switzerland (union of the forecast regions) plus ``buffer_km`` on the radar grid."""
    import geopandas as gpd
    import shapely

    swiss = shapely.union_all(
        [
            gpd.read_file(region_root / f"{r}.shp").to_crs(2056).union_all()
            for r in SWISS_REGIONS
        ]
    )
    shape = swiss.buffer(buffer_km * 1000)
    x = GRID_X0 + GRID_DX * np.arange(710)
    y = GRID_Y0 - GRID_DX * np.arange(640)
    xx, yy = np.meshgrid(x, y)
    return shapely.contains_xy(shape, xx, yy)


def build_table(
    start: str, end: str, area: np.ndarray, root: Path = RADAR_ZARR
) -> pd.DataFrame:
    """Window statistics for all 6 h windows ending in (start, end]."""
    import zarr

    z = zarr.open(str(root), mode="r")
    var = list(z.attrs["variables"]).index("precipitation_amount")
    dates = z["dates"][:].astype("datetime64[h]")
    ny, nx = z.attrs["field_shape"]
    index = {d: i for i, d in enumerate(dates)}
    missing = {np.datetime64(d, "h") for d in z.attrs.get("missing_dates", [])}

    ends = np.arange(
        np.datetime64(start, "h") + WINDOW_H,
        np.datetime64(end, "h") + 1,
        np.timedelta64(WINDOW_H, "h"),
    )
    rows = []
    block = 20  # windows per read (120 h, ~250 MB)
    for b in range(0, len(ends), block):
        block_ends = ends[b : b + block]
        first = block_ends[0] - (WINDOW_H - 1)
        i0, i1 = index[first], index[block_ends[-1]] + 1
        data = z["data"][i0:i1, var, 0, :].reshape(-1, ny, nx)
        for k, t_end in enumerate(block_ends):
            hours = [t_end - h for h in range(WINDOW_H - 1, -1, -1)]
            hourly = data[k * WINDOW_H : (k + 1) * WINDOW_H].astype(float)
            for j, h in enumerate(hours):
                if h in missing:
                    hourly[j] = np.nan
            rows.append(
                {"window_end": pd.Timestamp(t_end)} | window_stats(hourly, area)
            )
        LOG.info("done up to %s", block_ends[-1])
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--start", required=True, help="first window starts here (UTC)")
    p.add_argument("--end", required=True, help="last window ends here (UTC)")
    p.add_argument(
        "--out", type=Path, required=True, help="CSV with one row per window"
    )
    p.add_argument("--buffer-km", type=float, default=50.0)
    p.add_argument("--root", type=Path, default=RADAR_ZARR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    area = area_mask(args.buffer_km)
    LOG.info("area: %d radar cells", area.sum())
    table = build_table(args.start, args.end, area, args.root)
    table["label"] = classify(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    LOG.info("wrote %s: %s", args.out, table["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
