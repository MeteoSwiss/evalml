"""Pure parts of tools/crps-improve/event_thresholds.py (item 4b)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_p = Path(__file__).resolve().parents[2] / "tools/crps-improve/event_thresholds.py"
_s = importlib.util.spec_from_file_location("event_thresholds", _p)
et = importlib.util.module_from_spec(_s)
_s.loader.exec_module(et)
T = np.array(et.YEAR)


def _x(peaks, base=0.0):
    x = np.full(len(T), base)
    for i, v in peaks.items():
        x[i] = v
    return x


def test_valid_times_are_calendar_2024():
    assert len(T) == 1464 and str(T[0]) == "2024-01-01T00" and str(T[-1]) == "2024-12-31T18"


def test_slots_cover_the_6h_ending_at_t():
    s = et.slots(np.datetime64("2024-03-01T06"))
    assert len(s) == 36 and s[0].isoformat() == "2024-03-01T00:10:00" and s[-1].isoformat() == "2024-03-01T06:00:00"


def test_decluster_gap_below_48h_merges_48h_separates():
    x = _x({0: 5, 7: 9, 15: 6})  # gaps 42 h, 48 h
    runs, cut = et.episodes(T, x, x > 1)
    assert [(r[2], r[3]) for r in runs] == [(T[7], 9.0), (T[15], 6.0)] and cut == runs


def test_gap_is_measured_in_time_not_index():
    keep = np.r_[0:1, 40:60]  # windows missing from the record in between
    runs, _ = et.episodes(T[keep], _x({0: 5, 40: 5})[keep], _x({0: 5, 40: 5})[keep] > 1)
    assert len(runs) == 2


def test_run_longer_than_5_days_splits_at_the_lowest_value():
    x = _x({i: 5.0 for i in range(0, 25)})
    x[10] = 0.5  # 24 x 6 h = 6 days
    runs, cut = et.episodes(T, x, x > 1)
    assert len(runs) == 1 and [(c[0], c[1]) for c in cut] == [(T[0], T[9]), (T[11], T[24])]


def test_row_floor_binds_and_missing_windows_are_left_out():
    x = np.linspace(0, 8, len(T))
    x[-3:] = [30, np.nan, 12]
    r = et.row(T, x, 10.0)
    p = r["p98"]
    assert r["n_missing"] == 1 and p["floor_binds"] and p["threshold"] == 10.0 and p["quantile_value"] < 8
    assert p["n_exceed"] == 2 and p["n_exceed_no_floor"] == 30 and p["n_episodes_48h"] == 1


def test_row_without_floor():
    x = np.arange(len(T), dtype=float)
    r = et.row(T, x, None)
    assert r["p98"]["threshold"] == pytest.approx(np.percentile(x, 98)) and "floor_mm" not in r["p98"]
    assert r["p97"] < r["p98"]["threshold"] < r["p99"]["threshold"] and r["p98"]["n_exceed"] == 30
