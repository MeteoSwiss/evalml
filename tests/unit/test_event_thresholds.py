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
    p = r["by_q"]["p98"]
    assert r["n_missing"] == 1 and p["floor_binds"] and p["threshold"] == 10.0 and p["quantile_value"] < 8
    assert p["n_exceed"] == 2 and p["n_exceed_no_floor"] == 30 and p["n_episodes_48h"] == 1


def test_row_without_floor():
    x = np.arange(len(T), dtype=float)
    r = et.row(T, x, None)["by_q"]
    assert r["p98"]["threshold"] == pytest.approx(np.percentile(x, 98)) and "floor_mm" not in r["p98"]
    assert r["p97"]["threshold"] < r["p98"]["threshold"] < r["p99"]["threshold"] and r["p98"]["n_exceed"] == 30


def test_national_merges_peaks_up_to_24h_apart():
    t = lambda h: T[0] + np.timedelta64(h, "h")  # noqa: E731
    ev = et.national([(t(54), "voralpen", 3.0), (t(0), "jura", 1.0), (t(24), "mittelland", 2.0), (t(24), "jura", 2.5)])
    assert [(e["first"], e["last"], [r[0] for r in e["regions"]]) for e in ev] == \
        [(t(0), t(24), ["jura", "jura", "mittelland"]), (t(54), t(54), ["voralpen"])]


def _inca(monkeypatch, tmp_path, lost):
    """inca_window on a 2-cell grid with a constant rate of 6 mm/h; `lost` fields absent."""
    import data_input.inca as inca
    import xarray as xr

    def path(root, var, t):
        f = tmp_path / f"RR_{t:%Y%m%d%H%M}.nc"
        if t not in lost:
            f.touch()
        return f

    da = xr.DataArray(np.full((1, 2), 6.0), dims=("y", "x"), coords={"y": [0.0], "x": [0.0, 1.0]}, attrs={"units": "mm/h"})
    monkeypatch.setattr(inca, "analysis_file", path)
    monkeypatch.setattr(inca, "_read_analysis", lambda f, prefix: da)
    monkeypatch.setattr(et, "_region_masks", lambda lat, lon: {"jura": np.array([True, True])})
    monkeypatch.setattr(et, "_kenda", lambda: {"lat": np.array([42.0]), "lon": np.array([4.0]), "land": np.array([True])})
    monkeypatch.setattr(et, "_W", {})
    return et.inca_window(np.datetime64("2024-03-01T06"))


def test_inca_window_strict_and_one_missing_field(monkeypatch, tmp_path):
    s = et.slots(np.datetime64("2024-03-01T06"))
    full = _inca(monkeypatch, tmp_path, [])
    assert full["precip/inca/jura"] == pytest.approx(36.0) and full["precip/inca1/jura"] == pytest.approx(36.0)
    (tmp_path / "b").mkdir()
    one = _inca(monkeypatch, tmp_path / "b", s[3:4])
    assert "precip/inca/jura" not in one and one["precip/inca1/jura"] == pytest.approx(36.0) and len(one["lost"]) == 1
    (tmp_path / "c").mkdir()
    two = _inca(monkeypatch, tmp_path / "c", s[3:5])
    assert set(two) == {"lost"} and len(two["lost"]) == 2


def test_summarise_end_to_end_on_synthetic_series():
    g = np.random.default_rng(0)
    keys = [f"{'wind' if v[0] == 'SP_10M' else 'precip'}/{sub}/{r}" for sub, v in et.ROLES.items() for r in et.REGIONS]
    series = {k: g.gamma(1.0, 5.0, len(T)) for k in keys}
    series["precip/inca/jura"][5] = np.nan
    n = {k: 10 for k in keys} | {"wind/gt2000/jura": 0}
    rows, nat, rule = et.summarise(T, series, n)
    by = {r["key"]: r for r in rows}
    assert len(rows) == len(keys) - 1 and by["precip/inca/jura"]["n_missing"] == 1
    assert by["precip/inca/icon"]["region"] == "icon∩INCA-grid" and by["precip/kenda/icon"]["region"] == "icon"
    assert "sea-dominated" in by["wind/all2000/icon"]["role"] and "floor_mm" not in by["wind/land2000/icon"]["by_q"]["p98"]
    assert "icon" not in " ".join(nat["inca"]["regions"]) and nat["inca"]["p97"]["n_2024"] == sum(nat["inca"]["p97"]["by_month"])
    assert set(rule) == {"W", "P", "P_secondary_KENDA"}


@pytest.mark.parametrize("n98,n97,q,ok", [(30, 40, "p98", True), (29.9, 30, "p97", True), (20, 29, "p97", False)])
def test_quantile_choice(n98, n97, q, ok):
    c = et.choose_quantile({"p98": {"n": n98}, "p97": {"n": n97}}, "n")
    assert c["chosen"] == q and (c["verdict"] == "enough events") is ok


def _draft():
    x = np.zeros(len(T))
    x[0:25] = 5.0  # 6 days in a row, lowest in the middle
    x[10] = 4.0
    x[3], x[20] = 7.0, 6.0
    series = {f"wind/land2000/{r}": (x if r == "jura" else np.random.default_rng(1).random(len(T))) for r in et.REGIONS}
    series |= {f"precip/{s}/{r}": np.random.default_rng(2).random(len(T)) * 30 for s in ("inca", "inca1", "kenda") for r in et.REGIONS}
    rows, nat, rule = et.summarise(T, series, {k: 5 for k in series})
    for r in rows:
        if r["key"] == "wind/land2000/jura":
            r["by_q"]["p97"]["quantile_value"] = 1.0
    d = {"status": "DRAFT", "supersedes": "x", "rows": rows, "national_events": nat, "quantile_choice": rule}
    return d, {"times": T, **{k.replace("/", "__"): v for k, v in series.items()}}


def test_finalise_changes_metadata_only_and_lists_the_split():
    import copy

    d, series = _draft()
    before = copy.deepcopy(d)
    f = et.finalise(d, series, "a" * 64, "c" * 40)
    assert d == before and {k for k in f if k not in d or f[k] != d[k]} == et.FINAL_KEYS
    assert f["rows"] == d["rows"] and f["national_events"] == d["national_events"]
    (e,) = f["wind_5day_split"]
    assert e["region"] == "jura" and [p[0] for p in e["peaks_after_split"]] == [str(T[3]), str(T[20])]
    assert "p97" in f["rulings"]["W"]["label"] and "all cells" in f["rulings"]["P_mask"]


def test_no_code_reads_quantile_choice():
    """Its W text ("enough events", pro-rata) is superseded: labels come from `rulings` plus the realised count
    (board 1268/1280). Only the script that writes the key may name it."""
    root = _p.parents[2]
    files = [f for d in ("src", "workflow", "tools", "resources") for f in (root / d).rglob("*")
             if f.suffix in {".py", ".smk", ".sh", ".js", ".jinja2", ".ipynb", ".yaml"}]
    assert _p in files and len(files) > 50
    assert [str(f.relative_to(root)) for f in files
            if f != _p and "quantile_choice" in f.read_text(errors="ignore")] == []
