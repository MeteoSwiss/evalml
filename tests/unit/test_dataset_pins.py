"""Unit tests for evalml.dataset_pins (tiny synthetic zarrs; no real datasets)."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest
import yaml
import zarr

from evalml.dataset_pins import (
    PinError,
    check_covers,
    check_experiment,
    check_pin,
    content_sha256,
    fingerprint,
    load_pins,
    read_dates,
)


def make_zarr(path, start="2025-01-01T00", hours=48, step=1, drop=(), uuid="u-1", variables=("sp", "z")):
    dates = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(hours, "h"),
                      np.timedelta64(step, "h")).astype("datetime64[s]")
    dates = np.array([d for d in dates if str(d)[:13] not in drop])
    g = zarr.open_group(str(path), mode="w")
    g.create_dataset("dates", data=dates.astype("datetime64[s]"))
    attrs = {"uuid": uuid, "variables": list(variables), "frequency": f"{step}h",
             "missing_dates": [f"{d}:00:00" for d in drop]}
    (path / ".zattrs").write_text(json.dumps(attrs))
    return path


def pins_file(tmp_path, entries):
    p = tmp_path / "pins.yaml"
    p.write_text(yaml.safe_dump({"datasets": entries}))
    return load_pins(p)


def pin_of(path, name="ds"):
    fp = fingerprint(path)
    fp.pop("path")
    return {name: fp}


def test_fingerprint_fields(tmp_path):
    z = make_zarr(tmp_path / "a.zarr", drop=("2025-01-01T05",))
    fp = fingerprint(z)
    assert fp["realpath"] == str(z) and fp["uuid"] == "u-1" and fp["n_variables"] == 2
    assert fp["first_date"] == "2025-01-01T00:00:00" and fp["last_date"] == "2025-01-02T23:00:00"
    assert fp["n_dates"] == 47 and len(fp["zattrs_sha256"]) == 64 and fp["missing_dates"]


def test_pin_matches(tmp_path):
    z = make_zarr(tmp_path / "a.zarr")
    pins = pins_file(tmp_path, pin_of(z))
    assert check_pin(fingerprint(z), pins)["name"] == "ds"


def test_changed_zattrs_or_extended_dates_fail(tmp_path):
    z = make_zarr(tmp_path / "a.zarr")
    pins = pins_file(tmp_path, pin_of(z))
    make_zarr(z, hours=72)  # dataset extended in place
    with pytest.raises(PinError, match="differs from its pin.*last_date"):
        check_pin(fingerprint(z), pins)


def test_unpinned_dataset_fails(tmp_path):
    z = make_zarr(tmp_path / "a.zarr")
    other = make_zarr(tmp_path / "b.zarr")
    pins = pins_file(tmp_path, pin_of(other))
    with pytest.raises(PinError, match="not pinned"):
        check_pin(fingerprint(z), pins)


def test_alias_reference_fails(tmp_path):
    z = make_zarr(tmp_path / "a.zarr")
    link = tmp_path / "alias.zarr"
    link.symlink_to(z)
    pins = pins_file(tmp_path, pin_of(z))
    with pytest.raises(PinError, match="alias"):
        check_pin(fingerprint(link), pins)


def test_coverage_is_by_timestamp_not_span(tmp_path):
    z = make_zarr(tmp_path / "a.zarr", drop=("2025-01-01T06",))
    d = read_dates(z)
    check_covers(d, [datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 12)], "x")
    with pytest.raises(PinError, match="1 needed timestamps not in the dataset"):
        check_covers(d, [datetime(2025, 1, 1, 6)], "x")  # inside the span, dropped from the axis
    with pytest.raises(PinError):
        check_covers(d, [datetime(2025, 1, 3, 0)], "x")  # past the end


def test_pin_file_requires_all_fields(tmp_path):
    p = tmp_path / "pins.yaml"
    p.write_text(yaml.safe_dump({"datasets": {"x": {"realpath": "/a", "uuid": "u"}}}))
    with pytest.raises(PinError, match="lacks"):
        load_pins(p)


def _experiment(tmp_path, regional, global_, steps="0/12/6"):
    res = tmp_path / "resources"
    (res / "metadata").mkdir(parents=True)
    patch = {"config": {"dataloader": {"test": {"datasets": {"data": {"dataset_config": {"dataset": {
        "cutout": [{"dataset": str(regional)}, {"dataset": str(global_)}]}}}}}}}}
    (res / "metadata" / "p.yaml").write_text(yaml.safe_dump(patch))
    inf = tmp_path / "inf.yaml"
    inf.write_text(yaml.safe_dump({"input": {"test": {}}, "patch_metadata": "resources/p.yaml"}))
    return {"r1": {"config": str(inf), "steps": steps, "expected_ic": "kenda-raw"}}, res


def test_check_experiment_passes_and_reports(tmp_path):
    reg = make_zarr(tmp_path / "reg.zarr", uuid="reg")
    glo = make_zarr(tmp_path / "glo.zarr", step=6, uuid="glo")
    truth = make_zarr(tmp_path / "truth.zarr", uuid="truth")
    pins = pins_file(tmp_path, {**pin_of(reg, "reg"), **pin_of(glo, "glo"), **pin_of(truth, "truth")})
    runs, res = _experiment(tmp_path, reg, glo)
    rep = check_experiment(runs, [datetime(2025, 1, 1, 12)], str(truth), res, pins)
    assert {v["pin"] for v in rep.values()} == {"reg", "glo", "truth"}
    assert any("regional IC" in u for u in rep[str(reg)]["used_by"])


def test_check_experiment_fails_when_init_lag_missing(tmp_path):
    reg = make_zarr(tmp_path / "reg.zarr", drop=("2025-01-01T06",), uuid="reg")
    glo = make_zarr(tmp_path / "glo.zarr", step=6, uuid="glo")
    pins = pins_file(tmp_path, {**pin_of(reg, "reg"), **pin_of(glo, "glo")})
    runs, res = _experiment(tmp_path, reg, glo)
    with pytest.raises(PinError, match="regional IC"):
        check_experiment(runs, [datetime(2025, 1, 1, 12)], None, res, pins)  # needs init-6h = 06


def test_check_experiment_skips_runs_without_expected_ic(tmp_path):
    runs = {"r": {"config": "/nonexistent.yaml", "steps": "0/6/6"}}
    assert check_experiment(runs, [datetime(2025, 1, 1)], None, tmp_path, {}) == {}


def test_check_experiment_without_patch_fails(tmp_path):
    inf = tmp_path / "inf.yaml"
    inf.write_text(yaml.safe_dump({"input": {"test": {"use_original_paths": True}}}))
    runs = {"r": {"config": str(inf), "steps": "0/6/6", "expected_ic": "reach1"}}
    with pytest.raises(PinError, match="no patch_metadata"):
        check_experiment(runs, [datetime(2025, 1, 1) + timedelta(hours=6)], None, tmp_path, {})


def test_repo_pin_file_loads():
    pins = load_pins()
    assert any(p["uuid"] == "f258284d-3988-4476-9bb6-6e0b6718ad36" for p in pins.values())
    assert all(k.startswith("/") for k in pins)


# --- same uuid, different realpaths (board 1079) and content pin (board 1077) ----------------------
def test_same_uuid_pins_resolve_by_realpath_and_never_cross_match(tmp_path):
    raw = make_zarr(tmp_path / "raw.zarr", uuid="shared")
    ov = make_zarr(tmp_path / "overlay.zarr", uuid="shared")
    pins = pins_file(tmp_path, {**pin_of(raw, "raw"), **pin_of(ov, "overlay")})
    assert check_pin(fingerprint(raw), pins)["name"] == "raw"
    assert check_pin(fingerprint(ov), pins)["name"] == "overlay"
    only_raw = {k: v for k, v in pins.items() if v["name"] == "raw"}
    with pytest.raises(PinError, match="not pinned"):
        check_pin(fingerprint(ov), only_raw)  # same uuid and facts, other path: no fallback to raw's pin


def test_duplicate_realpath_in_pin_file_fails(tmp_path):
    z = make_zarr(tmp_path / "a.zarr")
    fp = pin_of(z)["ds"]
    p = tmp_path / "pins.yaml"
    p.write_text(yaml.safe_dump({"datasets": {"a": fp, "b": fp}}))
    with pytest.raises(PinError, match="share the realpath"):
        load_pins(p)


def _with_data(path, value):
    g = zarr.open_group(str(path), mode="a")
    n = len(g["dates"])
    g.create_dataset("data", data=np.full((n, 2, 1, 4), value, dtype="f4"), overwrite=True)
    return path


def test_content_pin_detects_rewrite_with_identical_metadata(tmp_path):
    z = _with_data(make_zarr(tmp_path / "ov.zarr"), 1.0)
    times = ["2025-01-01T00:00:00", "2025-01-01T06:00:00"]
    pin = pin_of(z, "ov")
    pin["ov"]["content_pin"] = {"times": times, "variables": ["z"], "sha256": content_sha256(z, times, ["z"])}
    pins = pins_file(tmp_path, pin)
    assert check_pin(fingerprint(z), pins)["name"] == "ov"
    g = zarr.open_group(str(z), mode="a")
    g["data"][6, 1, 0, 0] = 2.0  # rewrite one value at a pinned time; .zattrs untouched
    with pytest.raises(PinError, match="content sha256"):
        check_pin(fingerprint(z), pins)


def test_content_pin_missing_time_fails(tmp_path):
    z = _with_data(make_zarr(tmp_path / "ov.zarr"), 1.0)
    with pytest.raises(PinError, match="not on the date axis"):
        content_sha256(z, ["2030-01-01T00:00:00"], ["z"])
