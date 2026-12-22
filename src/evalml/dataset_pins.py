"""Dataset pins (improve_varda-crps, item 4d).

Every anemoi zarr a run reads (the cutout datasets of its metadata patch, and the truth zarr) is
fingerprinted and compared against `config/dataset_pins.yaml`:

  realpath, uuid, sha256 of `.zattrs`, exact first/last date, frequency, number of variables and a
  sha256 of the comma-joined variable names, and the `missing_dates` the zarr declares.

The workflow fails before any job when a dataset is not pinned, its fingerprint differs from the
pin, a config references it through a path that is not its realpath (symlink/alias), or its dates
do not cover every timestamp the run needs (timestamps, never index arithmetic: a zarr may drop
dates from its axis, e.g. KENDA 2024-04-24T06..12). The live fingerprints are written to the
experiment's provenance/datasets.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

DEFAULT_PINS = Path(__file__).resolve().parents[2] / "config" / "dataset_pins.yaml"
PIN_FIELDS = ("uuid", "zattrs_sha256", "first_date", "last_date", "frequency", "n_variables", "variables_sha256")


class PinError(ValueError):
    """Raised when a dataset is unpinned, differs from its pin, or does not cover a run."""


def _iso(x) -> str:
    return str(np.datetime_as_string(np.datetime64(x, "s"), unit="s"))


def read_dates(realpath: str | Path) -> np.ndarray:
    """The zarr's `dates` array as datetime64[s] (read with zarr, no anemoi-datasets needed)."""
    import zarr

    d = zarr.open(str(realpath), mode="r")["dates"][:]
    return np.asarray(d).astype("datetime64[s]")


def fingerprint(path: str | Path, dates: np.ndarray | None = None) -> dict:
    p = Path(path)
    real = Path(os.path.realpath(p))
    zattrs = (real / ".zattrs").read_bytes()
    attrs = json.loads(zattrs)
    variables = list(attrs.get("variables") or [])
    if dates is None:
        dates = read_dates(real)
    freq = attrs.get("frequency")
    return {
        "path": str(p),
        "realpath": str(real),
        "uuid": attrs.get("uuid"),
        "zattrs_sha256": hashlib.sha256(zattrs).hexdigest(),
        "first_date": _iso(dates[0]),
        "last_date": _iso(dates[-1]),
        "n_dates": int(len(dates)),
        "frequency": str(freq) if freq is not None else None,
        "n_variables": len(variables),
        "variables_sha256": hashlib.sha256(",".join(variables).encode()).hexdigest(),
        "missing_dates": sorted(str(x) for x in (attrs.get("missing_dates") or [])),
    }


def load_pins(path: str | Path = DEFAULT_PINS) -> dict:
    data = yaml.safe_load(Path(path).read_text()) or {}
    pins = {}
    for name, pin in (data.get("datasets") or {}).items():
        missing = [k for k in ("realpath",) + PIN_FIELDS if k not in pin]
        if missing:
            raise PinError(f"pin {name!r} lacks {missing}")
        rp = str(pin["realpath"])
        if rp in pins:
            raise PinError(f"pins {pins[rp]['name']!r} and {name!r} share the realpath {rp}")
        # keyed by realpath, never by uuid: the task-5 overlay carries raw KENDA v1.0's uuid (board 1079)
        pins[rp] = {"name": name, **pin}
    return pins


def content_sha256(path: str | Path, times: Iterable[str], variables: Iterable[str]) -> str:
    """Content pin (board 1077): sha256 over data[t, v, :, :] (all ensemble members, the stored dtype,
    decompressed, C order) for t in `times` (ascending, exact timestamps) and v in `variables` (as given).
    Used where metadata cannot tell datasets apart (the task-5 overlay copies raw KENDA's .zattrs)."""
    import hashlib

    import numpy as np
    import zarr

    g = zarr.open(str(path), mode="r")
    dates = g["dates"][:].astype("datetime64[s]")
    names = list(g.attrs["variables"])
    h = hashlib.sha256()
    for t in sorted(np.datetime64(str(x), "s") for x in times):
        idx = np.nonzero(dates == t)[0]
        if len(idx) != 1:
            raise PinError(f"content pin of {path}: timestamp {t} not on the date axis exactly once")
        for v in variables:
            if v not in names:
                raise PinError(f"content pin of {path}: variable {v} not in the dataset")
            h.update(np.ascontiguousarray(g["data"][int(idx[0]), names.index(v)]).tobytes())
    return h.hexdigest()


def check_pin(fp: dict, pins: dict, *, require_realpath_reference: bool = True) -> dict:
    """Compare a live fingerprint with its pin; returns the pin. Raises PinError."""
    if require_realpath_reference and fp["path"] != fp["realpath"]:
        raise PinError(f"{fp['path']} is referenced through an alias; pin configs to the resolved path "
                       f"{fp['realpath']}")
    pin = pins.get(fp["realpath"])
    if pin is None:
        raise PinError(f"dataset {fp['realpath']} is not pinned in config/dataset_pins.yaml")
    diffs = [f"{k}: pinned {pin[k]!r}, live {fp[k]!r}" for k in PIN_FIELDS if str(pin[k]) != str(fp[k])]
    if diffs:
        raise PinError(f"dataset {fp['realpath']} ({pin['name']}) differs from its pin: " + "; ".join(diffs))
    cp = pin.get("content_pin")
    if cp:
        live = content_sha256(fp["realpath"], cp["times"], cp["variables"])
        if live != cp["sha256"]:
            raise PinError(f"dataset {fp['realpath']} ({pin['name']}): content sha256 {live} != pinned {cp['sha256']} "
                           f"({len(cp['variables'])} variables x {len(cp['times'])} times)")
    return pin


def required_ic_times(inits: Iterable[datetime], lags_h: Iterable[int] = (-6, 0)) -> list[datetime]:
    return sorted({t + timedelta(hours=h) for t in inits for h in lags_h})


def required_truth_times(inits: Iterable[datetime], lead_h: int, step_h: int) -> list[datetime]:
    return sorted({t + timedelta(hours=h) for t in inits for h in range(0, lead_h + 1, step_h)})


def check_covers(dates: np.ndarray, needed: Iterable[datetime], what: str) -> None:
    """Every needed timestamp must be ON the zarr's date axis (exact match)."""
    have = set(dates.astype("datetime64[s]").tolist())
    missing = [t for t in needed if np.datetime64(t, "s").astype(datetime) not in have]
    if missing:
        show = ", ".join(t.strftime("%Y-%m-%dT%H") for t in missing[:8])
        raise PinError(f"{what}: {len(missing)} needed timestamps not in the dataset (e.g. {show}); "
                       f"dataset spans {_iso(dates[0])} .. {_iso(dates[-1])}")


def cutout_datasets(patch: dict) -> list[str]:
    """Dataset paths of a metadata patch's test cutout (regional first)."""
    try:
        cutout = patch["config"]["dataloader"]["test"]["datasets"]["data"]["dataset_config"]["dataset"]["cutout"]
    except (KeyError, TypeError):
        return []
    return [str(c["dataset"]) for c in cutout if isinstance(c, dict) and "dataset" in c]


def patch_file(patch_ref: str, resources_root: str | Path) -> Path | None:
    """Map an inference config's `patch_metadata: resources/<name>` to the repo file it is staged
    from (resources/inference/metadata/<name>, else templates/<name>); absolute paths as given."""
    p = Path(patch_ref)
    if p.is_absolute():
        return p
    name = p.relative_to("resources") if p.parts and p.parts[0] == "resources" else p
    for sub in ("metadata", "templates"):
        cand = Path(resources_root) / sub / name
        if cand.is_file():
            return cand
    return None


def check_experiment(runs: dict, inits: list, truth_root: str | None, resources_root: str | Path,
                     pins: dict) -> dict:
    """Pin + coverage check for every run that declares `expected_ic` (the improve_varda-crps runs).

    `runs` maps run_id -> {"config": inference config path, "steps": "0/LEAD/STEP", "expected_ic": ...}.
    Returns the provenance report {realpath: fingerprint + pin name + users}; raises PinError."""
    report: dict = {}
    needed_truth: set = set()

    def _use(path: str, user: str, needed: list, role: str):
        fp = report.get(os.path.realpath(path))
        if fp is None:
            fp = fingerprint(path)
            fp["pin"] = check_pin(fp, pins)["name"]
            fp["_dates"] = read_dates(fp["realpath"])
            fp["used_by"] = []
            report[fp["realpath"]] = fp
        elif path != fp["realpath"]:
            check_pin({**fp, "path": path}, pins)  # raises: alias reference
        check_covers(fp["_dates"], needed, f"{role} {path} for {user}")
        fp["used_by"].append(f"{user} ({role})")

    for run_id, rc in runs.items():
        if not rc.get("expected_ic"):
            continue
        cfg = yaml.safe_load(Path(rc["config"]).read_text()) or {}
        _, lead, step = (int(x) for x in str(rc["steps"]).split("/"))
        ref = cfg.get("patch_metadata")
        if not ref:
            raise PinError(f"run {run_id}: no patch_metadata, so its datasets come from the checkpoint and "
                           f"cannot be pinned; add a patch that names them")
        pf = patch_file(ref, resources_root)
        if pf is None:
            raise PinError(f"run {run_id}: patch_metadata {ref} not found under {resources_root}")
        ds = cutout_datasets(yaml.safe_load(pf.read_text()) or {})
        if not ds:
            raise PinError(f"run {run_id}: no cutout datasets in {pf}")
        for i, d in enumerate(ds):
            _use(d, run_id, required_ic_times(inits), "regional IC" if i == 0 else "global IC")
        needed_truth |= set(required_truth_times(inits, lead, step))
    if truth_root and report and Path(truth_root).suffix == ".zarr":
        _use(truth_root, "truth", sorted(needed_truth), "truth")
    for fp in report.values():
        fp.pop("_dates", None)
    return report
