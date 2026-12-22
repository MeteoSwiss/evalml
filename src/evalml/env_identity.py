"""Run identity is (env_id, run_hash), never the run hash alone (board 1109-1111).

evalml run ids are `{env_id}/{run_hash}`. The run hash covers only the inference config, steps,
outputs and ensemble; the env id covers checkpoint + environment. The same run hash therefore exists
in several envs (e.g. IC-SENS `0953/73df`, 0.11.1 squashfs, vs gate `2a79/73df`, ws venv), and
nothing may merge, pair or look up runs on the hash alone.

- `split_run_id` is the one place that splits a run id; it refuses anything but `env/hash`.
- `env_record` describes the environment a run's outputs came from: for `inference_venv` envs the
  first-seen venv_check.json (dist sha256, editable source heads, plugin sha), for squashfs envs the
  sha256 of the requirements.txt the image was built from.
- `check_labels_injective` refuses a display-label map that would fold two source ids together.
- `check_drift` compares the current venv probe with the env id's first-seen record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ENV_FIELDS = ("env_id", "run_hash", "env_kind", "inference_venv", "env_sha256")


class EnvIdentityError(RuntimeError):
    pass


def split_run_id(run_id: str) -> tuple[str, str]:
    parts = str(run_id).split("/")
    if len(parts) != 2 or not all(parts):
        raise EnvIdentityError(f"run id {run_id!r} is not <env_id>/<run_hash>")
    return parts[0], parts[1]


def env_sha256_of_probe(probe: dict) -> str:
    """One sha over everything that defines a venv for inference: installed distributions, the git
    state of editable sources, and the test-zharm plugin / vci_harmonise files."""
    payload = {
        "distributions_sha256": probe.get("distributions_sha256"),
        "editable": probe.get("editable", {}),
        "plugin_file_sha256": sorted(e.get("file_sha256") or "" for e in probe.get("entry_points", [])),
        "vci_harmonise_sha256": probe.get("vci_harmonise_sha256"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def env_record(env_dir: str | Path, env_id: str, inference_venv: str | None) -> dict:
    """Identity of the environment of `env_id` (data/runs/{env_id})."""
    env_dir = Path(env_dir)
    if inference_venv:
        vc = env_dir / "venv_check.json"
        if not vc.is_file():
            raise EnvIdentityError(f"{env_id}: no venv_check.json in {env_dir}")
        probe = json.loads(vc.read_text())
        return {"env_id": env_id, "env_kind": "inference_venv", "inference_venv": inference_venv,
                "env_sha256": probe.get("env_sha256") or env_sha256_of_probe(probe),
                "distributions_sha256": probe.get("distributions_sha256"),
                "plugin_file_sha256": (probe.get("plugin") or {}).get("file_sha256"),
                "record": str(vc)}
    req = env_dir / "requirements.txt"
    if not req.is_file():
        raise EnvIdentityError(f"{env_id}: no requirements.txt in {env_dir}")
    return {"env_id": env_id, "env_kind": "squashfs", "inference_venv": None,
            "env_sha256": hashlib.sha256(req.read_bytes()).hexdigest(),
            "distributions_sha256": None, "plugin_file_sha256": None, "record": str(req)}


def check_labels_injective(sources, label_map: dict) -> None:
    """Refuse if two different source ids would be shown (and grouped) under one label."""
    seen: dict = {}
    for s in sources:
        lab = label_map.get(s, s)
        if lab in seen and seen[lab] != s:
            raise EnvIdentityError(
                f"sources {seen[lab]!r} and {s!r} share the display label {lab!r}; they would be merged "
                f"(runs are keyed by env_id/run_hash). Give them distinct labels.")
        seen[lab] = s


def check_drift(first: dict, probe: dict, env_id: str, record_path: str | Path) -> None:
    """The venv behind `env_id` must be the one first recorded for it."""
    want = first.get("env_sha256") or env_sha256_of_probe(first)
    have = env_sha256_of_probe(probe)
    if want != have:
        diff = [k for k in ("distributions_sha256", "vci_harmonise_sha256") if first.get(k) != probe.get(k)]
        if first.get("editable", {}) != probe.get("editable", {}):
            diff.append("editable sources")
        if sorted(e.get("file_sha256") or "" for e in first.get("entry_points", [])) != \
                sorted(e.get("file_sha256") or "" for e in probe.get("entry_points", [])):
            diff.append("plugin file")
        raise EnvIdentityError(
            f"env {env_id}: the venv {probe.get('venv')} changed since it was first recorded "
            f"({record_path}; differs in {diff or ['env_sha256']}). Runs of one env id must come from one "
            f"environment: install into a NEW venv path (new env id), or, if the change is intended and "
            f"recorded on the board, reset explicitly by moving {record_path} aside.")


def attach_env_coords(ds, run_id: str, record: dict):
    """Per-source coords env_id / run_hash / env_kind / inference_venv / env_sha256 on an aggregate.
    The run's own source must be exactly `run_id` and its env id must be the record's."""
    env_id, run_hash = split_run_id(run_id)
    if record.get("env_id") != env_id:
        raise EnvIdentityError(f"env record of {record.get('env_id')!r} given for run {run_id!r}")
    sources = [str(s) for s in ds["source"].values]
    if run_id not in sources:
        raise EnvIdentityError(f"aggregate has sources {sources}, not the run {run_id!r}")
    vals = {k: [] for k in ENV_FIELDS}
    for s in sources:
        mine = s == run_id
        vals["env_id"].append(env_id if mine else "n/a")
        vals["run_hash"].append(run_hash if mine else "n/a")
        vals["env_kind"].append(record["env_kind"] if mine else "n/a")
        vals["inference_venv"].append((record.get("inference_venv") or "none") if mine else "n/a")
        vals["env_sha256"].append(record["env_sha256"] if mine else "n/a")
    return ds.assign_coords({k: ("source", v) for k, v in vals.items()})
