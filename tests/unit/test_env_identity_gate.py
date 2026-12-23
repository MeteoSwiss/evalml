"""(env_id, run_hash) keys, env drift and the gate guard (board 1109-1111)."""

import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from evalml.env_identity import (
    EnvIdentityError,
    attach_env_coords,
    check_drift,
    check_labels_injective,
    env_record,
    env_sha256_of_probe,
    split_run_id,
)

REPO = Path(__file__).resolve().parents[2]
OLD, NEW = "forecaster-stormy-plateau-0953/73df", "forecaster-stormy-plateau-2a79/73df"


# --- keys ------------------------------------------------------------------------------------
def test_split_run_id():
    assert split_run_id(NEW) == ("forecaster-stormy-plateau-2a79", "73df")
    for bad in ("73df", "a/b/c", "/73df", "env/"):
        with pytest.raises(EnvIdentityError):
            split_run_id(bad)


def _agg(source_ids, value=1.0):
    return xr.Dataset({"T_2M.BIAS": (("source", "step"), np.full((len(source_ids), 2), value))},
                      coords={"source": source_ids, "step": [0, 6]})


def test_same_run_hash_in_two_envs_is_never_merged():
    a = attach_env_coords(_agg([OLD, "truth-x"], 1.0), OLD, {"env_id": OLD.split("/")[0], "env_kind": "squashfs",
                                                              "inference_venv": None, "env_sha256": "s" * 64})
    b = attach_env_coords(_agg([NEW, "truth-x"], 2.0), NEW, {"env_id": NEW.split("/")[0], "env_kind": "inference_venv",
                                                              "inference_venv": "/ws/.venv", "env_sha256": "v" * 64})
    both = xr.concat([a.sel(source=[OLD]), b.sel(source=[NEW])], dim="source")
    assert list(both["source"].values) == [OLD, NEW]
    assert both["T_2M.BIAS"].sel(source=OLD).values.tolist() == [1.0, 1.0]
    assert both["T_2M.BIAS"].sel(source=NEW).values.tolist() == [2.0, 2.0]
    assert both["run_hash"].values.tolist() == ["73df", "73df"]
    assert both["env_sha256"].values.tolist() == ["s" * 64, "v" * 64]
    # the same display label for both would merge them in the dashboard/plots: refused
    with pytest.raises(EnvIdentityError, match="share the display label"):
        check_labels_injective([OLD, NEW], {OLD: "stormy-plateau (REA-L ICs)", NEW: "stormy-plateau (REA-L ICs)"})
    check_labels_injective([OLD, NEW], {OLD: "REA-L (0.11.1)", NEW: "REA-L (ws venv)"})


def test_env_record_of_wrong_env_refused():
    with pytest.raises(EnvIdentityError, match="given for run"):
        attach_env_coords(_agg([NEW]), NEW, {"env_id": OLD.split("/")[0], "env_kind": "x", "env_sha256": "s"})


def test_env_record_kinds(tmp_path):
    (tmp_path / "requirements.txt").write_text("anemoi-inference==0.11.1\n")
    rec = env_record(tmp_path, "e", None)
    assert rec["env_kind"] == "squashfs" and len(rec["env_sha256"]) == 64
    with pytest.raises(EnvIdentityError, match="venv_check"):
        env_record(tmp_path, "e", "/ws/.venv")


AUDIT_DIRS = ["src/evalml", "src/verification", "workflow/scripts", "workflow/rules"]
# a run id cut down to its hash (or a lookup on the hash alone) is how two envs would get merged
HASH_ONLY = [
    re.compile(r"run_id\w*\s*\.\s*(?:r?split|rpartition|partition)\(\s*['\"]/['\"]\s*(?:,\s*1)?\)\s*\[\s*(?:-1|1)\s*\]"),
    re.compile(r"\.split\(\s*['\"]/['\"]\s*\)\s*\[\s*-1\s*\]\s*\]\s*$"),
    re.compile(r"RUN_CONFIGS\s*\[\s*wc\.config_hash\s*\]"),
    re.compile(r"groupby\(\s*['\"](?:run_hash|config_hash)['\"]"),
]


def test_static_audit_no_run_hash_only_keys():
    hits = []
    for d in AUDIT_DIRS:
        for f in (REPO / d).rglob("*"):
            if f.suffix not in (".py", ".smk") or "test" in f.name:
                continue
            for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if any(p.search(line) for p in HASH_ONLY):
                    hits.append(f"{f.relative_to(REPO)}:{n}: {line.strip()}")
    assert hits == [], "run-hash-only keys:\n" + "\n".join(hits)


# --- env drift -------------------------------------------------------------------------------
def _probe(**kw):
    p = {"venv": "/ws/.venv", "distributions_sha256": "d" * 64, "vci_harmonise_sha256": "h" * 64,
         "entry_points": [{"file_sha256": "p" * 64}],
         "editable": {"anemoi-inference": {"git_head": "1616a871", "diff_sha256": "e" * 64}}}
    p.update(kw)
    return p


def test_drift_none():
    first = _probe()
    first["env_sha256"] = env_sha256_of_probe(first)
    check_drift(first, _probe(), "env", "/x/venv_check.json")


@pytest.mark.parametrize("change,what", [
    ({"distributions_sha256": "D" * 64}, "distributions_sha256"),
    ({"editable": {"anemoi-inference": {"git_head": "deadbeef", "diff_sha256": "e" * 64}}}, "editable"),
    ({"entry_points": [{"file_sha256": "q" * 64}]}, "plugin file"),
    ({"vci_harmonise_sha256": "H" * 64}, "vci_harmonise"),
])
def test_drift_detected(change, what):
    first = _probe()
    with pytest.raises(EnvIdentityError, match=f"changed since it was first recorded.*{what}.*NEW venv path"):
        check_drift(first, _probe(**change), "forecaster-x-2a79", "/out/data/runs/forecaster-x-2a79/venv_check.json")
