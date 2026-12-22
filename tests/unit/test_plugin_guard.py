"""Unit tests for evalml.plugin_guard (canonical test-zharm plugin; board 1002 item 2)."""

import hashlib
import sys

import pytest

from evalml.config import ForecasterConfig
from evalml.plugin_guard import (
    ENTRY_POINT,
    PluginGuardError,
    check_log_provenance,
    probe_venv,
    uses_test_zharm,
    validate,
)

SHA = "1b40bfe70e67aecc73fd662ab66260510f063e4861dcb3a79055cab53a589908"


def _canon(tmp_path):
    d = tmp_path / "ws" / "packages" / "local"
    d.mkdir(parents=True)
    f = d / "vci_anemoi_inference.py"
    f.write_text("# plugin\n")
    return d, f


def _ep(f, value=ENTRY_POINT, dist="workspace-local"):
    return {"value": value, "dist": dist, "file": str(f),
            "file_sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None}


def _report(eps, retired=()):
    return {"venv": "/v", "entry_points": eps, "retired_installed": list(retired), "vci_harmonise_sha256": SHA}


def test_one_canonical_entry_passes(tmp_path):
    d, f = _canon(tmp_path)
    rec = validate(_report([_ep(f)]), d)
    assert rec == {"entry_point": ENTRY_POINT, "module": "vci_anemoi_inference", "file": str(f.resolve()),
                   "file_sha256": hashlib.sha256(b"# plugin\n").hexdigest(), "vci_harmonise_sha256": SHA}


def test_zero_entries_fail(tmp_path):
    d, _ = _canon(tmp_path)
    with pytest.raises(PluginGuardError, match="0 entry points"):
        validate(_report([]), d)


def test_two_entries_fail(tmp_path):
    d, f = _canon(tmp_path)
    other = tmp_path / "evalml" / "tools" / "inputs.py"
    other.parent.mkdir(parents=True)
    other.write_text("x")
    eps = [_ep(f), _ep(other, "vci_anemoi_inference.inputs:TestZHarmInput", "vci-anemoi-inference")]
    with pytest.raises(PluginGuardError, match="2 entry points"):
        validate(_report(eps), d)


def test_wrong_path_fails(tmp_path):
    d, _ = _canon(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "vci_anemoi_inference.py"
    elsewhere.parent.mkdir()
    elsewhere.write_text("x")
    with pytest.raises(PluginGuardError, match="not under the canonical"):
        validate(_report([_ep(elsewhere)]), d)


def test_symlink_into_canonical_dir_from_outside_fails(tmp_path):
    d, _ = _canon(tmp_path)
    real = tmp_path / "copy.py"
    real.write_text("x")
    link = d / "linked.py"
    link.symlink_to(real)  # path looks canonical, resolves outside
    with pytest.raises(PluginGuardError, match="not under the canonical"):
        validate(_report([_ep(link)]), d)


def test_wrong_value_fails(tmp_path):
    d, f = _canon(tmp_path)
    with pytest.raises(PluginGuardError, match="expected"):
        validate(_report([_ep(f, "vci_anemoi_inference.inputs:TestZHarmInput")]), d)


def test_retired_copy_installed_fails(tmp_path):
    d, f = _canon(tmp_path)
    with pytest.raises(PluginGuardError, match="retired"):
        validate(_report([_ep(f)], retired=["vci-anemoi-inference"]), d)


def test_probe_runs_in_a_real_interpreter(tmp_path):
    venv = tmp_path / "v"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    rep = probe_venv(venv)
    assert rep["python_version"].count(".") == 2 and rep["n_distributions"] > 0
    assert isinstance(rep["entry_points"], list) and len(rep["distributions_sha256"]) == 64


def _line(rec):
    return (f"2026-12-22 INFO [vci-zharm] registry: entry_point={rec['entry_point']} module={rec['module']} "
            f"file={rec['file']} file_sha256={rec['file_sha256']} vci_harmonise_sha256={rec['vci_harmonise_sha256']}\n")


def _rec():
    return {"entry_point": ENTRY_POINT, "module": "vci_anemoi_inference", "file": "/ws/packages/local/vci_anemoi_inference.py",
            "file_sha256": "a" * 64, "vci_harmonise_sha256": SHA}


def test_log_provenance_matches():
    r = _rec()
    assert check_log_provenance({"001.log": _line(r), "002.log": _line(r) * 2}, r) == {"001.log": 1, "002.log": 2}


def test_log_provenance_missing_line_fails():
    r = _rec()
    with pytest.raises(PluginGuardError, match="002.log: no"):
        check_log_provenance({"001.log": _line(r), "002.log": "nothing\n"}, r)


def test_log_provenance_different_file_fails():
    r = _rec()
    with pytest.raises(PluginGuardError, match="differs"):
        check_log_provenance({"001.log": _line({**r, "file": "/evalml/tools/x.py"})}, r)


def test_uses_test_zharm():
    assert uses_test_zharm({"input": {"test-zharm": {}}})
    assert not uses_test_zharm({"input": {"test": {}}})


def _fc(**kw):
    return dict(checkpoint="/some/ckpt.ckpt", steps="0/12/6", config="x.yaml", **kw)


def test_config_inference_venv_excludes_extra_requirements():
    ForecasterConfig(**_fc(inference_venv="/ws/.venv"))
    with pytest.raises(ValueError, match="extra_requirements"):
        ForecasterConfig(**_fc(inference_venv="/ws/.venv", extra_requirements=["x"]))
    with pytest.raises(ValueError, match="absolute"):
        ForecasterConfig(**_fc(inference_venv="ws/.venv"))
