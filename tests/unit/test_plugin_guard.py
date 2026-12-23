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
    return {"venv": "/v", "entry_points": eps, "retired_installed": list(retired), "vci_harmonise_sha256": SHA,
            "vci_harmonise_file": "/v/vci_harmonise.py", "local_modules_error": None,
            "local_modules": {"vci_anemoi_inference": eps[0]["file"] if eps else None,
                              "vci_harmonise": "/v/vci_harmonise.py"}}


def test_one_canonical_entry_passes(tmp_path):
    d, f = _canon(tmp_path)
    rec = validate(_report([_ep(f)]), d)
    assert rec == {"entry_point": ENTRY_POINT, "module": "vci_anemoi_inference", "file": str(f.resolve()),
                   "file_sha256": hashlib.sha256(b"# plugin\n").hexdigest(), "vci_harmonise_sha256": SHA}


def test_unhashed_local_module_fails(tmp_path):
    d, f = _canon(tmp_path)
    rep = _report([_ep(f)])
    rep["local_modules"]["run_guard"] = str(d / "run_guard.py")
    with pytest.raises(PluginGuardError, match="does not cover.*run_guard"):
        validate(rep, d)


@pytest.mark.parametrize("change, msg", [({"local_modules_error": "ImportError: x"}, "importing the plugin failed"),
                                         ({"local_modules": {}}, "no list"), ({"local_modules": None}, "no list")])
def test_unknown_local_modules_fail(tmp_path, change, msg):
    d, f = _canon(tmp_path)
    with pytest.raises(PluginGuardError, match=msg):
        validate({**_report([_ep(f)]), **change}, d)


def _probe_plugin(tmp_path, plugin_src, **others):
    """Run the real PROBE on a throwaway plugin directory with its own entry point."""
    import json
    import subprocess

    from evalml.plugin_guard import PROBE

    d = tmp_path / "local"
    info = d / "fake_local-0.1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-local\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text(f"[anemoi.inference.inputs]\ntest-zharm = {ENTRY_POINT}\n")
    (d / "vci_anemoi_inference.py").write_text(plugin_src)
    (d / "vci_harmonise.py").write_text("import json\n")
    for name, src in others.items():
        (d / f"{name}.py").write_text(src)
    code = f"import sys; sys.path.insert(0, {str(d)!r})\n" + PROBE
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert not (d / "__pycache__").exists()  # the probe leaves the workspace untouched
    return {**json.loads(r.stdout.strip().splitlines()[-1]), "venv": "/v"}, d


def test_probe_lists_only_hashed_local_modules(tmp_path):
    rep, d = _probe_plugin(tmp_path, "import vci_harmonise\n", unused="")
    assert sorted(rep["local_modules"]) == ["vci_anemoi_inference", "vci_harmonise"]
    validate(rep, d)


@pytest.mark.parametrize("src", ["import vci_harmonise, helper\n",
                                 "import vci_harmonise\ndef f():\n    from helper import x\n"])
def test_probe_finds_direct_lazy_and_nested_local_imports(tmp_path, src):
    rep, d = _probe_plugin(tmp_path, src, helper="def g():\n    import deeper\n", deeper="")
    assert {"helper", "deeper"} <= set(rep["local_modules"])
    with pytest.raises(PluginGuardError, match="does not cover"):
        validate(rep, d)


def test_probe_import_failure_fails_closed(tmp_path):
    rep, d = _probe_plugin(tmp_path, "raise RuntimeError('boom')\n")
    with pytest.raises(PluginGuardError, match="importing the plugin failed: RuntimeError: boom"):
        validate(rep, d)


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
