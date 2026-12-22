from pathlib import Path

import pytest
import yaml

from evalml.ic_label import check_expected, derive_ic


def _run(tmp_path: Path, input_cfg, regional: str, zharm_lines: int, members: int = 2):
    init = tmp_path / "run" / "202501030000"
    logs = tmp_path / "logs" / "run-202501030000"
    (init / "resources").mkdir(parents=True)
    logs.mkdir(parents=True)
    patch = {"config": {"dataloader": {"test": {"datasets": {"data": {"dataset_config": {
        "dataset": {"cutout": [{"dataset": regional}, {"dataset": "/x/aifs-od.zarr"}]}}}}}}}}
    (init / "resources" / "patch.yaml").write_text(yaml.safe_dump(patch))
    for m in range(1, members + 1):
        (init / f"config_{m:03d}.yaml").write_text(
            yaml.safe_dump({"input": input_cfg, "patch_metadata": "resources/patch.yaml"}))
        line = ("INFO [vci-zharm] prognostics state date=2025-01-03: harmonised 12 z levels (surface z from "
                "dataset) ... sha256=" + "a" * 64 + "\n")
        (logs / f"{m:03d}.log").write_text("start\n" + line * zharm_lines)
    return init, logs


KENDA = "/store/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr"
REAL = "/store/mch-realch1-fdb-1km-2005-2025-1h-pl13-ifsnames-v1.0.zarr"
OVERLAY = "/scratch/eval/data/kenda-ich1-zharm-task5.zarr"


@pytest.mark.parametrize("input_cfg,regional,lines,label", [
    ({"test-zharm": {"use_original_paths": True, "vci_harmonise_path": "/ops/vci_harmonise.py"}}, KENDA, 1, "kenda-zharm"),
    ({"test": {"use_original_paths": True}}, KENDA, 0, "kenda-raw"),
    ({"test": {"use_original_paths": True}}, REAL, 0, "reach1"),
    ({"test": {"use_original_paths": True}}, OVERLAY, 0, "kenda-zharm(overlay)"),
])
def test_derive(tmp_path, input_cfg, regional, lines, label):
    r = derive_ic(*_run(tmp_path, input_cfg, regional, lines))
    assert r["ic"] == label
    if label == "kenda-zharm":
        assert r["vci_harmonise_sha256"] == "a" * 64


def test_zharm_without_log_line_fails(tmp_path):
    with pytest.raises(ValueError, match="no \\[vci-zharm\\]"):
        derive_ic(*_run(tmp_path, {"test-zharm": {}}, KENDA, 0))


def test_raw_with_log_line_fails(tmp_path):
    with pytest.raises(ValueError, match="harmonisation lines found"):
        derive_ic(*_run(tmp_path, {"test": {}}, KENDA, 1))


@pytest.mark.parametrize("derived,expected,ok", [
    ("kenda-zharm", "kenda-zharm", True), ("kenda-zharm(overlay)", "kenda-zharm", True),
    ("kenda-raw", "kenda-raw", True), ("reach1", "reach1", True), ("reach1", None, True),
    ("kenda-raw", "kenda-zharm", False), ("kenda-zharm", "kenda-raw", False),
    ("kenda-raw", None, False), ("kenda-zharm", None, False), ("unknown", None, False),
])
def test_check_expected(derived, expected, ok):
    if ok:
        check_expected(derived, expected)
    else:
        with pytest.raises(ValueError):
            check_expected(derived, expected)


from evalml.ic_label import (  # noqa: E402
    check_harmonise_hash,
    find_train_harmonise_sha,
    find_trained_with_harmonise,
)

A, B = "a" * 64, "b" * 64
REASON = "REA-L-trained; harmonised KENDA ICs reproduce its training convention"


def test_find_train_sha():
    assert find_train_harmonise_sha({"x": {"params": {"vci/harmonise_sha256": A}}}) == A
    assert find_train_harmonise_sha({"config": {"vci": {"harmonise_sha256": A}}, "y": [{"z": 1}]}) == A
    assert find_train_harmonise_sha({"config": {"vci": {"harmonise_z": True}}}) is None
    with pytest.raises(ValueError):
        find_train_harmonise_sha({"a": {"harmonise_sha256": A}, "b": {"vci/harmonise_sha256": B}})


def test_hash_check():
    nt = dict(trained_declared=False)  # sp-kenda-B style: trained without harmonisation
    sp = dict(trained_declared=False, cross_convention_reason=REASON)  # stormy-plateau reference
    assert check_harmonise_hash("kenda-zharm", A, None, None, **sp)["harmonise_hash_check"].startswith(
        "checkpoint trained without harmonisation")
    assert check_harmonise_hash("kenda-zharm(overlay)", None, None, None, **sp)["harmonise_hash_check"].startswith(
        "checkpoint trained without")
    assert check_harmonise_hash("kenda-raw", None, None, None, **nt)["harmonise_hash_check"].startswith("n/a")
    assert check_harmonise_hash("reach1", None, None, None)["harmonise_hash_check"] == "n/a"
    with pytest.raises(ValueError, match="no vci_harmonise sha256"):
        check_harmonise_hash("kenda-zharm", None, None, None, **sp)
    with pytest.raises(ValueError, match="declared"):
        check_harmonise_hash("kenda-zharm", A, A, B, trained_declared=True)


def test_kenda_run_must_declare_trained_with_harmonise():
    for derived in ("kenda-zharm", "kenda-raw", "kenda-zharm(overlay)"):
        with pytest.raises(ValueError, match="declare trained_with_harmonise"):
            check_harmonise_hash(derived, A, None, None)
    # read from the checkpoint config instead of the run entry
    r = check_harmonise_hash("kenda-zharm", A, A, None, trained_embedded=True)
    assert r["trained_with_harmonise_source"] == "checkpoint config" and r["harmonise_hash_check"] == "match"
    with pytest.raises(ValueError, match="contradicts"):
        check_harmonise_hash("kenda-zharm", A, A, None, trained_embedded=True, trained_declared=False)


def test_trained_with_harmonise_no_hash_fails():
    for kw in (dict(trained_declared=True), dict(trained_embedded=True)):
        with pytest.raises(ValueError, match="no training hash"):
            check_harmonise_hash("kenda-zharm", A, None, None, **kw)
        with pytest.raises(ValueError, match="convention mismatch"):  # raw ICs fail first
            check_harmonise_hash("kenda-raw", None, None, None, **kw)


def test_trained_with_harmonise_matching_hash_passes():
    r = check_harmonise_hash("kenda-zharm", A, A, None, trained_declared=True)
    assert r["harmonise_hash_check"] == "match" and r["train_harmonise_sha256_source"] == "checkpoint metadata"
    r = check_harmonise_hash("kenda-zharm", A, None, A, trained_declared=True)
    assert r["harmonise_hash_check"] == "match" and r["train_harmonise_sha256_source"] == "run entry"


def test_trained_with_harmonise_mismatch():
    with pytest.raises(ValueError, match="!= training"):
        check_harmonise_hash("kenda-zharm", A, B, None, trained_declared=True)
    with pytest.raises(ValueError, match="!= training"):
        check_harmonise_hash("kenda-zharm", A, None, B, trained_embedded=True)
    with pytest.raises(ValueError, match="no reason"):
        check_harmonise_hash("kenda-zharm", A, B, None, True, None, trained_declared=True)
    r = check_harmonise_hash("kenda-zharm", A, B, None, True, "timer lines only", trained_declared=True)
    assert r["harmonise_hash_check"] == "MISMATCH ALLOWED: timer lines only"


def test_find_trained_with_harmonise():
    assert find_trained_with_harmonise({"config": {"dataloader": {"vci": {"harmonise_z": True}}}}) is True
    assert find_trained_with_harmonise({"env": {"VCI_HARMONISE_Z": "1"}}) is True
    assert find_trained_with_harmonise({"env": {"VCI_HARMONISE_Z": "false"}}) is False
    assert find_trained_with_harmonise({"config": {"dataloader": {}}}) is None
    with pytest.raises(ValueError):
        find_trained_with_harmonise({"a": {"harmonise_z": True}, "b": {"VCI_HARMONISE_Z": "0"}})


def _meta(z, sha):
    # structure from the training side (msg 405): config.dataloader.vci.{harmonise_z, harmonise_sha256}
    return {"config": {"dataloader": {"vci": {"harmonise_z": z, "harmonise_sha256": sha}}}}


@pytest.mark.parametrize("absent", ["unset", "", None, "UNSET", "1b40bfe7", "z" * 64, 123])
def test_unset_or_invalid_training_hash_counts_as_absent(absent):
    m = _meta(True, absent)
    assert find_trained_with_harmonise(m) is True
    assert find_train_harmonise_sha(m) is None
    with pytest.raises(ValueError, match="no training hash"):
        check_harmonise_hash("kenda-zharm", A, find_train_harmonise_sha(m), None,
                             trained_embedded=find_trained_with_harmonise(m))
    # the run entry can still supply it
    r = check_harmonise_hash("kenda-zharm", A, find_train_harmonise_sha(m), A,
                             trained_embedded=find_trained_with_harmonise(m))
    assert r["harmonise_hash_check"] == "match" and r["train_harmonise_sha256_source"] == "run entry"


def test_training_side_metadata_structure():
    m = _meta(True, A)
    r = check_harmonise_hash("kenda-zharm", A, find_train_harmonise_sha(m), None,
                             trained_embedded=find_trained_with_harmonise(m))
    assert r["harmonise_hash_check"] == "match"
    assert r["trained_with_harmonise_source"] == "checkpoint config"
    with pytest.raises(ValueError, match="!= training"):
        check_harmonise_hash("kenda-zharm", B, find_train_harmonise_sha(m), None,
                             trained_embedded=find_trained_with_harmonise(m))
    m = _meta(False, "unset")  # not harmonised: zharm ICs only with a cross-convention reason
    r = check_harmonise_hash("kenda-zharm", A, find_train_harmonise_sha(m), None,
                             trained_embedded=find_trained_with_harmonise(m), cross_convention_reason=REASON)
    assert r["harmonise_hash_check"].startswith("checkpoint trained without harmonisation")


def test_convention_trained_with_harmonise_on_raw_fails():
    for kw in (dict(trained_declared=True), dict(trained_embedded=True)):
        with pytest.raises(ValueError, match="convention mismatch.*with harmonisation run on raw"):
            check_harmonise_hash("kenda-raw", None, A, None, **kw)


def test_convention_untrained_on_zharm_without_reason_fails():
    for derived in ("kenda-zharm", "kenda-zharm(overlay)"):
        for kw in (dict(trained_declared=False), dict(trained_embedded=False)):
            with pytest.raises(ValueError, match="convention mismatch.*without harmonisation"):
                check_harmonise_hash(derived, A, None, None, **kw)
    with pytest.raises(ValueError, match="convention mismatch"):  # empty reason is no reason
        check_harmonise_hash("kenda-zharm", A, None, None, trained_declared=False, cross_convention_reason="")


def test_convention_untrained_on_zharm_with_reason_passes_and_is_recorded():
    r = check_harmonise_hash("kenda-zharm", A, None, None, trained_declared=False, cross_convention_reason=REASON)
    assert r["cross_convention_reason"] == REASON
    assert r["harmonise_hash_check"].startswith("checkpoint trained without harmonisation")


def test_convention_matching_cases_need_no_reason():
    assert check_harmonise_hash("kenda-raw", None, None, None, trained_declared=False)["cross_convention_reason"] is None
    assert check_harmonise_hash("kenda-zharm", A, A, None, trained_declared=True)["harmonise_hash_check"] == "match"
    assert check_harmonise_hash("reach1", None, None, None, trained_declared=True)["harmonise_hash_check"] == "n/a"


# --- process-model guard (dev-eval msg 996): z-harmonised runs only in the main process -----------
from evalml.ic_label import check_no_spawn  # noqa: E402

_ZHARM_CFG = {"input": {"test-zharm": {"use_original_paths": True}}}


def test_no_spawn_default_runner_passes():
    assert check_no_spawn(dict(_ZHARM_CFG)).startswith("OK: z-harmonised run uses runner=default")
    assert check_no_spawn({**_ZHARM_CFG, "runner": "default"}).startswith("OK")


@pytest.mark.parametrize("runner", ["parallel", {"parallel": {"cluster": "manual"}}, {"parallel": {"cluster": "slurm"}},
                                    "something-new"])
def test_no_spawn_parallel_or_unknown_runner_fails(runner):
    with pytest.raises(ValueError, match="main inference process"):
        check_no_spawn({**_ZHARM_CFG, "runner": runner})


def test_no_spawn_cluster_key_fails():
    with pytest.raises(ValueError, match="cluster="):
        check_no_spawn({**_ZHARM_CFG, "cluster": "manual"})


def test_no_spawn_evalml_multi_gpu_launch_fails():
    with pytest.raises(ValueError, match="multi-GPU"):
        check_no_spawn(dict(_ZHARM_CFG), evalml_parallel=True)


def test_no_spawn_expected_ic_alone_triggers_the_rule():
    cfg = {"input": {"test": {"use_original_paths": True}}, "runner": "parallel"}
    with pytest.raises(ValueError):
        check_no_spawn(cfg, expected_ic="kenda-zharm")


def test_no_spawn_non_zharm_runs_unrestricted():
    cfg = {"input": {"test": {"use_original_paths": True}}, "runner": "parallel"}
    assert "not restricted" in check_no_spawn(cfg, expected_ic="kenda-raw", evalml_parallel=True)


# --- labels by pinned realpath, never by uuid (board 1079): overlay and raw KENDA share a uuid -----
def _pins(**by_path):
    return {p: {"name": n, "uuid": "8ef68675", "ic_label": lab} for p, (n, lab) in by_path.items()}


PINS = _pins(**{KENDA: ("raw", "kenda-raw"), OVERLAY: ("overlay", "kenda-zharm(overlay)"), REAL: ("real", "reach1")})


@pytest.mark.parametrize("regional,label", [(KENDA, "kenda-raw"), (OVERLAY, "kenda-zharm(overlay)"), (REAL, "reach1")])
def test_label_by_pin_same_uuid_never_cross_matches(tmp_path, regional, label):
    r = derive_ic(*_run(tmp_path, {"test": {}}, regional, 0), PINS)
    assert r["ic"] == label and r["evidence"]["config_001.yaml"]["label_source"] == "pin (realpath)"


def test_label_unpinned_is_unknown(tmp_path):
    r = derive_ic(*_run(tmp_path, {"test": {}}, "/elsewhere/mch-ich1-copy.zarr", 0), PINS)
    assert r["ic"] == "unknown"
    with pytest.raises(ValueError):
        check_expected(r["ic"], "kenda-raw")


def test_label_pin_and_name_disagree_fails(tmp_path):
    pins = _pins(**{KENDA: ("raw", "kenda-zharm(overlay)")})
    with pytest.raises(ValueError, match="pinned as"):
        derive_ic(*_run(tmp_path, {"test": {}}, KENDA, 0), pins)


def test_zharm_input_on_overlay_fails(tmp_path):
    with pytest.raises(ValueError, match="must read raw KENDA"):
        derive_ic(*_run(tmp_path, {"test-zharm": {}}, OVERLAY, 1), PINS)


def test_zharm_input_on_raw_kenda_with_pins(tmp_path):
    assert derive_ic(*_run(tmp_path, {"test-zharm": {}}, KENDA, 1), PINS)["ic"] == "kenda-zharm"
