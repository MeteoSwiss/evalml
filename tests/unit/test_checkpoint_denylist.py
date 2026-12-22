"""Unit tests for evalml.checkpoint_denylist (synthetic metadata; no checkpoint files read)."""

import json
import zipfile

import pytest

from evalml.checkpoint_denylist import (
    DEFAULT_DENYLIST,
    DenylistError,
    check_checkpoint,
    load_denylist,
    main,
    parents,
)

BAD_RUN = "353a2ed4-6b29-471b-b46f-29131fe8677e"
BAD_UUID = "d5428943-ed45-496c-a49d-1b448b6b4a41"
BAD_SHA = "ab" * 32
BAD_DIR = "/x/output/4_sgm_finetuning/spectral/checkpoint/" + BAD_RUN
SP_RUN = "505f8dfaef0f4364b200ffa2abee3ce3"
SP_UUID = "3cd5508a-b953-4b3b-b9d9-9809459688fa"
SP_DIR = "/x/output/3_sgm_training/spectral/checkpoint/" + SP_RUN


@pytest.fixture
def dl(tmp_path):
    p = tmp_path / "deny.yaml"
    p.write_text(f"""
ancestor_search_roots: []
entries:
  - id: e353
    reason: trained on the test period
    run_ids: [{BAD_RUN}]
    uuids: [{BAD_UUID}]
    sha256: [{BAD_SHA}]
    paths: [{BAD_DIR}]
""")
    return load_denylist(p)


def meta(run_id, uuid, fork=None, warm=None, parent_uuid=None):
    m = {"uuid": uuid, "run_id": run_id, "config": {"training": {"run_id": run_id, "fork_run_id": fork},
                                                    "system": {"input": {"warm_start": warm}}}}
    if parent_uuid:
        m["parent_uuid"] = parent_uuid
    return m


STORMY = meta(SP_RUN, SP_UUID, parent_uuid="9fcaf66e-3662-48dd-8655-825b0cbd0cfe")
DENIED = meta(BAD_RUN, BAD_UUID, fork=SP_RUN, warm=SP_DIR + "/last.ckpt")


def no_resolve(kind, value):
    return None


# --- direct hits --------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{}, {"file_sha256": BAD_SHA}, {"checkpoint_path": BAD_DIR + "/last.ckpt"}])
def test_direct_hit_by_run_id_uuid_sha_or_path(dl, kw):
    m = DENIED if not kw else meta("other-run", "other-uuid")
    with pytest.raises(DenylistError, match="direct hit"):
        check_checkpoint(m, dl, resolver=no_resolve, **kw)


def test_direct_hit_by_uuid_alone(dl):
    with pytest.raises(DenylistError, match=f"uuid {BAD_UUID}"):
        check_checkpoint(meta("unknown", BAD_UUID), dl, resolver=no_resolve)


# --- ancestor hits ------------------------------------------------------------------------
def test_ancestor_hit_child_of_denylisted_run(dl):
    child = meta("child-run", "child-uuid", fork=BAD_RUN, warm=BAD_DIR + "/last.ckpt")
    with pytest.raises(DenylistError, match="ancestor hit at depth 1"):
        check_checkpoint(child, dl, resolver=no_resolve)


def test_ancestor_hit_via_warm_start_path_only(dl):
    child = meta("child-run", "child-uuid", warm=BAD_DIR + "/inference-last.ckpt")
    with pytest.raises(DenylistError, match="warm_start"):
        check_checkpoint(child, dl, resolver=no_resolve)


def test_ancestor_hit_grandchild_through_resolver(dl):
    child = meta("child-run", "child-uuid", fork=BAD_RUN)
    grandchild = meta("gc-run", "gc-uuid", fork="child-run")
    resolver = lambda kind, value: child if value == "child-run" else None  # noqa: E731
    with pytest.raises(DenylistError, match="depth 2"):
        check_checkpoint(grandchild, dl, resolver=resolver)


def test_ancestor_hit_by_parent_uuid(dl):
    with pytest.raises(DenylistError, match="parent_uuid"):
        check_checkpoint(meta("r", "u", parent_uuid=BAD_UUID), dl, resolver=no_resolve)


# --- passes: the walk goes upward only ------------------------------------------------------
def test_stormy_plateau_parent_of_denylisted_run_passes(dl):
    # 505f8 is the PARENT of 353a2ed4; resolving everything, nothing walks down into its children
    rep = check_checkpoint(STORMY, dl, resolver=lambda k, v: None)
    assert rep["status"] == "PASS" and rep["run_id"] == SP_RUN


def test_sp_kenda_style_fork_of_505f8_passes(dl):
    sibling = meta("sp-kenda-run", "spk-uuid", fork=SP_RUN, warm=SP_DIR + "/last.ckpt")
    resolver = lambda kind, value: STORMY if SP_RUN in value else None  # noqa: E731
    rep = check_checkpoint(sibling, dl, resolver=resolver)
    assert rep["status"] == "PASS"
    assert {"depth": 1, "fork_run_id": SP_RUN} in rep["ancestors_walked"]
    assert any(a.get("parent_uuid") for a in rep["ancestors_walked"])  # reached 505f8's own parent


def test_unresolved_ancestors_are_reported_not_failed(dl):
    rep = check_checkpoint(meta("r", "u", fork="some-old-run"), dl, resolver=no_resolve)
    assert rep["ancestors_unresolved"] == [{"fork_run_id": "some-old-run"}]


# --- file and CLI -------------------------------------------------------------------------
def test_entry_without_reason_rejected(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text("entries:\n  - id: x\n    run_ids: [a]\n")
    with pytest.raises(ValueError, match="no reason"):
        load_denylist(p)


def test_repo_denylist_has_353a2ed4_with_all_files():
    d = load_denylist(DEFAULT_DENYLIST)
    e = {x.id: x for x in d.entries}["fzanetta-4_sgm_finetuning-spectral-353a2ed4"]
    assert BAD_RUN in e.run_ids and e.reason
    assert len(e.uuids) == 14 and len(e.sha256) == 14
    assert all(len(s) == 64 for s in e.sha256)


def test_parents_collects_fork_warm_and_parent_uuid():
    assert parents(DENIED) == [("fork_run_id", SP_RUN), ("warm_start", SP_DIR + "/last.ckpt")]


def test_cli_on_checkpoint_zip(dl, tmp_path, capsys):
    ck = tmp_path / "inference-last.ckpt"
    with zipfile.ZipFile(ck, "w") as z:
        z.writestr("inference-last/anemoi-metadata/anemoi.json", json.dumps(meta("ok-run", "ok-uuid", fork=SP_RUN)))
    deny = tmp_path / "deny.yaml"
    deny.write_text(f"entries:\n  - id: e\n    reason: r\n    run_ids: [{BAD_RUN}]\n")
    assert main([str(ck), "--denylist", str(deny)]) == 0
    assert capsys.readouterr().out.startswith("PASS: run_id=ok-run")
    deny.write_text(f"entries:\n  - id: e\n    reason: r\n    run_ids: [{SP_RUN}]\n")
    assert main([str(ck), "--denylist", str(deny)]) == 1
    assert "ancestor hit" in capsys.readouterr().out
