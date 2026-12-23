"""evalml.checkpoint_manifest and its use in submit_guard (board 1303)."""

import hashlib
import json
import zipfile

import pytest

from evalml import checkpoint_manifest as cm
from evalml.checkpoint_manifest import CheckpointManifestError
from evalml.submit_guard import EXIT_REFUSED, main

from test_submit_guard import FakeRun, _build, _plan

NAME = "inference-anemoi-milestone-step_001000.ckpt"


def _milestone(root, label="1k", step=1000, run_id="r1", meta_run=None, meta_step=None, **man_changes):
    d = root / "checkpoints/sp-kenda-B" / label
    d.mkdir(parents=True)
    f = d / NAME
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("m/anemoi-metadata/anemoi.json", json.dumps({"run_id": meta_run or run_id, "training": {"global_step": meta_step or step}}))
    man = {"run_id": run_id, "step": step, "label": label,
           "files": {NAME: {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}}, **man_changes}
    (d / "MANIFEST.json").write_text(json.dumps(man))
    return f


def _cfg(*paths):
    return {"runs": [{"forecaster": {"checkpoint": str(p)}} for p in paths]}


def test_good_milestone_and_outside_checkpoint(tmp_path):
    f = _milestone(tmp_path)
    ours, other = sorted(cm.check_config(_cfg(f, "/store_new/x/inference-last.ckpt"), tmp_path), key=lambda s: "outside" in s)
    assert "run_id=r1 step=1000" in ours and hashlib.sha256(f.read_bytes()).hexdigest() in ours
    assert "no manifest expected" in other
    assert cm.verify(_milestone(tmp_path, "last", 5000), tmp_path)["step"] == 5000


@pytest.mark.parametrize("kw,match", [
    ({"meta_run": "r2"}, "metadata run_id"), ({"meta_step": 999}, "metadata run_id, step"), ({"step": 2000}, "do not fit folder"),
    ({"label": "1k", "files": {}}, "not listed"), ({"run_id": ""}, "no valid run_id"), ({"files": {NAME: {}}}, "incomplete")])
def test_wrong_manifest_refuses(tmp_path, kw, match):
    f = _milestone(tmp_path, **kw)
    with pytest.raises(CheckpointManifestError, match=match):
        cm.verify(f, tmp_path)


def test_changed_truncated_or_missing_files_refuse(tmp_path):
    f = _milestone(tmp_path)
    good = f.read_bytes()
    for data, match in ((good[:-1] + b"x", "sha256"), (good[:-5], "bytes")):
        f.write_bytes(data)
        with pytest.raises(CheckpointManifestError, match=match):
            cm.verify(f, tmp_path)
    f.unlink()
    with pytest.raises(CheckpointManifestError, match="file missing"):
        cm.verify(f, tmp_path)
    f.write_bytes(good)
    (f.parent / "MANIFEST.json").write_text("{")
    with pytest.raises(CheckpointManifestError, match="unreadable"):
        cm.verify(f, tmp_path)
    (f.parent / "MANIFEST.json").unlink()
    with pytest.raises(CheckpointManifestError, match="not complete"):
        cm.verify(f, tmp_path)


@pytest.mark.parametrize("status", ["recovered-at-setup", "written", None])
def test_damaged_zip_refuses_whatever_the_status(tmp_path, status):
    f = _milestone(tmp_path, **({"status": status} if status else {}))
    assert cm.verify(f, tmp_path)["status"] == (status or "not recorded")
    assert f"status={status or 'not recorded'}" in cm.check_config(_cfg(f), tmp_path)[0]
    data = bytearray(f.read_bytes())
    data[data.index(b"r1")] ^= 1  # a damaged payload that the rebuilt manifest hashed as it was
    f.write_bytes(data)
    man = json.loads((f.parent / "MANIFEST.json").read_text())
    man["files"][NAME]["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    (f.parent / "MANIFEST.json").write_text(json.dumps(man))
    with pytest.raises(CheckpointManifestError, match="CRC error"):
        cm.verify(f, tmp_path)


def test_other_places_names_and_links_refuse(tmp_path):
    f = _milestone(tmp_path)
    for bad, match in ((tmp_path / "ws/output/checkpoint/r1/inference-last.ckpt", "not at"), (f.with_name(NAME + ".tmp"), "not an inference"),
                       (f.with_name("anemoi-milestone-step_001000.ckpt"), "not an inference")):
        with pytest.raises(CheckpointManifestError, match=match):
            cm.check_config(_cfg(bad), tmp_path)
    (tmp_path / "out").mkdir()
    link = tmp_path.parent / f"{tmp_path.name}_link.ckpt"
    link.symlink_to(f)
    (f.parent / "MANIFEST.json").unlink()
    with pytest.raises(CheckpointManifestError, match="not complete"):  # a link from outside is followed
        cm.check_config(_cfg(link), tmp_path)


def test_submit_guard_checks_before_the_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cm, "PROJECT", tmp_path)
    f = _milestone(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps(_cfg(f)))
    args = ["--expect-inference", "1", "--check-dir", str(tmp_path / "chk"), str(cfg)]
    run = FakeRun(_plan(["202503031200"]))
    monkeypatch.chdir(tmp_path)
    assert main(args, run=run, build=_build) == 0 and len(run.submitted) == 1
    assert "run_id=r1 step=1000 status=not recorded" in (tmp_path / "chk/submit_check.txt").read_text()
    (f.parent / "MANIFEST.json").unlink()
    run = FakeRun(_plan(["202503031200"]))
    assert main(args, run=run, build=_build) == EXIT_REFUSED and run.calls == []
    assert "checkpoint check" in capsys.readouterr().err


def test_whole_folder(tmp_path, capsys):
    f = _milestone(tmp_path, status="written")
    train, manf = f.with_name(NAME.removeprefix("inference-")), f.parent / "MANIFEST.json"
    assert cm.main([str(f.parent)], tmp_path) == 3 and "expected one training" in capsys.readouterr().err
    with zipfile.ZipFile(train, "w") as z:
        z.writestr("archive/data.pkl", b"weights")
    assert cm.main([str(f.parent)], tmp_path) == 3 and "not listed" in capsys.readouterr().err
    man = json.loads(manf.read_text())
    man["files"][train.name] = {"sha256": hashlib.sha256(train.read_bytes()).hexdigest(), "bytes": train.stat().st_size}
    manf.write_text(json.dumps(man))
    assert cm.main([str(f.parent)], tmp_path) == 0
    out = capsys.readouterr().out
    assert out.count("OK ") == 2 and "OK training" in out and "run_id=r1 step=1000" in out and "label=1k status=written" in out
    data = bytearray(train.read_bytes())
    data[data.index(b"weights")] ^= 1
    train.write_bytes(data)
    assert cm.main([str(f.parent)], tmp_path) == 3 and "sha256" in capsys.readouterr().err
    man["files"][train.name]["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    manf.write_text(json.dumps(man))
    assert cm.main([str(f.parent)], tmp_path) == 3 and "CRC" in capsys.readouterr().err
    assert cm.main([str(tmp_path.parent)], tmp_path) == 3 and cm.main([], tmp_path) == 3
