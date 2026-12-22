import subprocess
from pathlib import Path

import pytest

from evalml.config_snapshot import SNAPSHOT, check_snapshot, main, snapshot_inputs, write_snapshot


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "config").mkdir(parents=True)
    (r / "resources/inference/configs").mkdir(parents=True)
    (r / "resources/inference/metadata").mkdir(parents=True)
    (r / "config/exp.yaml").write_text("runs: []\n")
    (r / "resources/inference/configs/inf.yaml").write_text("input: test\n")
    (r / "resources/inference/metadata/patch.yaml").write_text("a: 1\n")
    git = ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "init"], check=True)
    return r


def _snap(repo, tmp_path):
    files = snapshot_inputs(repo / "config/exp.yaml", {"r": {"config": "resources/inference/configs/inf.yaml"}}, repo)
    assert len(files) == 3
    dest = tmp_path / "results/provenance"
    write_snapshot(dest, files, {"runs": []}, repo)
    return dest


def test_unchanged_passes(repo, tmp_path):
    dest = _snap(repo, tmp_path)
    assert check_snapshot(dest) == 4  # 3 files + git HEAD
    assert (dest / "configs/resources/inference/configs/inf.yaml").is_file()
    assert (dest / "resolved_config.yaml").is_file() and "HEAD" in (dest / "git.txt").read_text()
    assert main(["check", str(dest)]) == 0


@pytest.mark.parametrize("rel", ["config/exp.yaml", "resources/inference/configs/inf.yaml",
                                 "resources/inference/metadata/patch.yaml"])
def test_edit_mid_run_fails(repo, tmp_path, rel, capsys):
    dest = _snap(repo, tmp_path)
    (repo / rel).write_text("edited: true\n")
    with pytest.raises(RuntimeError, match="changed since submit"):
        check_snapshot(dest)
    assert main(["check", str(dest)]) == 1
    assert "CONFIG SNAPSHOT CHECK FAILED" in capsys.readouterr().err


def test_head_moved_fails(repo, tmp_path):
    dest = _snap(repo, tmp_path)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    with pytest.raises(RuntimeError, match="HEAD moved"):
        check_snapshot(dest)


def test_missing_snapshot_or_file_fails(repo, tmp_path):
    with pytest.raises(RuntimeError, match="snapshot missing"):
        check_snapshot(tmp_path / "nowhere")
    dest = _snap(repo, tmp_path)
    (repo / "resources/inference/metadata/patch.yaml").unlink()
    with pytest.raises(RuntimeError, match="missing:"):
        check_snapshot(dest)
    assert (dest / SNAPSHOT).read_text().count("\n") == 4


def _git_txt(dest):
    return dict(line.split(" ", 1) for line in (dest / "git.txt").read_text().splitlines()[:3])


def test_git_txt_records_head_and_clean_flag(repo, tmp_path):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          stdout=subprocess.PIPE, text=True).stdout.strip()
    (repo / "untracked_output.log").write_text("x")  # untracked files do not make it dirty
    g = _git_txt(_snap(repo, tmp_path))
    assert g["HEAD"] == head and len(head) == 40
    assert g["dirty"] == "false"


def test_git_txt_dirty_when_tracked_file_modified(repo, tmp_path):
    (repo / "resources/inference/metadata/patch.yaml").write_text("a: 2\n")
    assert _git_txt(_snap(repo, tmp_path))["dirty"] == "true"
