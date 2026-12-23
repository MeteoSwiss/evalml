"""evalml.inference_batch with a stand-in for Slurm that runs the real worker script (board 1405-1410)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from evalml import inference_batch as ib
from evalml.config import InferenceBatch

REPO = Path(__file__).resolve().parents[2]

SBATCH = """#!/usr/bin/env python3
import os, subprocess, sys
root = os.environ["FAKE_SLURM"]
flags = [a for a in sys.argv[1:] if a.startswith("-")]
script = [a for a in sys.argv[1:] if not a.startswith("-")]
out = next(f.split("=", 1)[1] for f in flags if f.startswith("--output="))
n = len(os.listdir(root)) + 1
open(f"{root}/{n}.flags", "w").write(" ".join(flags))
env = dict(os.environ, SLURM_JOB_ID=str(n), CUDA_VISIBLE_DEVICES="0,1,2,3")
p = subprocess.Popen(["bash", *script], stdout=open(out, "w"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
os.rename(f"{root}/{n}.flags", f"{root}/{n}_{p.pid}")
print(n)
"""
SQUEUE = """#!/usr/bin/env python3
import os, sys
job = sys.argv[sys.argv.index("-j") + 1]
pid = next(f.split("_")[1] for f in os.listdir(os.environ["FAKE_SLURM"]) if f.split("_")[0] == job)
try:
    state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
except FileNotFoundError:
    state = "Z"
if state == "Z": sys.exit(1)
print("RUNNING")
"""
SACCT = """#!/usr/bin/env python3
import os, sys
job = sys.argv[sys.argv.index("-j") + 1]
print("CANCELLED by 1" if os.path.exists(os.environ["FAKE_CANCELLED"]) else "COMPLETED")
"""


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", SACCT)):
        (b / name).write_text(text)
        (b / name).chmod(0o755)
    (tmp_path / "jobs").mkdir()
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM", str(tmp_path / "jobs"))
    monkeypatch.setenv("FAKE_CANCELLED", str(tmp_path / "cancelled"))
    monkeypatch.setattr(ib, "POLL_S", 0.05)
    return tmp_path


def _init(root, name, body):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "inference_job.sh").write_text(f"#!/bin/bash\nset -euo pipefail\n{body}\n")
    (d / "inference_batch_item.sh").write_text(f"cd '{d}' && exec >inference_job.out 2>&1 || exit 1\nbash inference_job.sh\n")
    return d


def _args(root, d, n=3, idle=2, runtime=55, reserve=10, flags=("--gres=gpu:4", "")):
    return ["--spool", str(root / "spool"), "--item", str(d / "inference_batch_item.sh"), "--label", f"env/run:{d.name}", "--inits-per-job", str(n),
            "--runtime-min", str(runtime), "--idle", str(idle), "--reserve-min", str(reserve), "--", *flags]


def _jobs(root):
    return sorted(f.name.split("_")[0] for f in (root / "jobs").iterdir())


def _rec(d):
    return json.loads((d / "inference_batch.json").read_text())


def test_inits_share_a_job_up_to_the_limit(slurm):
    dirs = [_init(slurm, f"i{k}", f"echo init {k} on $CUDA_VISIBLE_DEVICES in $PWD") for k in range(4)]
    for k, d in enumerate(dirs):
        assert ib.main(_args(slurm, d)) == 0
        assert (d / "inference_job.out").read_text() == f"init {k} on 0,1,2,3 in {d}\n"  # own folder, own output
    assert [(_rec(d)["slurm_job"], _rec(d)["position_in_job"]) for d in dirs] == [("1", 1), ("1", 2), ("1", 3), ("2", 1)]
    assert _rec(dirs[1])["label"] == "env/run:i1" and _rec(dirs[1])["inits_per_job"] == 3 and len(_jobs(slurm)) == 2


def test_a_failed_init_is_named_and_the_next_one_runs(slurm, capsys):
    good, bad, after = _init(slurm, "a", "true"), _init(slurm, "b", "exit 7"), _init(slurm, "c", "echo fine")
    assert [ib.main(_args(slurm, d)) for d in (good, bad, after)] == [0, 7, 0]
    assert "env/run:b: FAILED rc 7" in capsys.readouterr().out and _jobs(slurm) == ["1"]
    assert _rec(bad)["rc"] == 7 and (after / "inference_job.out").read_text() == "fine\n"


def test_idle_worker_ends_and_a_new_one_starts(slurm):
    a, b = _init(slurm, "a", "true"), _init(slurm, "b", "true")
    assert ib.main(_args(slurm, a, idle=0)) == 0
    for _ in range(100):
        if list((slurm / "spool").glob("*/*/closed")):
            break
        time.sleep(0.05)
    assert ib.main(_args(slurm, b, idle=0)) == 0 and _jobs(slurm) == ["1", "2"]


def test_no_init_starts_close_to_the_time_limit(slurm):
    a, b = _init(slurm, "a", "true"), _init(slurm, "b", "true")
    assert [ib.main(_args(slurm, d, runtime=15, reserve=16)) for d in (a, b)] == [0, 0]
    assert (_rec(a)["slurm_job"], _rec(b)["slurm_job"], _rec(b)["position_in_job"]) == ("1", "2", 1)


def test_cancelled_worker_fails_only_the_running_init(slurm, capsys):
    a, b = _init(slurm, "a", "echo kept"), _init(slurm, "b", "touch started; sleep 60")
    assert ib.main(_args(slurm, a)) == 0
    code = f"import sys; from evalml import inference_batch as ib; ib.POLL_S = 0.05; sys.exit(ib.main({_args(slurm, b)!r}))"
    p = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    for _ in range(400):
        if (b / "started").exists():
            break
        time.sleep(0.05)
    (slurm / "cancelled").touch()
    os.killpg(int(next((slurm / "jobs").iterdir()).name.split("_")[1]), 9)
    err = p.communicate(timeout=30)[1]
    assert p.returncode == 1 and "env/run:b: worker job 1 ended (CANCELLED) while running" in err
    assert (a / "inference_job.out").read_text() == "kept\n" and _rec(a)["rc"] == 0 and not (b / "inference_batch.json").exists()
    (slurm / "cancelled").unlink()
    c = _init(slurm, "c", "true")  # a dead worker is never reused
    assert ib.main(_args(slurm, c)) == 0 and _rec(c)["slurm_job"] == "2"


def test_other_flags_or_another_submission_get_their_own_worker(slurm, monkeypatch):
    dirs = [_init(slurm, n, "true") for n in "abc"]
    assert ib.main(_args(slurm, dirs[0])) == 0 and ib.main(_args(slurm, dirs[1], flags=("--gres=gpu:2",))) == 0
    monkeypatch.setenv("EVALML_SUBMIT_CHECK", "another")
    assert ib.main(_args(slurm, dirs[2])) == 0
    assert [_rec(d)["slurm_job"] for d in dirs] == ["1", "2", "3"]


def test_inits_with_another_environment_never_share_a_worker(slurm, monkeypatch):
    """A worker carries the environment of its first init (board 1416)."""
    dirs = [_init(slurm, n, "echo ic=$IC_LABEL") for n in "abc"]
    for d, ic in zip(dirs, ("raw", "raw", "zharm")):
        monkeypatch.setenv("IC_LABEL", ic)
        assert ib.main(_args(slurm, d)) == 0
    assert [(d / "inference_job.out").read_text() for d in dirs] == ["ic=raw\n", "ic=raw\n", "ic=zharm\n"]
    assert [_rec(d)["slurm_job"] for d in dirs] == ["1", "1", "2"]
    assert len({_rec(d)["env_sha256_at_submit"] for d in dirs}) == 2


def test_environment_values_are_never_written(slurm, monkeypatch):
    monkeypatch.setenv("SOME_TOKEN", "s3cr3t-value-123")
    d = _init(slurm, "a", "true")
    assert ib.main(_args(slurm, d)) == 0
    files = [f for f in [*(slurm / "spool").rglob("*"), *d.rglob("*")] if f.is_file()]
    assert len(files) > 5 and not [f for f in files if "s3cr3t" in f.read_text()]
    assert ib.env_sha256({"A": "1", "PWD": "x"}) == ib.env_sha256({"A": "1", "PWD": "y"}) != ib.env_sha256({"A": "2"})


def _alive(root):
    """Worker jobs still running, by the stand-in's own squeue."""
    return [j for j in _jobs(root) if ib.job_state(j) in ib.ALIVE]


def test_never_two_workers_even_after_a_restart(slurm, monkeypatch):
    """A restarted controller (other submission) must not open a node while the old worker still idles (board 1414)."""
    a, b = _init(slurm, "a", "true"), _init(slurm, "b", "ps -e >/dev/null")
    assert ib.main(_args(slurm, a, idle=60)) == 0 and _alive(slurm) == ["1"]
    real, seen = subprocess.run, []

    def spy(cmd, **kw):
        if cmd[0] == "sbatch":
            seen.append(_alive(slurm))
        return real(cmd, **kw)

    monkeypatch.setattr(ib.subprocess, "run", spy)
    monkeypatch.setenv("EVALML_SUBMIT_CHECK", "restarted")
    t = time.monotonic()
    assert ib.main(_args(slurm, b, idle=1)) == 0
    assert seen == [[]] and time.monotonic() - t < 20 and _rec(b)["slurm_job"] == "2"  # told to end, not waited out


def test_a_busy_worker_is_waited_for_and_not_ended(slurm, monkeypatch):
    a, b = _init(slurm, "a", "touch started; sleep 3; echo finished"), _init(slurm, "b", "true")
    code = f"import sys; from evalml import inference_batch as ib; ib.POLL_S = 0.05; sys.exit(ib.main({_args(slurm, a)!r}))"
    p = subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    for _ in range(400):
        if (a / "started").exists():
            break
        time.sleep(0.05)
    monkeypatch.setenv("EVALML_SUBMIT_CHECK", "second")
    assert ib.main(_args(slurm, b)) == 0 and p.wait(timeout=20) == 0
    assert (a / "inference_job.out").read_text() == "finished\n" and _rec(b)["start_unix"] >= _rec(a)["end_unix"]


def test_sbatch_failure_is_reported(slurm, capsys):
    (slurm / "bin/sbatch").write_text("#!/bin/bash\necho no such partition >&2\nexit 1\n")
    assert ib.main(_args(slurm, _init(slurm, "a", "true"))) == 1 and "no such partition" in capsys.readouterr().err


def test_config_model_and_schema():
    assert InferenceBatch(inits_per_job=11).runtime_min == 55
    for bad in ({"inits_per_job": 1}, {"inits_per_job": 11, "runtime_min": 90}, {"inits_per_job": 11, "x": 1}):
        with pytest.raises(ValueError):
            InferenceBatch(**bad)
    assert "InferenceBatch" in json.loads((REPO / "workflow/tools/config.schema.json").read_text())["$defs"]


def test_gate_configs_are_not_batched():
    for f in ("gate-baseline-wsvenv", "gate-check-B"):
        assert "inference_batch" not in yaml.safe_load((REPO / f"config/{f}.yaml").read_text())["profile"]


def test_batched_inits_pass_crps_cells_load_run(slurm):
    """Seeds, ic label and scores are read per init from the same places as before."""
    from evalml import crps_cells as cc

    from test_crps_cells import IDENT, INITS, _write_run

    _write_run(slurm, "e/a", INITS[:3])
    for init in INITS[:3]:
        d = slurm / "data/runs/e/a" / init
        seeds = (d / "inference_job.out").read_text()
        (d / "inference_job.out").unlink()
        (d / "inference_job.sh").write_text("cat <<'X'\n" + seeds + "X\n")
        (d / "inference_batch_item.sh").write_text(f"cd '{d}' && exec >inference_job.out 2>&1 || exit 1\nbash inference_job.sh\n")
        assert ib.main(_args(slurm, d)) == 0
    rid, _ = cc.load_run(slurm, "e/a", {**IDENT, "inits": INITS[:3]})
    assert rid["seeds"] == {f"{m:03d}": m for m in range(1, 11)} and _jobs(slurm) == ["1"]
