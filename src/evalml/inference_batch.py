"""Several inits in one Slurm job, one after another (board 1405-1410): only the first pays for the cold file cache.

The workflow keeps one `inference_execute` job per init: plan, submit guard, logs, okfiles and reruns are per init as
before. Only the last step differs: instead of `sbatch --wait inference_job.sh`, the rule calls

    python -m evalml.inference_batch --spool DIR --item inference_batch_item.sh --label RUN:INIT --inits-per-job N \\
        --runtime-min M -- SBATCH_FLAGS...

which hands the init's script to an open worker job with the same flags (workflow/scripts/inference_batch_worker.sh),
or submits a new worker, then waits and exits with the init's own exit code. Members stay separate processes with
the same command and seed.

- A failed init is reported by its label; the worker goes on with the next one.
- An init that a worker ended without taking (idle, full, short of time) goes to a new worker: it never ran.
- If the worker job dies (scancel, time limit, node failure), the init it was running, or that waited for it, fails;
  finished inits are kept. Nothing is resubmitted here.
- A worker has the environment of the init that opened it, so inits share one only if their whole environment is the
  same (shell bookkeeping aside); otherwise they get their own. Only a sha256 of it is stored, never the values: the
  environment can hold credentials (board 1416).
- At most --max-jobs worker jobs (default 1) exist per spool folder at any time, over all submissions and flags: before a
  new one is submitted, every earlier one must have left the queue. An idle worker of an earlier submission is told
  to end. The rule passes global_resources.gpus // GPUs per job, the bound snakemake keeps for unbatched jobs.
snakemake's own job groups are not used: on any failure they delete the outputs of every job in the group.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WORKER = Path(__file__).resolve().parents[2] / "workflow/scripts/inference_batch_worker.sh"
ALIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "REQUEUED", "SUSPENDED"}
IDLE_S = 60
RESERVE_MIN = 10  # a worker takes no further init with less than this left
POLL_S = 3.0


ENV_IGNORED = {"PWD", "OLDPWD", "SHLVL", "_"}  # differ per folder or shell; each init's script sets its own folder


class BatchError(RuntimeError):
    pass


def env_sha256(env: dict) -> str:
    return hashlib.sha256("\0".join(f"{k}={env[k]}" for k in sorted(env) if k not in ENV_IGNORED).encode(errors="surrogateescape")).hexdigest()


def job_state(job: str) -> str | None:
    """Slurm state of the job; None if Slurm gives no answer right now."""
    r = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.split()[0]
    r = subprocess.run(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State"], capture_output=True, text=True)
    return r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else None


def _items(session: Path) -> set[str]:
    return {p.name.split(".")[0] for p in (session / "queue").iterdir()}


def _free(session: Path, inits_per_job: int) -> bool:
    """Open, alive, not full, and with every earlier init finished."""
    if not (session / "open").exists() or not (session / "session.json").exists():
        return False
    items = _items(session)
    done = {i for i in items if (session / "queue" / f"{i}.rc").exists()}
    return len(items) < inits_per_job and done == items and \
        job_state(json.loads((session / "session.json").read_text())["slurm_job"]) in ALIVE


def _wait_for_slot(a: argparse.Namespace) -> None:
    """Called with the spool lock held: return once fewer than --max-jobs worker jobs of this spool are in the queue."""
    unknown = 0
    while True:
        alive = []
        for f in a.spool.glob("*/*/session.json"):
            s = f.parent
            if (s / "ended").exists():
                continue
            state = job_state(json.loads(f.read_text())["slurm_job"])
            if state is not None and state not in ALIVE:
                (s / "ended").touch()
                continue
            alive.append(s)
            unknown = unknown + 1 if state is None else 0
        if len(alive) < a.max_jobs:
            return
        if unknown > 200:
            raise BatchError("no answer from Slurm about earlier worker jobs")
        for s in alive:
            q = [p.name for p in (s / "queue").iterdir()]
            if all(f"{n.split('.')[0]}.rc" in q for n in q):  # nothing queued or running: end it now, not after the idle time
                (s / "open").unlink(missing_ok=True)
        time.sleep(POLL_S)


def _new_session(root: Path, a: argparse.Namespace) -> Path:
    _wait_for_slot(a)
    s = root / f"{datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}"
    k = 0
    while s.exists():
        k += 1
        s = s.with_name(f"{s.name.split('_')[0]}_{k}")
    (s / "queue").mkdir(parents=True)
    (s / "open").touch()
    limit = a.runtime_min * 60
    cmd = ["sbatch", "--parsable", *a.flags, f"--time={a.runtime_min}", f"--output={s / 'worker.out'}", str(WORKER), str(s),
           str(a.inits_per_job), str(a.idle), str(limit), str(int(a.reserve_min * 60))]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=s)
    if r.returncode != 0 or not r.stdout.strip():
        (s / "open").unlink()
        raise BatchError(f"sbatch failed (rc {r.returncode}): {r.stderr.strip()}")
    job = r.stdout.strip().split(";")[0]
    (s / "session.json").write_text(json.dumps({"slurm_job": job, "inits_per_job": a.inits_per_job, "command": cmd}, indent=1) + "\n")
    print(f"new worker job {job} for up to {a.inits_per_job} inits: {s}", flush=True)
    return s


def enqueue(root: Path, a: argparse.Namespace) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    with open(a.spool / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sessions = sorted(p.parent for p in root.glob("*/open"))
        s = next((x for x in sessions if _free(x, a.inits_per_job)), None) or _new_session(root, a)
        item = f"{len(_items(s)) + 1:03d}"
        tmp = s / "queue" / f"{item}.tmp"
        shutil.copyfile(a.item, tmp)
        tmp.rename(s / "queue" / f"{item}.sh")
    return s, item


def _take_back(s: Path, item: str) -> bool:
    """True if the worker had not started the item (and now never will)."""
    try:
        (s / "queue" / f"{item}.sh").rename(s / "queue" / f"{item}.returned")
        return True
    except FileNotFoundError:
        return False


def wait(s: Path, item: str, label: str) -> list[str] | None:
    """Fields of the item's rc file, or None if the worker ended normally without taking it."""
    job = json.loads((s / "session.json").read_text())["slurm_job"]
    rcf, unknown, looked = s / "queue" / f"{item}.rc", 0, 0.0
    while True:
        if rcf.exists():
            return rcf.read_text().split()
        if (s / "closed").exists() and _take_back(s, item):
            return None
        if time.monotonic() - looked >= 5 * POLL_S:
            looked, state = time.monotonic(), job_state(job)
            unknown = unknown + 1 if state is None else 0
            if unknown > 40:
                raise BatchError(f"{label}: no answer from Slurm about worker job {job}")
            if state is not None and state not in ALIVE:
                time.sleep(2 * POLL_S)  # let the last renames of the worker become visible
                if rcf.exists():
                    continue
                if (s / "closed").exists() and _take_back(s, item):
                    return None
                started = not _take_back(s, item)
                raise BatchError(f"{label}: worker job {job} ended ({state}) {'while running' if started else 'before starting'} this init")
        time.sleep(POLL_S)


def run(a: argparse.Namespace) -> int:
    # workers are shared only between inits with the same Slurm flags and the same environment
    env = env_sha256(dict(os.environ))
    key = hashlib.sha256(json.dumps([a.flags, a.inits_per_job, a.runtime_min, env]).encode()).hexdigest()[:12]
    for _ in range(20):
        s, item = enqueue(Path(a.spool) / key, a)
        got = wait(s, item, a.label)
        if got is not None:
            break
        print(f"{a.label}: worker ended before taking this init, using a new one", flush=True)
    else:
        raise BatchError(f"{a.label}: no worker took this init")
    rc, t0, t1, position, node = int(got[0]), int(got[1]), int(got[2]), int(got[3]), got[4]
    job = json.loads((s / "session.json").read_text())["slurm_job"]
    a.item.with_name("inference_batch.json").write_text(json.dumps({
        "label": a.label, "slurm_job": job, "position_in_job": position, "inits_per_job": a.inits_per_job, "node": node,
        "start_unix": t0, "end_unix": t1, "seconds": t1 - t0, "rc": rc, "env_sha256_at_submit": env, "session": str(s)}, indent=1) + "\n")
    print(f"{a.label}: {'done' if rc == 0 else 'FAILED'} rc {rc}, worker job {job}, init {position} of the job, {t1 - t0}s", flush=True)
    return rc


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], [f for f in argv[i + 1:] if f]
    ap = argparse.ArgumentParser(prog="evalml.inference_batch", description=__doc__.split("\n\n")[0])
    ap.add_argument("--spool", type=Path, required=True)
    ap.add_argument("--item", type=Path, required=True, help="script of this init; it changes into its own folder itself")
    ap.add_argument("--label", required=True)
    ap.add_argument("--inits-per-job", type=int, required=True)
    ap.add_argument("--runtime-min", type=int, required=True)
    ap.add_argument("--max-jobs", type=int, default=1, help="most worker jobs of this spool in the queue at once")
    ap.add_argument("--idle", type=int, default=IDLE_S)
    ap.add_argument("--reserve-min", type=float, default=RESERVE_MIN)
    a = ap.parse_args(argv)
    a.flags, a.item = flags, a.item.resolve()
    a.spool = a.spool.resolve()
    try:
        return run(a)
    except BatchError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
