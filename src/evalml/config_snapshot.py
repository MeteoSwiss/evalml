"""Config snapshot at submit, checked before aggregation/report (improve_varda-crps, reviewer-1).

At workflow start (`onstart`, main process only, never on a dry run) the workflow writes into
`results/<experiment>/provenance/`:
  - `config_snapshot.sha256`: sha256 of every config file the run depends on (experiment config,
    the runs' inference configs, resources/inference/{metadata,templates}) by absolute path, in
    `sha256sum` format, plus a `git:HEAD` line with the evalml commit;
  - `configs/`: copies of those files (paths relative to the repo);
  - `resolved_config.yaml`: the validated experiment config with defaults;
  - `git.txt`: evalml HEAD, branch, `dirty true|false` (tracked changes vs HEAD) and
    `git status --porcelain`.
Aggregation, metric plots, dashboard and scorecards first run `python -m evalml.config_snapshot
check <dir>`: if a live file no longer hashes to its snapshot (or HEAD moved), the step fails.
A config edited mid-run is therefore a hard error instead of a silent mix.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

SNAPSHOT = "config_snapshot.sha256"
ENV_VAR = "EVALML_CONFIG_SNAPSHOT_DIR"
GIT_KEY = "git:HEAD"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          stdout=subprocess.PIPE, text=True).stdout.strip()


def snapshot_inputs(config_file, run_configs: dict, repo: Path) -> list[Path]:
    """Config files a workflow invocation depends on."""
    files = {Path(config_file).resolve()}
    for cfg in run_configs.values():
        if cfg.get("config"):
            files.add((repo / cfg["config"]).resolve())
    for sub in ("metadata", "templates"):
        d = repo / "resources" / "inference" / sub
        if d.is_dir():
            files.update(p.resolve() for p in d.rglob("*") if p.is_file())
    return sorted(files)


def write_snapshot(dest: Path, files: list[Path], resolved_config: dict, repo: Path) -> Path:
    dest = Path(dest)
    (dest / "configs").mkdir(parents=True, exist_ok=True)
    repo = Path(repo).resolve()
    lines = []
    for f in files:
        f = Path(f).resolve()
        lines.append(f"{sha256_file(f)}  {f}")
        try:
            rel = f.relative_to(repo)
        except ValueError:
            rel = Path("external") / f.relative_to(f.anchor)
        (dest / "configs" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest / "configs" / rel)
    head = git_head(repo)
    lines.append(f"{head}  {GIT_KEY}:{repo}")
    (dest / SNAPSHOT).write_text("\n".join(lines) + "\n")
    (dest / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_config, sort_keys=False))
    branch = subprocess.run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
                            stdout=subprocess.PIPE, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                            stdout=subprocess.PIPE, text=True).stdout
    dirty = git_dirty(repo)
    (dest / "git.txt").write_text(f"HEAD {head}\nbranch {branch}\ndirty {str(dirty).lower()}\n"
                                  f"status --porcelain:\n{status}")
    return dest / SNAPSHOT


def git_dirty(repo: Path) -> bool:
    """True if tracked files differ from HEAD (staged or not). Untracked files (outputs, logs)
    do not count; they are still listed under `status --porcelain` in git.txt."""
    out = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                         check=True, stdout=subprocess.PIPE, text=True).stdout
    return bool(out.strip())


def check_snapshot(dest: Path) -> int:
    """Raise if any snapshotted file changed, vanished, or the repo HEAD moved. Returns #entries."""
    snap = Path(dest) / SNAPSHOT
    if not snap.is_file():
        raise RuntimeError(f"config snapshot missing: {snap}")
    problems, n = [], 0
    for line in snap.read_text().splitlines():
        if not line.strip():
            continue
        digest, target = line.split("  ", 1)
        n += 1
        if target.startswith(GIT_KEY + ":"):
            live = git_head(Path(target[len(GIT_KEY) + 1:]))
            if live != digest:
                problems.append(f"evalml HEAD moved: {digest} -> {live}")
            continue
        p = Path(target)
        if not p.is_file():
            problems.append(f"missing: {p}")
        elif sha256_file(p) != digest:
            problems.append(f"changed since submit: {p}")
    if problems:
        raise RuntimeError("live config differs from the snapshot taken at workflow start "
                           f"({snap}):\n  " + "\n  ".join(problems))
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["check"])
    ap.add_argument("snapshot_dir")
    a = ap.parse_args(argv)
    try:
        n = check_snapshot(Path(a.snapshot_dir))
    except RuntimeError as e:
        print(f"CONFIG SNAPSHOT CHECK FAILED: {e}", file=sys.stderr)
        return 1
    print(f"config snapshot check OK: {n} entries match {Path(a.snapshot_dir) / SNAPSHOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
