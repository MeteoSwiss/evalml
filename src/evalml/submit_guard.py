"""Fail-closed submit wrapper (board 1065): no evalml submission may start an inference job that was
not planned.

    python -m evalml.submit_guard (--expect-inference N | --expect-inits IDS|@FILE)
        [--expect-env-sha256 SHA] [--gate [--frozen FILE]]
        [--target experiment_all] [--cores 4] CONFIGFILE [-- EXTRA_SNAKEMAKE_ARGS ...]

0. Before the dry-run (board 1155/1157): probes every `inference_venv` in the config, prints its env_sha256 and
   refuses (exit 3) if the plugin guard fails or the sha differs from any recorded venv_check.json of that venv,
   from --expect-env-sha256, or (with --gate) from the frozen gate record. With nothing to compare with (first use
   of a venv), it refuses unless --expect-env-sha256 is given (board 1210/1211).
   Every checkpoint under the project folder is also checked against its MANIFEST.json (sha256, size, run id, step;
   evalml.checkpoint_manifest, board 1303); the result goes to submit_check.txt like the env lines.
   With `profile.inference_batch` the report states the batching; --gate refuses it (gate rows stay one init per job).
   At most --max-batch-jobs (default 1) of these Slurm jobs may run at once: refused if the config's GPU limit allows more.
   --expect-members N refuses unless every ensemble run in the config has N members.
1. Builds the same snakemake command as `evalml experiment` (profile, --configfile, --cores,
   --latency-wait, target, extra args) and runs it first with --dry-run (job details on).
2. Parses every job block of the dry-run; the inference jobs are `inference_execute` and any other
   `inference_*` job that asks for a GPU (gres=gpu / gpus >= 1). Prints them as `rule  env  init`.
   The parse is cross-checked against snakemake's own "Job stats" table; any disagreement refuses.
3. Refuses (exit 3, nothing submitted) unless the set matches the expectation exactly: the count for
   --expect-inference (0 is valid: scoring-only reruns), or the id set for --expect-inits, ids written
   `<run_id>:<init_time>` (e.g. forecaster-stormy-plateau-2a79/94dc:202503031200; init as YYYYmmddHHMM,
   `2025-03-03T12:00` is accepted), comma separated or one per line in @FILE (# comments allowed).
   Refuses as well, whatever is expected, if a planned forecast or scoring job (`verification_metrics`,
   `verification_metrics_baseline`) already has an output file: a finished result is never redone (board 2998).
   To redo one on purpose (e.g. after a scoring fix), first move the old outputs to an `archived/` folder and
   record why, with the sha, in RUNS.md; never delete them ad hoc.
   The scoring jobs are counted in the report; --expect-scorings N refuses unless exactly N are planned.
   --only-runs GLOB[,GLOB...] refuses if a planned forecast or scoring job is for a run (or baseline) id matching none.
4. Writes the job list and the expectation to <results>/provenance/submit_check.txt (and a copy under
   <output_root>/provenance/submit_checks/), then, only on a match, runs the real command with the same
   arguments; the workflow's onstart copies the check (EVALML_SUBMIT_CHECK) into its config snapshot.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

EXIT_REFUSED = 3
ALWAYS_INFERENCE = {"inference_execute"}
SCORING = {"verification_metrics", "verification_metrics_baseline"}

JOB_HEAD = re.compile(r"^(?:local)?(?:rule|checkpoint) (?P<rule>[\w-]+):\s*$")
STATS_ROW = re.compile(r"^(?P<rule>[\w-]+)\s+(?P<n>\d+)\s*$")


def parse_dryrun(text: str) -> tuple[list[dict], dict[str, int]]:
    """Job blocks (rule, jobid, wildcards, resources, output) and the Job stats table of a dry-run.
    Snakemake prints the plan twice in some versions: blocks are deduplicated by jobid, the stats
    table must be identical wherever it appears."""
    jobs: dict[str, dict] = {}
    cur = None
    stats_tables: list[dict] = []
    stats = None
    for line in text.splitlines():
        m = JOB_HEAD.match(line)
        if m:
            cur = {"rule": m.group("rule"), "wildcards": {}, "resources": {}, "output": ""}
            stats = None
            continue
        if line.startswith("Job stats"):
            stats = {}
            stats_tables.append(stats)
            cur = None
            continue
        if stats is not None:
            r = STATS_ROW.match(line.strip())
            if r and r.group("rule") != "total":
                stats[r.group("rule")] = int(r.group("n"))
            elif line.strip().startswith("total"):
                stats = None
            continue
        if cur is None or not line.startswith("    "):
            if cur is not None and line.strip() and not line.startswith(" "):
                cur = None
            continue
        key, _, val = line.strip().partition(": ")
        if key == "jobid":
            cur["jobid"] = val.strip()
            jobs.setdefault(cur["jobid"], cur)
        elif key in ("wildcards", "resources"):
            cur[key] = dict(kv.split("=", 1) for kv in (x.strip() for x in val.split(", ")) if "=" in kv)
        elif key == "output":
            cur["output"] = val
    if any(t != stats_tables[0] for t in stats_tables[1:]):
        raise ValueError(f"dry-run printed differing Job stats tables: {stats_tables}")
    return list(jobs.values()), (stats_tables[0] if stats_tables else {})


def uses_gpu(job: dict) -> bool:
    res = job.get("resources", {})
    if "gpu" in res.get("gres", ""):
        return True
    try:
        return int(res.get("gpus", res.get("gpu", "0")) or 0) > 0
    except ValueError:
        return True  # unparsable: treat as GPU, fail closed


def inference_jobs(jobs: list[dict]) -> list[dict]:
    return [j for j in jobs if j["rule"] in ALWAYS_INFERENCE or (j["rule"].startswith("inference_") and uses_gpu(j))]


def scoring_jobs(jobs: list[dict]) -> list[dict]:
    return [j for j in jobs if j["rule"] in SCORING]


def run_of(job: dict) -> str:
    w = job.get("wildcards", {})
    return w.get("run_id") or w.get("env_id") or w.get("baseline_id") or "?"


def existing_outputs(job: dict) -> list[str]:
    return [f for f in (x.strip() for x in job.get("output", "").split(", ")) if f and os.path.lexists(f)]


def job_id(job: dict) -> str:
    w = job.get("wildcards", {})
    return f"{w.get('run_id', w.get('env_id', '?'))}:{w.get('init_time', '?')}"


def normalise_id(s: str) -> str:
    run, sep, init = s.strip().partition(":")  # run ids have no colon; init may ("2025-03-03T12:00")
    if not sep:
        raise ValueError(f"id {s!r} is not <run_id>:<init_time>")
    return f"{run}:{re.sub(r'[^0-9]', '', init)}"


def read_expected_ids(arg: str) -> list[str]:
    if arg.startswith("@"):
        lines = Path(arg[1:]).read_text().splitlines()
        items = [x.split("#", 1)[0].strip() for x in lines]
    else:
        items = [x.strip() for x in arg.split(",")]
    return [normalise_id(x) for x in items if x]


def check(jobs: list[dict], stats: dict[str, int], expect_n: int | None, expect_ids: list[str] | None,
          expect_scorings: int | None = None, only_runs: list[str] | None = None) -> tuple[bool, list[str]]:
    """Returns (ok, report lines)."""
    lines = []
    ok = True
    by_rule: dict[str, int] = {}
    for j in jobs:
        by_rule[j["rule"]] = by_rule.get(j["rule"], 0) + 1
    if not stats and jobs:
        ok = False
        lines.append("REFUSED: no Job stats table in the dry-run output, the parse cannot be verified")
    for rule in sorted(set(by_rule) | set(stats)):
        if by_rule.get(rule, 0) != stats.get(rule, 0):
            ok = False
            lines.append(f"REFUSED: parsed {by_rule.get(rule, 0)} {rule} jobs, snakemake's Job stats say {stats.get(rule, 0)}")
    inf = inference_jobs(jobs)
    lines.append(f"inference jobs planned: {len(inf)}")
    for j in sorted(inf, key=job_id):
        w = j.get("wildcards", {})
        run = w.get("run_id", w.get("env_id", "?"))
        lines.append(f"  {j['rule']}  {run.split('/')[0]}  {run}:{w.get('init_time', '?')}  "
                     f"[{', '.join(f'{k}={v}' for k, v in j.get('resources', {}).items() if k in ('gres', 'gpus', 'slurm_partition', 'runtime'))}]")
    found = sorted(job_id(j) for j in inf)
    if len(found) != len(set(found)):
        ok = False
        lines.append(f"REFUSED: duplicate inference ids {found}")
    if expect_ids is not None:
        want = sorted(set(expect_ids))
        lines.append(f"expected ids ({len(want)}): {want}")
        extra, missing = sorted(set(found) - set(want)), sorted(set(want) - set(found))
        if extra or missing:
            ok = False
            lines.append(f"REFUSED: unplanned inference jobs {extra}; expected but not planned {missing}")
    else:
        lines.append(f"expected count: {expect_n}")
        if len(found) != expect_n:
            ok = False
            lines.append(f"REFUSED: {len(found)} inference jobs planned, {expect_n} expected")
    sco = scoring_jobs(jobs)
    per_run: dict[str, int] = {}
    for j in sco:
        per_run[run_of(j)] = per_run.get(run_of(j), 0) + 1
    lines.append(f"scoring jobs planned: {len(sco)} {dict(sorted(per_run.items()))}")
    if expect_scorings is not None:
        lines.append(f"expected scoring jobs: {expect_scorings}")
        if len(sco) != expect_scorings:
            ok = False
            lines.append(f"REFUSED: {len(sco)} scoring jobs planned, {expect_scorings} expected")
    if only_runs is not None:
        lines.append(f"allowed runs: {only_runs}")
        other = sorted({run_of(j) for j in inf + sco if not any(fnmatch.fnmatchcase(run_of(j), g) for g in only_runs)})
        if other:
            ok = False
            lines.append(f"REFUSED: forecast or scoring jobs for runs that are not allowed: {other}")
    for what, group in (("inference", inf), ("scoring", sco)):
        done = [f for j in group for f in existing_outputs(j)]
        if done:
            ok = False
            lines.append(f"REFUSED: {len(done)} finished {what} result(s) would be redone, e.g. {sorted(done)[:3]}")
    lines.append("MATCH" if ok else "NOT SUBMITTED")
    return ok, lines


def results_dir(jobs: list[dict]) -> Path | None:
    for j in jobs:
        if j["rule"] == "experiment_config" and j.get("output", "").endswith("config.yaml"):
            return Path(j["output"]).parent
    return None


class EnvCheckError(RuntimeError):
    pass


def config_venvs(node) -> set[str]:
    """Every `inference_venv` value anywhere in the config."""
    if isinstance(node, dict):
        own = {str(node["inference_venv"])} if node.get("inference_venv") else set()
        return own.union(*(config_venvs(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(config_venvs(v) for v in node))
    return set()


def recorded_env_shas(out_root: Path, venv: str) -> dict[str, str]:
    """{venv_check.json path: env_sha256} of every env id recorded for this venv."""
    from evalml.env_identity import env_sha256_of_probe

    out = {}
    for f in sorted((out_root / "data/runs").glob("*/venv_check.json")):
        rec = json.loads(f.read_text())
        if os.path.realpath(rec.get("venv_realpath") or rec.get("venv") or "") == os.path.realpath(venv):
            out[str(f)] = rec.get("env_sha256") or env_sha256_of_probe(rec)
    return out


def check_envs(cfg: dict, expect: str | None, frozen: Path | None, probe) -> list[str]:
    """Report lines; EnvCheckError on any mismatch, or when a venv has nothing to be compared with."""
    from evalml.gate import load_frozen
    from evalml.plugin_guard import DEFAULT_CANONICAL_DIR, validate

    venvs = sorted(config_venvs(cfg))
    if expect is not None and not re.fullmatch(r"[0-9a-f]{64}", expect):
        raise EnvCheckError(f"--expect-env-sha256 {expect!r} is not a full sha256")
    if not venvs:
        if expect is not None or frozen is not None:
            raise EnvCheckError("--expect-env-sha256/--gate given, but the config has no inference_venv")
        return ["env check: no inference_venv in the config"]
    if expect is not None and len(venvs) > 1:
        raise EnvCheckError(f"--expect-env-sha256 is ambiguous: the config has {len(venvs)} venvs {venvs}")
    out_root = Path((cfg.get("locations") or {}).get("output_root") or "output")
    gate = {f"frozen gate {frozen}": load_frozen(frozen)["env_sha256"]} if frozen is not None else {}
    lines = []
    for venv in venvs:
        rep = probe(venv)
        validate(rep, cfg.get("canonical_plugin_dir") or DEFAULT_CANONICAL_DIR)
        have = rep["env_sha256"]
        lines.append(f"env_sha256={have}  venv={venv}")
        records = recorded_env_shas(out_root, venv)
        refs = {**records, **gate, **({"--expect-env-sha256": expect} if expect else {})}
        if not refs:
            raise EnvCheckError(f"{venv}: env_sha256={have}, but no venv_check.json records it yet; pass the agreed "
                                f"value with --expect-env-sha256 to seed the first record")
        bad = {k: v for k, v in refs.items() if v != have}
        if bad:
            raise EnvCheckError(f"{venv}: env_sha256={have} differs from {bad}")
        lines += [f"  equals {k}" for k in refs]
        if not records:
            lines.append("  no venv_check.json for this venv yet: first record seeded by " + ", ".join(refs))
    return lines


def batch_lines(cfg: dict, n_inits: int | None = None) -> list[str]:
    b = (cfg.get("profile") or {}).get("inference_batch")
    if not b:
        return ["inference batching: none, one Slurm job per init"]
    n = b["inits_per_job"]
    return [f"inference batching: up to {n} inits per Slurm job, one process per member; at most {batch_cap(cfg)} such job(s) in the queue at any time"
            + (f"; {n_inits} inits need at least {-(-n_inits // n)} Slurm jobs" if n_inits is not None else "")]


def batch_cap(cfg: dict) -> int:
    """Most batch Slurm jobs at once, as the rule computes it: global GPU limit // GPUs per job (one per member, at most 4)."""
    gpus = int((((cfg.get("profile") or {}).get("global_resources")) or {}).get("gpus") or 1)
    per_job = min(min((m or 1 for m in config_members(cfg)), default=1), 4)
    return max(1, gpus // per_job)


def config_members(cfg: dict) -> list:
    """Ensemble size of every run in the config (None for a deterministic run)."""
    return [(m.get("ensemble") or {}).get("members") for r in cfg.get("runs") or [] for m in r.values() if isinstance(m, dict) and "checkpoint" in m]


def build_command(configfile: Path, target: str, cores: int, extra: list[str]) -> list[str]:
    from evalml.cli import _base_snakemake_command, load_yaml
    from evalml.config import ConfigModel

    config = ConfigModel.model_validate(load_yaml(configfile))
    return _base_snakemake_command(config, configfile, cores) + [target] + list(extra)


def main(argv: list[str] | None = None, run=subprocess.run, build=build_command, probe=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="submit_guarded", description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--expect-inference", type=int, metavar="N")
    g.add_argument("--expect-inits", metavar="IDS|@FILE")
    ap.add_argument("--expect-env-sha256", metavar="SHA", default=None,
                    help="env_sha256 the config's inference_venv must have; required while no venv_check.json records it")
    ap.add_argument("--gate", action="store_true", help="also compare with the frozen gate record")
    ap.add_argument("--frozen", type=Path, default=None, help="with --gate: record path (default eval/diag/gate_frozen.json)")
    ap.add_argument("--max-batch-jobs", type=int, default=1, metavar="N", help="with inference batching: most Slurm jobs at once")
    ap.add_argument("--expect-members", type=int, default=None, metavar="N", help="ensemble size every run must have")
    ap.add_argument("--expect-scorings", type=int, default=None, metavar="N", help="number of scoring jobs that must be planned")
    ap.add_argument("--only-runs", default=None, metavar="GLOB[,GLOB...]", help="run ids that may have forecast or scoring jobs")
    ap.add_argument("--target", default="experiment_all")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--check-dir", type=Path, default=None, help="where to write submit_check.txt (default: from the plan)")
    ap.add_argument("--plan-only", action="store_true",
                    help="dry-run and check only, never submit (exit 0 on a match, 3 otherwise)")
    ap.add_argument("configfile", type=Path)
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return EXIT_REFUSED  # a missing/invalid --expect-* flag refuses: nothing submitted
    if a.expect_inference is not None and a.expect_inference < 0:
        print("REFUSED: --expect-inference must be >= 0", file=sys.stderr)
        return EXIT_REFUSED
    if any(x in ("-n", "--dry-run", "--dryrun") for x in extra):
        print("REFUSED: pass no dry-run flag; the wrapper dry-runs itself", file=sys.stderr)
        return EXIT_REFUSED
    try:
        expect_ids = read_expected_ids(a.expect_inits) if a.expect_inits is not None else None
    except (OSError, ValueError) as e:
        print(f"REFUSED: --expect-inits: {e}", file=sys.stderr)
        return EXIT_REFUSED

    if a.frozen is not None and not a.gate:
        print("REFUSED: --frozen needs --gate", file=sys.stderr)
        return EXIT_REFUSED
    from evalml import checkpoint_manifest
    from evalml.gate import DEFAULT_FROZEN, GateError
    from evalml.plugin_guard import PluginGuardError, probe_venv

    try:
        cfg = yaml.safe_load(a.configfile.read_text()) or {}
        env_lines = check_envs(cfg, a.expect_env_sha256, (a.frozen or DEFAULT_FROZEN) if a.gate else None,
                               probe or probe_venv)
    except (EnvCheckError, GateError, PluginGuardError, OSError, ValueError, KeyError, yaml.YAMLError,
            subprocess.SubprocessError) as e:
        print(f"REFUSED before the dry-run: env check: {e}", file=sys.stderr)
        return EXIT_REFUSED
    if a.gate and (cfg.get("profile") or {}).get("inference_batch"):
        print("REFUSED: --gate with profile.inference_batch: gate rows run one init per job", file=sys.stderr)
        return EXIT_REFUSED
    if (cfg.get("profile") or {}).get("inference_batch") and batch_cap(cfg) > a.max_batch_jobs:
        print(f"REFUSED: the config allows {batch_cap(cfg)} batch jobs at once, --max-batch-jobs is {a.max_batch_jobs}", file=sys.stderr)
        return EXIT_REFUSED
    members = config_members(cfg)
    if a.expect_members is not None and (not members or set(members) != {a.expect_members}):
        print(f"REFUSED: --expect-members {a.expect_members}, the config's runs have {members}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        env_lines += checkpoint_manifest.check_config(cfg, checkpoint_manifest.PROJECT)
    except (checkpoint_manifest.CheckpointManifestError, OSError) as e:
        print(f"REFUSED before the dry-run: checkpoint check: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print("\n".join(env_lines), flush=True)

    cmd = build(a.configfile, a.target, a.cores, extra)
    dry = cmd + ["--dry-run"]
    r = run(dry, capture_output=True, text=True)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        print(out[-4000:], file=sys.stderr)
        print(f"REFUSED: dry-run failed (rc {r.returncode})", file=sys.stderr)
        return EXIT_REFUSED
    try:
        jobs, stats = parse_dryrun(out)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    only_runs = [x.strip() for x in a.only_runs.split(",") if x.strip()] if a.only_runs is not None else None
    ok, lines = check(jobs, stats, a.expect_inference, expect_ids, a.expect_scorings, only_runs)
    if ok:
        lines[-1] = "MATCH: plan only, NOT submitted (--plan-only)" if a.plan_only else "MATCH: submitting"
    head = [f"submit_guarded {datetime.now().isoformat(timespec='seconds')} user={os.environ.get('USER', '?')}",
            f"cwd: {Path.cwd()}", f"dry-run: {shlex.join(dry)}", f"command: {shlex.join(cmd)}",
            f"jobs planned: {len(jobs)} {dict(sorted(stats.items()))}"]
    batching = [f"members per run: {members}"] + batch_lines(cfg, len(inference_jobs(jobs)))
    text = "\n".join(head + env_lines + batching + lines) + "\n"
    print(text, end="")
    dest = a.check_dir or ((results_dir(jobs) / "provenance") if results_dir(jobs) else None)
    paths = []
    if dest is not None and not a.plan_only:  # a plan is not a submission: keep it out of the results
        dest.mkdir(parents=True, exist_ok=True)
        paths.append(dest / "submit_check.txt")
    log_dir = Path("output/provenance/submit_checks")
    log_dir.mkdir(parents=True, exist_ok=True)
    paths.append(log_dir / f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{a.configfile.stem}.txt")
    for p in paths:
        p.write_text(text)
    if not ok:
        return EXIT_REFUSED
    if a.plan_only:
        return 0
    env = dict(os.environ)
    env["EVALML_SUBMIT_CHECK"] = str(paths[-1].resolve())
    if env.get("SCRATCH") and not env.get("UV_CACHE_DIR"):
        env["UV_CACHE_DIR"] = str(Path(env["SCRATCH"]) / ".cache" / "uv")
    Path(".evalml_snakemake_cmd.txt").write_text(shlex.join(cmd) + "\n")
    return run(cmd, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
