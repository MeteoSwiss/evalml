"""Unit tests for evalml.submit_guard (board 1065): mocked dry-run output, no Slurm, no snakemake."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from evalml.submit_guard import EXIT_REFUSED, main, parse_dryrun

RUN = "forecaster-stormy-plateau-2a79/94dc"


def _block(rule, jobid, wildcards="", resources="tmpdir=<TBD>", output="x"):
    w = f"    wildcards: {wildcards}\n" if wildcards else ""
    return (f"[Wed Dec 23 00:06:25 2026]\nrule {rule}:\n    input: a\n    output: {output}\n    jobid: {jobid}\n"
            f"    reason: Missing output files: x\n{w}    resources: {resources}\n")


def _exec(jobid, init, gpus=2, run=RUN):
    return _block("inference_execute", jobid, f"run_id={run}, init_time={init}",
                  f"tmpdir=<TBD>, slurm_partition=short-shared, gres=gpu:{gpus}, ntasks=1, gpus={gpus}")


def _stats(counts):
    rows = "".join(f"{r:<30}{n:>5}\n" for r, n in counts.items())
    return f"Job stats:\njob                       count\n------------------------  -------\n{rows}total {sum(counts.values())}\n"


def _plan(execs, extra_blocks=(), extra_counts=None):
    """A dry-run text with an experiment_config job, the given inference_execute inits and more."""
    blocks = [_block("experiment_config", 1, output="output/results/20261223_x_ab12/config.yaml")]
    blocks += [_exec(10 + i, init) for i, init in enumerate(execs)]
    blocks += list(extra_blocks)
    counts = {"experiment_config": 1}
    if execs:
        counts["inference_execute"] = len(execs)
    counts.update(extra_counts or {})
    s = _stats(counts)
    return "Building DAG of jobs...\n" + s + "".join(blocks) + s + "This was a dry-run (flag -n).\n"


class FakeRun:
    def __init__(self, dry_text, rc=0):
        self.dry_text, self.rc, self.calls = dry_text, rc, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if "--dry-run" in cmd:
            return SimpleNamespace(returncode=self.rc, stdout=self.dry_text, stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    @property
    def submitted(self):
        return [c for c in self.calls if "--dry-run" not in c]


def _build(configfile, target, cores, extra):
    return ["snakemake", "--configfile", str(configfile), "--cores", str(cores), target] + list(extra)


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.yaml").write_text("{}\n")


def _main(args, dry_text):
    fr = FakeRun(dry_text)
    i = args.index("--") if "--" in args else len(args)
    rc = main(args[:i] + ["cfg.yaml"] + args[i:], run=fr, build=_build)
    return rc, fr


def test_count_match_submits_and_writes_check(tmp_path):
    rc, fr = _main(["--expect-inference", "2"], _plan(["202503031200", "202503201200"]))
    assert rc == 0 and len(fr.submitted) == 1 and "--dry-run" not in fr.submitted[0]
    txt = (tmp_path / "output/results/20261223_x_ab12/provenance/submit_check.txt").read_text()
    assert "inference jobs planned: 2" in txt and "MATCH: submitting" in txt
    assert f"inference_execute  forecaster-stormy-plateau-2a79  {RUN}:202503031200" in txt
    assert list((tmp_path / "output/provenance/submit_checks").glob("*_cfg.txt"))


def test_extra_inference_job_refuses():
    rc, fr = _main(["--expect-inference", "1"], _plan(["202503031200", "202503201200"]))
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_missing_inference_job_refuses():
    rc, fr = _main(["--expect-inference", "3"], _plan(["202503031200", "202503201200"]))
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_zero_with_unplanned_inference_refuses():
    rc, fr = _main(["--expect-inference", "0"], _plan(["202503031200"]))
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_zero_scoring_only_submits():
    plan = _plan([], [_block("inference_ic_check", 20, f"run_id={RUN}, init_time=202503031200")],
                 {"inference_ic_check": 1})
    rc, fr = _main(["--expect-inference", "0"], plan)
    assert rc == 0 and len(fr.submitted) == 1


def test_missing_expect_flag_refuses():
    rc, fr = _main([], _plan([]))
    assert rc == EXIT_REFUSED and fr.calls == []  # not even the dry-run


def test_both_expect_flags_refuse():
    rc, fr = _main(["--expect-inference", "1", "--expect-inits", f"{RUN}:202503031200"], _plan(["202503031200"]))
    assert rc == EXIT_REFUSED and fr.calls == []


def test_expect_inits_match_and_formats(tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text(f"# planned\n{RUN}:2025-03-03T12:00\n{RUN}:202503201200  # second\n")
    rc, fr = _main(["--expect-inits", f"@{f}"], _plan(["202503031200", "202503201200"]))
    assert rc == 0 and len(fr.submitted) == 1


def test_expect_inits_wrong_init_refuses():
    rc, fr = _main(["--expect-inits", f"{RUN}:202503031200,{RUN}:202503121200"],
                   _plan(["202503031200", "202503201200"]))
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_expect_inits_wrong_run_refuses():
    rc, fr = _main(["--expect-inits", "forecaster-other-1234/94dc:202503031200"], _plan(["202503031200"]))
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_other_gpu_inference_rule_counts():
    gpu_block = _block("inference_forecaster_gpu", 30, f"run_id={RUN}, init_time=202503121200", "gres=gpu:1, gpus=1")
    plan = _plan(["202503031200"], [gpu_block], {"inference_forecaster_gpu": 1})
    assert _main(["--expect-inference", "1"], plan)[0] == EXIT_REFUSED
    assert _main(["--expect-inference", "2"], plan)[0] == 0


def test_cpu_inference_rules_do_not_count():
    blocks = [_block("inference_prepare_forecaster", 40, f"run_id={RUN}, init_time=202503031200"),
              _block("inference_venv_check", 41, "env_id=forecaster-stormy-plateau-2a79")]
    plan = _plan([], blocks, {"inference_prepare_forecaster": 1, "inference_venv_check": 1})
    assert _main(["--expect-inference", "0"], plan)[0] == 0


def test_parse_disagreeing_with_job_stats_refuses():
    plan = _plan(["202503031200"]).replace("inference_execute                 1", "inference_execute                 2", 1)
    rc, fr = _main(["--expect-inference", "1"], plan)
    assert rc == EXIT_REFUSED and fr.submitted == []


def test_failed_dry_run_refuses():
    fr = FakeRun("Error: boom", rc=1)
    assert main(["--expect-inference", "0", "cfg.yaml"], run=fr, build=_build) == EXIT_REFUSED
    assert fr.submitted == []


def test_dry_run_flag_in_extra_args_refuses():
    rc, fr = _main(["--expect-inference", "0", "--", "-n"], _plan([]))
    assert rc == EXIT_REFUSED


def test_same_args_used_for_dry_run_and_submit():
    rc, fr = _main(["--expect-inference", "1", "--cores", "8", "--", "--rerun-triggers", "mtime"], _plan(["202503031200"]))
    dry, real = fr.calls
    assert rc == 0 and dry == real + ["--dry-run"] and real[-2:] == ["--rerun-triggers", "mtime"]


def test_parse_dedupes_repeated_plan():
    jobs, stats = parse_dryrun(_plan(["202503031200"]) * 1)
    assert stats["inference_execute"] == 1 and sum(j["rule"] == "inference_execute" for j in jobs) == 1


def test_plan_only_never_submits(tmp_path):
    rc, fr = _main(["--plan-only", "--expect-inference", "1"], _plan(["202503031200"]))
    assert rc == 0 and fr.submitted == []
    assert not (tmp_path / "output/results/20261223_x_ab12/provenance/submit_check.txt").exists()
    (log,) = (tmp_path / "output/provenance/submit_checks").glob("*_cfg.txt")
    assert "plan only, NOT submitted" in log.read_text()
    assert _main(["--plan-only", "--expect-inference", "2"], _plan(["202503031200"]))[0] == EXIT_REFUSED


# --- env_sha256 before the dry-run (board 1155/1157/1211) ---
ENV_A, ENV_B = "a" * 64, "b" * 64


def _env_main(tmp_path, args, *, have=ENV_A, recorded=None, frozen=None, venv=True, extra_local=()):
    import hashlib
    import json

    v, d = tmp_path / "v", tmp_path / "local"
    d.mkdir(exist_ok=True)
    plug, harm = d / "vci_anemoi_inference.py", d / "vci_harmonise.py"
    run = {"forecaster": {"inference_venv": str(v)}} if venv else {"forecaster": {}}
    (tmp_path / "cfg.yaml").write_text(json.dumps({"runs": [run], "canonical_plugin_dir": str(d)}))
    for i, (path, sha) in enumerate(recorded or []):
        f = tmp_path / f"output/data/runs/env-{i}/venv_check.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({"venv": str(path or v), "env_sha256": sha}))
    if frozen:
        data = json.dumps({"env_sha256": frozen})
        (tmp_path / "frozen.json").write_text(data)
        (tmp_path / "frozen.json.sha256").write_text(hashlib.sha256(data.encode()).hexdigest() + "  frozen.json\n")

    def probe(venv_path):
        return {"venv": venv_path, "env_sha256": have, "retired_installed": [], "vci_harmonise_sha256": "c" * 64,
                "vci_harmonise_file": str(harm), "local_modules_error": None,
                "entry_points": [{"value": "vci_anemoi_inference:TestZHarmInput", "file": str(plug)}],
                "local_modules": {"vci_anemoi_inference": str(plug), "vci_harmonise": str(harm),
                                  **{n: str(d / f"{n}.py") for n in extra_local}}}

    fr = FakeRun(_plan(["202503031200"]))
    rc = main(["--expect-inference", "1", *args, "cfg.yaml"], run=fr, build=_build, probe=probe)
    return rc, fr


def _refused_before_dry_run(res):
    rc, fr = res
    return rc == EXIT_REFUSED and fr.calls == []


def test_env_equal_to_record_submits_and_is_logged(tmp_path, capsys):
    rc, fr = _env_main(tmp_path, [], recorded=[(None, ENV_A)])
    assert rc == 0 and len(fr.submitted) == 1
    assert f"env_sha256={ENV_A}" in capsys.readouterr().out
    txt = (tmp_path / "output/results/20261223_x_ab12/provenance/submit_check.txt").read_text()
    assert f"env_sha256={ENV_A}" in txt and "seeded" not in txt


def test_env_differing_from_any_record_refuses(tmp_path, capsys):
    assert _refused_before_dry_run(_env_main(tmp_path, [], recorded=[(None, ENV_A), (None, ENV_B)]))
    assert "differs from" in capsys.readouterr().err


def test_env_without_record_refuses_unless_expected(tmp_path, capsys):
    other = [("/some/other/venv", ENV_B)]  # another venv's record is no reference
    assert _refused_before_dry_run(_env_main(tmp_path, [], recorded=other))
    assert "--expect-env-sha256" in capsys.readouterr().err
    rc, fr = _env_main(tmp_path, ["--expect-env-sha256", ENV_A])
    assert rc == 0 and len(fr.submitted) == 1
    assert "seeded by --expect-env-sha256" in capsys.readouterr().out


def test_expected_env_must_match_even_with_a_record(tmp_path):
    assert _refused_before_dry_run(_env_main(tmp_path, ["--expect-env-sha256", ENV_B], recorded=[(None, ENV_A)]))


def test_expected_env_must_be_a_full_sha(tmp_path):
    assert _refused_before_dry_run(_env_main(tmp_path, ["--expect-env-sha256", ENV_A[:12]], recorded=[(None, ENV_A)]))


def test_gate_env_compared_with_frozen(tmp_path):
    args = ["--gate", "--frozen", str(tmp_path / "frozen.json")]
    assert _refused_before_dry_run(_env_main(tmp_path, args, recorded=[(None, ENV_A)], frozen=ENV_B))
    rc, fr = _env_main(tmp_path, args, frozen=ENV_A)
    assert rc == 0 and len(fr.submitted) == 1


def test_gate_without_or_with_edited_frozen_refuses(tmp_path):
    args = ["--gate", "--frozen", str(tmp_path / "frozen.json")]
    assert _refused_before_dry_run(_env_main(tmp_path, args, recorded=[(None, ENV_A)]))
    (tmp_path / "frozen.json").write_text("{}")
    (tmp_path / "frozen.json.sha256").write_text("0" * 64 + "  frozen.json\n")
    assert _refused_before_dry_run(_env_main(tmp_path, args))


def test_unhashed_local_module_refuses_before_dry_run(tmp_path):
    assert _refused_before_dry_run(_env_main(tmp_path, [], recorded=[(None, ENV_A)], extra_local=["run_guard"]))


def test_env_flags_without_a_venv_refuse(tmp_path):
    assert _refused_before_dry_run(_env_main(tmp_path, ["--expect-env-sha256", ENV_A], venv=False))
    assert _refused_before_dry_run(_env_main(tmp_path, ["--gate"], venv=False))


# --- inference batching and members (board 1406-1410) ---
def _batch_cfg(tmp_path, batch, members=10, gpus=4):
    f = tmp_path / "b.yaml"
    prof = "profile:\n  inference_batch: {inits_per_job: 2}\n  global_resources: {gpus: " + str(gpus) + "}\n" if batch else "profile: {}\n"
    f.write_text(prof + f"runs:\n  - forecaster:\n      checkpoint: /store_new/x.ckpt\n      ensemble: {{members: {members}, seed: 0}}\n")
    return f


def test_batching_is_reported_and_inits_are_still_counted(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = FakeRun(_plan(["202503030000", "202503031200", "202503040000"]))
    args = ["--expect-members", "10", "--check-dir", str(tmp_path / "chk"), str(_batch_cfg(tmp_path, True))]
    assert main(["--expect-inference", "3", *args], run=run, build=_build) == 0
    text = (tmp_path / "chk/submit_check.txt").read_text()
    assert "up to 2 inits per Slurm job" in text and "at most 1 such job(s)" in text and "3 inits need at least 2 Slurm jobs" in text and "members per run: [10]" in text
    assert main(["--expect-inference", "2", *args], run=FakeRun(_plan(["202503030000", "202503031200", "202503040000"])), build=_build) == EXIT_REFUSED


def test_wrong_member_count_refuses(tmp_path, capsys):
    run = FakeRun(_plan(["202503030000"]))
    assert main(["--expect-inference", "1", "--expect-members", "10", str(_batch_cfg(tmp_path, False, 5))], run=run, build=_build) == EXIT_REFUSED
    assert run.calls == [] and "--expect-members 10" in capsys.readouterr().err


def test_gate_rows_are_never_batched(tmp_path, capsys, monkeypatch):
    import evalml.submit_guard as sg

    monkeypatch.setattr(sg, "check_envs", lambda *a: [])
    run = FakeRun(_plan(["202503030000"]))
    assert main(["--expect-inference", "1", "--gate", str(_batch_cfg(tmp_path, True))], run=run, build=_build) == EXIT_REFUSED
    assert run.calls == [] and "one init per job" in capsys.readouterr().err


def test_more_than_one_batch_job_needs_the_flag(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg, run = str(_batch_cfg(tmp_path, True, gpus=8)), FakeRun(_plan(["202503030000"]))
    assert main(["--expect-inference", "1", cfg], run=run, build=_build) == EXIT_REFUSED and run.calls == []
    assert "allows 2 batch jobs at once" in capsys.readouterr().err
    assert main(["--expect-inference", "1", "--max-batch-jobs", "2", cfg], run=run, build=_build) == 0


def _score(jobid, init, rule="verification_metrics", key="run_id", run=RUN):
    return _block(rule, jobid, f"{key}={run}, init_time={init}", output=f"output/data/runs/{run}/{init}/verif_ab.nc")


def test_scorings_are_counted_and_can_be_expected(capsys):
    blocks = [_score(50, "202503031200"), _score(51, "202503041800"),
              _score(52, "202503031200", "verification_metrics_baseline", "baseline_id", "ICON-CH2")]
    plan = _plan([], blocks, {"verification_metrics": 2, "verification_metrics_baseline": 1})
    for args, ok in (([], True), (["--expect-scorings", "3"], True), (["--expect-scorings", "2"], False)):
        rc, fr = _main(["--expect-inference", "0", *args], plan)
        assert (rc, len(fr.submitted)) == ((0, 1) if ok else (EXIT_REFUSED, 0))
        assert "scoring jobs planned: 3 {'ICON-CH2': 1, 'forecaster-stormy-plateau-2a79/94dc': 2}" in capsys.readouterr().out


@pytest.mark.parametrize("what", ["scoring", "inference"])
def test_finished_result_is_never_redone(tmp_path, capsys, what):
    """Refused although the counts are the expected ones."""
    if what == "scoring":
        plan = _plan([], [_score(50, "202503031200")], {"verification_metrics": 1})
        args, done = ["--expect-inference", "0", "--expect-scorings", "1"], f"output/data/runs/{RUN}/202503031200/verif_ab.nc"
    else:
        plan = _plan(["202503031200"]).replace("output: x\n    jobid: 10", "output: output/logs/a.ok, output/logs/b\n    jobid: 10")
        args, done = ["--expect-inference", "1"], "output/logs/a.ok"
    assert _main(args, plan)[0] == 0
    (tmp_path / done).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / done).touch()
    rc, fr = _main(args, plan)
    assert rc == EXIT_REFUSED and not fr.submitted
    assert f"REFUSED: 1 finished {what} result(s) would be redone" in capsys.readouterr().out


@pytest.mark.parametrize("globs, ok", [(f"{RUN},forecaster-p2-*", True), ("forecaster-stormy-plateau-*", True), ("forecaster-p2-*", False), ("", False)])
def test_only_allowed_runs_may_have_jobs(capsys, globs, ok):
    for plan, n in ((_plan(["202503031200"]), "1"), (_plan([], [_score(50, "202503031200")], {"verification_metrics": 1}), "0")):
        rc, fr = _main(["--expect-inference", n, "--only-runs", globs], plan)
        assert (rc, len(fr.submitted)) == ((0, 1) if ok else (EXIT_REFUSED, 0))
        assert (f"not allowed: ['{RUN}']" in capsys.readouterr().out) is not ok
