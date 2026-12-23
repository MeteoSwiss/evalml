# ----------------------------------------------------- #
# INFERENCE WORKFLOW                                    #
# ----------------------------------------------------- #

import os
from pathlib import Path
from datetime import datetime


rule inference_get_checkpoint:
    output:
        checkpoint=OUT_ROOT / "data/runs/{env_id}/inference-last.ckpt",
        metadata=OUT_ROOT / "data/runs/{env_id}/anemoi.json",
    log:
        OUT_ROOT / "logs/inference_prepare_checkpoint/{env_id}.log",
    localrule: True
    params:
        checkpoint=lambda wc: ENV_CONFIGS[wc.env_id]["checkpoint"],
        checkpoint_type=lambda wc: _checkpoint_uri_type(
            ENV_CONFIGS[wc.env_id]["checkpoint"]
        ),
        checkpoint_is_registry=lambda wc: "/models/"
        in ENV_CONFIGS[wc.env_id]["checkpoint"],
    shell:
        r"""
        (
            mkdir -p $(dirname {output.checkpoint})
            if [ "{params.checkpoint_type}" = "mlflow" ]; then
                if [ "{params.checkpoint_is_registry}" = "True" ]; then
                    python workflow/scripts/inference_get_checkpoint_mlflow.py {params.checkpoint} --output {output.checkpoint}
                    echo "Downloaded checkpoint from MLFlow model registry: {output.checkpoint}"
                else
                    ln -s $(python workflow/scripts/inference_get_checkpoint_mlflow.py {params.checkpoint}) {output.checkpoint}
                    echo "Located checkpoint from MLFlow log."
                    echo "Created symlink: {output.checkpoint} -> $(readlink {output.checkpoint})"
                fi
            elif [ "{params.checkpoint_type}" = "huggingface" ]; then
                repo_id=$(python -c "import re; print(re.search(r'huggingface\.co/([^/]+/[^/]+)', '{params.checkpoint}').group(1))")
                file_path=$(python -c "import re; print(re.search(r'huggingface\.co/[^/]+/[^/]+/(?:blob|resolve)/[^/]+/(.*)', '{params.checkpoint}').group(1))")
                cp $(uvx hf download --quiet $repo_id $file_path) {output.checkpoint}
                echo "Copied checkpoint from HuggingFace: {output.checkpoint}"
            elif [ "{params.checkpoint_type}" = "local" ]; then
                ln -s {params.checkpoint} {output.checkpoint}
                echo "Created symlink: {output.checkpoint} -> $(readlink {output.checkpoint})"
            else
                echo "Unknown checkpoint type: {params.checkpoint_type}"
            fi
            anemoi-utils metadata --dump --json {output.checkpoint} >{output.metadata}
            echo "Extracted metadata from checkpoint: {output.metadata}"
        ) >{log} 2>&1
        """


# improve_varda-crps checkpoint denylist (evalml.checkpoint_denylist, config/denylist_checkpoints.yaml):
# refuse a checkpoint BEFORE inference if it, or any ancestor (fork_run_id / warm_start / parent_uuid,
# walked upward only), is denylisted by run id, uuid, file sha256 or path. Metadata and hash only.
rule inference_denylist_check:
    input:
        "src/evalml/checkpoint_denylist.py",
        denylist="config/denylist_checkpoints.yaml",
        checkpoint=rules.inference_get_checkpoint.output.checkpoint,
        metadata=rules.inference_get_checkpoint.output.metadata,
    output:
        OUT_ROOT / "data/runs/{env_id}/denylist_check.json",
    log:
        OUT_ROOT / "logs/inference_denylist_check/{env_id}.log",
    localrule: True
    run:
        import json
        from pathlib import Path
        from evalml.checkpoint_denylist import (
            check_checkpoint,
            load_denylist,
            sha256_file,
        )

        dl = load_denylist(input.denylist)
        with open(input.metadata) as mf:
            meta = json.load(mf)
        ckpt = Path(input.checkpoint).resolve()
        sha = sha256_file(ckpt)
        with open(log[0], "w") as fh:
            fh.write(f"checkpoint {ckpt}\nsha256 {sha}\n")
            report = check_checkpoint(meta, dl, file_sha256=sha, checkpoint_path=str(ckpt))
            fh.write(json.dumps(report, indent=1, default=str) + "\n")
            fh.write(f"PASS: {wildcards.env_id} not denylisted\n")
        report["denylist_sha256"] = sha256_file(input.denylist)
        with open(output[0], "w") as fh:
            json.dump(report, fh, indent=1, default=str)


# inference_venv runs (evalml.plugin_guard): probe the existing venv with its own interpreter and fail
# closed unless it carries exactly the canonical test-zharm plugin (one entry point,
# vci_anemoi_inference:TestZHarmInput, module under <ws>/packages/local/, retired copy absent).
# The venv is also probed and validated at every workflow load (common.smk), so a venv changed since
# this record was written fails before any job; the record itself does not re-trigger finished runs.
rule inference_venv_check:
    input:
        "src/evalml/plugin_guard.py",
        metadata=OUT_ROOT / "data/runs/{env_id}/anemoi.json",
    output:
        OUT_ROOT / "data/runs/{env_id}/venv_check.json",
    log:
        OUT_ROOT / "logs/inference_venv_check/{env_id}.log",
    localrule: True
    params:
        venv=lambda wc: ENV_CONFIGS[wc.env_id]["inference_venv"],
        canonical_dir=lambda wc: config.get("canonical_plugin_dir")
        or "/scratch/mch/cosuna/varda-crps-improve/ws/packages/local",
    run:
        import json
        from evalml.plugin_guard import probe_venv, validate

        rep = probe_venv(params.venv)
        with open(log[0], "w") as fh:
            fh.write(json.dumps(rep, indent=1) + "\n")
            rep["plugin"] = validate(rep, params.canonical_dir)
            with open(input.metadata) as mf:
                want = json.load(mf).get("provenance_training", {}).get("python")
            rep["checkpoint_python"] = want
            mm = lambda v: ".".join(str(v).split(".")[:2])
            if want and mm(rep["python_version"]) != mm(want):
                fh.write(f"WARNING: venv python {rep['python_version']} vs checkpoint python {want}\n")
            fh.write(f"PASS: {params.venv} has the canonical test-zharm plugin: {rep['plugin']}\n")
        with open(output[0], "w") as fh:
            json.dump(rep, fh, indent=1)


# Identity of the environment a run's outputs came from (evalml.env_identity): the first-seen
# venv_check.json for inference_venv envs, the requirements.txt the squashfs was built from otherwise.
# Aggregates and dashboard rows carry it, keyed by (env_id, run_hash).
rule inference_env_record:
    input:
        "src/evalml/env_identity.py",
        record=lambda wc: ancient(
            OUT_ROOT
            / f"data/runs/{wc.env_id}/{'venv_check.json' if ENV_CONFIGS[wc.env_id].get('inference_venv') else 'requirements.txt'}"
        ),
    output:
        OUT_ROOT / "data/runs/{env_id}/env_record.json",
    localrule: True
    params:
        venv=lambda wc: ENV_CONFIGS[wc.env_id].get("inference_venv"),
    run:
        import json
        from evalml.env_identity import env_record

        rec = env_record(Path(input.record).parent, wildcards.env_id, params.venv)
        with open(output[0], "w") as fh:
            json.dump(rec, fh, indent=1)


def _inference_env_input(wc):
    env_id = RUN_CONFIGS[wc.run_id]["env_id"]
    if RUN_CONFIGS[wc.run_id].get("inference_venv"):
        # guard record, not data (the venv itself is re-probed at every workflow load, common.smk)
        return ancient(OUT_ROOT / f"data/runs/{env_id}/venv_check.json")
    return OUT_ROOT / f"data/runs/{env_id}/venv.squashfs"


# Generate a requirements.txt that contains the information needed
# to set up a virtual environment for inference of a specific checkpoint.
# The list of dependencies is taken from the checkpoint's MLFlow run metadata,
# and additional dependencies can be specified under a run entry in the main
# config file.
rule inference_extract_requirements:
    input:
        metadata=OUT_ROOT / "data/runs/{env_id}/anemoi.json",
        script="workflow/scripts/inference_extract_requirements.py",
    output:
        requirements=OUT_ROOT / "data/runs/{env_id}/requirements.txt",
    log:
        OUT_ROOT / "logs/inference_extract_checkpoint_requirements/{env_id}.log",
    localrule: True
    params:
        extra_requirements=lambda wc: ",".join(
            ENV_CONFIGS[wc.env_id].get("extra_requirements", [])
        ),
    shell:
        """
        (
            echo "[$(date)] Starting requirement extraction..."
            python {input.script} {input.metadata} \
                --overrides "{params.extra_requirements}" >{output.requirements}
            echo "[$(date)] Extracted requirements from metadata: {output.requirements}"
            echo $(cat {output.requirements})
        ) >{log} 2>&1
        """


# Prepare the inference environment for a specific checkpoint. The venv is built
# in /dev/shm (RAM) to avoid heavy IO on the parallel filesystem, then squashed
# to a .squashfs image tracked directly as the rule output.
# See https://docs.cscs.ch/guides/storage/#python-virtual-environments-with-uenv.
rule inference_prepare_env:
    input:
        metadata=OUT_ROOT / "data/runs/{env_id}/anemoi.json",
        requirements=OUT_ROOT / "data/runs/{env_id}/requirements.txt",
    output:
        image=OUT_ROOT / "data/runs/{env_id}/venv.squashfs",
    log:
        OUT_ROOT / "logs/inference_prepare_env/{env_id}.log",
    localrule: True
    shell:
        """
        (
            VENV_DIR=$(mktemp -d /dev/shm/evalml_XXXXXXXX)
            trap "rm -rf $VENV_DIR" EXIT
            VENV=$VENV_DIR/.venv

            PYTHON_VERSION=$(cat {input.metadata} | jq -r ".provenance_training.python")
            echo "[$(date)] Creating virtual environment with Python $PYTHON_VERSION in RAM (/dev/shm)..."
            uv venv --managed-python --python $PYTHON_VERSION --relocatable --link-mode=copy $VENV
            source $VENV/bin/activate

            echo "[$(date)] Installing requirements from {input.requirements}..."
            uv pip install -r {input.requirements}

            echo "[$(date)] Compiling Python bytecode..."
            python -m compileall -j 8 -o 0 -o 1 -o 2 $VENV/lib/python*/site-packages
            echo "[$(date)] Testing that eccodes is working..."
            if ! python -c "import eccodes" &>/dev/null; then
                echo "[$(date)] ERROR: eccodes is not installed correctly in the virtual environment."
                exit 1
            fi

            echo "[$(date)] Creating squashfs image from RAM-based venv..."
            mksquashfs $(realpath $VENV) {output.image} -no-recovery -noappend -Xcompression-level 3
            echo "[$(date)] Squashfs image created at {output.image}"
        ) >{log} 2>&1
        """


# Create a zipped directory that, when extracted, can be used as a sandbox
# for running inference jobs for a specific checkpoint. Its main purpose is
# to serve as a development environment for anemoi-inference and to facilitate
# sharing with external collaborators.
rule inference_create_sandbox:
    input:
        script="workflow/scripts/inference_create_sandbox.py",
        checkpoint=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/inference-last.ckpt",
        requirements=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/requirements.txt",
        config=lambda wc: Path(RUN_CONFIGS[wc.run_id]["config"]).resolve(),
        readme_template="resources/inference/sandbox/readme.md.jinja2",
    output:
        sandbox=OUT_ROOT / "data/runs/{run_id}/sandbox.zip",
    log:
        OUT_ROOT / "logs/inference_create_inference_sandbox/{run_id}.log",
    localrule: True
    shell:
        """
        python {input.script} \
            --checkpoint {input.checkpoint} \
            --requirements {input.requirements} \
            --readme-template {input.readme_template} \
            --inference-config {input.config} \
            --output {output.sandbox} \
            >{log} 2>&1
        """


def get_resource(wc, field: str, default):
    """Fetch a resource field from the run config, or return the default."""
    rc = RUN_CONFIGS[wc.run_id]
    if rc["inference_resources"] is None:
        return default
    if isinstance(rc["inference_resources"], dict):
        return rc["inference_resources"].get(field, default) or default
    else:
        return getattr(rc["inference_resources"], field) or default


def get_ensemble(wc):
    """Ensemble settings ({"members": N, "seed": s}) of the run, or None."""
    return RUN_CONFIGS[wc.run_id].get("ensemble")


def get_ensemble_gpus(wc):
    """Number of members run at the same time (one GPU each) for an ensemble run."""
    ens = get_ensemble(wc)
    return get_resource(wc, "gpu", min(ens["members"], 4))


def get_execute_resource(wc, field: str, default, ensemble_default=None):
    """Resource of inference_execute. Ensemble runs use ``ensemble_default`` (a
    callable of the number of members, the GPU count and ``wc``) instead of the
    deterministic default; values set in ``inference_resources`` always win."""
    ens = get_ensemble(wc)
    if ens is None or ensemble_default is None:
        return get_resource(wc, field, default)
    return get_resource(
        wc, field, ensemble_default(ens["members"], get_ensemble_gpus(wc))
    )


def _ensemble_runtime_min(members: int, gpus: int) -> int:
    """Default runtime (minutes) of an ensemble: 20 min plus 10 min per wave of
    `gpus` members. A stormy-plateau member took ~1 min for 24 h of lead time,
    mostly loading the model."""
    return 20 + 10 * -(-members // gpus)


def get_leadtime(wc):
    """Get the lead time from the run config."""
    start, end, step = RUN_CONFIGS[wc.run_id]["steps"].split("/")
    return f"{end}h"


rule inference_prepare_forecaster:
    input:
        checkpoint=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/inference-last.ckpt",
        config=lambda wc: Path(RUN_CONFIGS[wc.run_id]["config"]).resolve(),
        holdout=lambda wc: holdout_dep(wc) if run_uses_holdout(wc.run_id) else [],
        # a guard, not data: it must exist (PASS) but its mtime must not re-trigger finished runs
        denylist=lambda wc: ancient(
            OUT_ROOT / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/denylist_check.json"
        ),
    output:
        config=Path(OUT_ROOT / "data/runs/{run_id}/{init_time}/config.yaml"),
        resources=directory(OUT_ROOT / "data/runs/{run_id}/{init_time}/resources"),
        grib_out_dir=directory(OUT_ROOT / "data/runs/{run_id}/{init_time}/grib"),
        okfile=OUT_ROOT / "logs/inference_prepare_forecaster/{run_id}-{init_time}.ok",
    log:
        OUT_ROOT / "logs/inference_prepare_forecaster/{run_id}-{init_time}.log",
    localrule: True
    params:
        lead_time=lambda wc: get_leadtime(wc),
        output_root=(OUT_ROOT / "data").resolve(),
        resources_root=Path("resources/inference").resolve(),
        holdout_workdir_name=HOLDOUT_WORKDIR_NAME,
        reftime_to_iso=lambda wc: datetime.strptime(
            wc.init_time, "%Y%m%d%H%M"
        ).strftime("%Y-%m-%dT%H:%M"),
        output_variables=lambda wc: RUN_CONFIGS[wc.run_id].get("output_variables"),
        is_candidate=lambda wc: RUN_CONFIGS[wc.run_id].get("_is_candidate", False),
        ensemble=lambda wc: RUN_CONFIGS[wc.run_id].get("ensemble"),
    script:
        "../scripts/inference_prepare.py"


def _get_forecaster_run_id(run_id):
    """Get the forecaster run ID from the RUN_CONFIGS."""
    return RUN_CONFIGS[run_id]["forecaster"]["run_id"]


# Prepare temporal downscaler for a specific run ID
rule inference_prepare_temporal_downscaler:
    input:
        checkpoint=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/inference-last.ckpt",
        config=lambda wc: Path(RUN_CONFIGS[wc.run_id]["config"]).resolve(),
        holdout=lambda wc: holdout_dep(wc) if run_uses_holdout(wc.run_id) else [],
        forecasts=lambda wc: (
            [
                OUT_ROOT
                / f"logs/inference_execute/{_get_forecaster_run_id(wc.run_id)}-{wc.init_time}.ok"
            ]
            if RUN_CONFIGS[wc.run_id].get("forecaster") is not None
            else []
        ),
    output:
        config=Path(OUT_ROOT / "data/runs/{run_id}/{init_time}/config.yaml"),
        resources=directory(OUT_ROOT / "data/runs/{run_id}/{init_time}/resources"),
        grib_out_dir=directory(OUT_ROOT / "data/runs/{run_id}/{init_time}/grib"),
        forecaster=directory(OUT_ROOT / "data/runs/{run_id}/{init_time}/forecaster"),
        okfile=touch(
            OUT_ROOT
            / "logs/inference_prepare_temporal_downscaler/{run_id}-{init_time}.ok"
        ),
    log:
        OUT_ROOT / "logs/inference_prepare_temporal_downscaler/{run_id}-{init_time}.log",
    localrule: True
    params:
        lead_time=lambda wc: get_leadtime(wc),
        output_root=(OUT_ROOT / "data").resolve(),
        resources_root=Path("resources/inference").resolve(),
        holdout_workdir_name=HOLDOUT_WORKDIR_NAME,
        reftime_to_iso=lambda wc: datetime.strptime(
            wc.init_time, "%Y%m%d%H%M"
        ).strftime("%Y-%m-%dT%H:%M"),
        output_variables=lambda wc: RUN_CONFIGS[wc.run_id].get("output_variables"),
        is_candidate=lambda wc: RUN_CONFIGS[wc.run_id].get("_is_candidate", False),
        forecaster_run_id=lambda wc: (
            "null"
            if RUN_CONFIGS[wc.run_id].get("forecaster") is None
            else _get_forecaster_run_id(wc.run_id)
        ),
    script:
        "../scripts/inference_prepare.py"


def _inference_routing_fn(wc):

    run_config = RUN_CONFIGS[wc.run_id]

    if run_config["model_type"] == "forecaster":
        input_path = f"logs/inference_prepare_forecaster/{wc.run_id}-{wc.init_time}.ok"
    elif run_config["model_type"] == "temporal_downscaler":
        input_path = (
            f"logs/inference_prepare_temporal_downscaler/{wc.run_id}-{wc.init_time}.ok"
        )
    else:
        raise ValueError(f"Unsupported model type: {run_config['model_type']}")

    return OUT_ROOT / input_path


rule inference_execute:
    input:
        okfile=_inference_routing_fn,
        image=_inference_env_input,
    output:
        okfile=OUT_ROOT / "logs/inference_execute/{run_id}-{init_time}.ok",
    log:
        OUT_ROOT / "logs/inference_execute/{run_id}-{init_time}.log",
    localrule: True
    resources:
        # ensembles longer than the 1h limit of short-shared go to normal-shared
        slurm_partition=lambda wc: get_execute_resource(
            wc,
            "slurm_partition",
            "short-shared",
            lambda n, k: (
                "short-shared"
                if _ensemble_runtime_min(n, k) <= 60
                else "normal-shared"
            ),
        ),
        cpus_per_task=lambda wc: get_execute_resource(
            wc, "cpus_per_task", 24, lambda n, k: 24 * k
        ),
        # ensembles: keep the request within one node (~446 GB)
        mem_mb_per_cpu=lambda wc: get_execute_resource(
            wc,
            "mem_mb_per_cpu",
            8000,
            lambda n, k: min(
                8000,
                440000
                // get_execute_resource(wc, "cpus_per_task", 24, lambda n, k: 24 * k),
            ),
        ),
        runtime=lambda wc: get_execute_resource(
            wc, "runtime", "40m", lambda n, k: f"{_ensemble_runtime_min(n, k)}m"
        ),
        gres=lambda wc: f"gpu:{get_execute_resource(wc, 'gpu',1, lambda n, k: k)}",
        ntasks=lambda wc: get_resource(wc, "tasks", 1),
        gpus=lambda wc: get_execute_resource(wc, "gpu", 1, lambda n, k: k),
    params:
        env_path=lambda wc, input: f"{Path(input.image).resolve()}",
        # inference_venv runs: no uenv mount, activate the existing venv itself
        venv=lambda wc: RUN_CONFIGS[wc.run_id].get("inference_venv") or "/user-environment",
        uenv_flag=lambda wc, input: (
            ""
            if RUN_CONFIGS[wc.run_id].get("inference_venv")
            else f"--uenv={Path(input.image).resolve()}:/user-environment"
        ),
        workdir=lambda wc: (
            OUT_ROOT / f"data/runs/{wc.run_id}/{wc.init_time}"
        ).resolve(),
        disable_local_definitions=lambda wc: RUN_CONFIGS[wc.run_id].get(
            "disable_local_eccodes_definitions", False
        ),
        # The pieces below render to the exact text of a deterministic run when
        # there is no ensemble; an ensemble run swaps in its member launcher.
        config_file=lambda wc: ("config.yaml" if get_ensemble(wc) is None else '"$1"'),
        cluster_gpus=lambda wc, resources: (
            resources.gpus if get_ensemble(wc) is None else 1
        ),
        seed_stmt=lambda wc: (
            ""
            if get_ensemble(wc) is None
            else 'import os, torch; os.environ.get("EVALML_SEED") and torch.manual_seed(int(os.environ["EVALML_SEED"])); '
        ),
        srun_cmd=lambda wc, resources: (
            "bash -c '_run_inference'"
            if get_ensemble(wc) is None
            else "bash {script} {gpus} {members} {seed} {logdir}".format(
                script=Path("workflow/scripts/inference_execute_members.sh").resolve(),
                gpus=resources.gpus,
                members=get_ensemble(wc)["members"],
                seed=get_ensemble(wc)["seed"],
                logdir=(
                    OUT_ROOT / f"logs/inference_execute/{wc.run_id}-{wc.init_time}"
                ).resolve(),
            )
        ),
        account_flag=lambda wc: (
            f"--account={config['profile']['default_resources']['slurm_account']}"
            if config["profile"]["default_resources"].get("slurm_account")
            else ""
        ),
        # profile.inference_batch: hand the init to a shared worker job (evalml.inference_batch)
        batch_inits=(config["profile"].get("inference_batch") or {}).get("inits_per_job", 1),
        batch_runtime=(config["profile"].get("inference_batch") or {}).get("runtime_min", 55),
        # never more worker jobs than unbatched jobs that fit into the global GPU limit
        batch_max_jobs=lambda wc, resources: max(
            1, config["profile"]["global_resources"]["gpus"] // max(1, resources.gpus)
            if isinstance(resources.gpus, int)
            else 1,
        ),
        batch_spool=(OUT_ROOT / "logs/inference_batches").resolve(),
    # fmt: off
    shell:
        """
        (
            set -euo pipefail

            cd {params.workdir}

            _run_inference() {{
                local VENV={params.venv}
                source "$VENV/bin/activate"

                if [ "{params.disable_local_definitions}" = "False" ]; then
                    export ECCODES_DEFINITION_PATH="$VENV/share/eccodes-cosmo-resources/definitions"
                fi

                # earthkit-data (>=1.0) sets ECCODES_ECKIT_GEO=1 on import, which leaks from the
                # Snakemake process into this job. With recent eccodeslib wheels it makes ecCodes
                # compute coordinates with eckit.geo, whose Gaussian latitudes differ in the last
                # bits from the datasets, so anemoi-inference fails to combine the input states.
                unset ECCODES_ECKIT_GEO

                CMD_ARGS=()

                # is GPU > 1, add parallel flag to CMD_ARGS and override automatic cluster detection
                if [ {params.cluster_gpus} -gt 1 ]; then
                    CMD_ARGS+=(runner.parallel.cluster=slurm)
                fi

                # Equivalent to `anemoi-inference run`, but imports pyproj before eccodes:
                # the eckitlib wheel bundles its own PROJ, which aborts at exit (double free)
                # if loaded before pyproj. See https://github.com/ecmwf/eckit/issues/354
                python -c 'import sys, importlib.util; importlib.util.find_spec("pyproj") and __import__("pyproj"); {params.seed_stmt}from anemoi.inference.__main__ import main; sys.argv[0] = "anemoi-inference"; sys.exit(main())' \
                    run {params.config_file} "${{CMD_ARGS[@]}}"
            }}
            export -f _run_inference

            # LOCAL PATCH (crps-foehn): submit with `sbatch --wait` instead of an interactive
            # `srun` from the login node. On Balfrin a queued srun allocation is revoked
            # after 10 s when it is granted later (SchedMain/SchedBackfill), apparently
            # because slurmctld cannot call back to srun on the login node; sbatch jobs
            # are not affected. The job script runs the same command as the srun did.
            printf "%s\\n" "#!/bin/bash" "set -euo pipefail" "{params.srun_cmd}" > inference_job.sh
            rc=0
            if [ {params.batch_inits} -gt 1 ]; then
                # The worker's environment is that of its first init: this script brings its own
                # folder, launcher function and output file, then runs the same inference_job.sh.
                {{
                    echo "cd '$PWD' && exec >inference_job.out 2>&1 || exit 1"
                    declare -f _run_inference
                    echo "export -f _run_inference"
                    echo "bash inference_job.sh"
                }} > inference_batch_item.sh
                rm -f inference_job.out
                python -m evalml.inference_batch --spool {params.batch_spool} --item inference_batch_item.sh \
                    --label {wildcards.run_id}:{wildcards.init_time} \
                    --inits-per-job {params.batch_inits} --runtime-min {params.batch_runtime} \
                    --max-jobs {params.batch_max_jobs} -- \
                    --job-name=anemoi-inference \
                    {params.uenv_flag} \
                    {params.account_flag} \
                    --partition={resources.slurm_partition} \
                    --cpus-per-task={resources.cpus_per_task} \
                    --mem-per-cpu={resources.mem_mb_per_cpu} \
                    --gres={resources.gres} \
                    --ntasks={resources.ntasks} || rc=$?
                if [ -e inference_job.out ]; then cat inference_job.out; fi
                exit $rc
            fi
            sbatch --wait \
                --job-name=anemoi-inference \
                {params.uenv_flag} \
                {params.account_flag} \
                --partition={resources.slurm_partition} \
                --cpus-per-task={resources.cpus_per_task} \
                --mem-per-cpu={resources.mem_mb_per_cpu} \
                --time={resources.runtime} \
                --gres={resources.gres} \
                --ntasks={resources.ntasks} \
                --output=inference_job.out \
                inference_job.sh || rc=$?
            cat inference_job.out
            exit $rc
        ) >{log} 2>&1
        touch {output.okfile}
        """
# fmt: on


# improve_varda-crps IC guard: derive the initial-condition label from the resolved inference
# configs and logs actually used (evalml.ic_label), assert it against the run entry's
# `expected_ic`, and record it. Verification of a forecaster run depends on this file, so a
# mismatch (or a KENDA-IC run without `expected_ic`) stops the workflow before any scoring.
rule inference_ic_check:
    input:
        "src/evalml/ic_label.py",
        ancient("config/dataset_pins.yaml"),
        okfile=rules.inference_execute.output.okfile,
        venv_check=lambda wc: (
            [ancient(OUT_ROOT / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/venv_check.json")]
            if RUN_CONFIGS[wc.run_id].get("inference_venv")
            else []
        ),
    output:
        OUT_ROOT / "data/runs/{run_id}/{init_time}/ic_label.json",
    log:
        OUT_ROOT / "logs/inference_ic_check/{run_id}-{init_time}.log",
    localrule: True
    params:
        expected_ic=lambda wc: str(RUN_CONFIGS[wc.run_id].get("expected_ic")),
        train_sha=lambda wc: str(RUN_CONFIGS[wc.run_id].get("train_harmonise_sha256")),
        trained_declared=lambda wc: str(RUN_CONFIGS[wc.run_id].get("trained_with_harmonise")),
        cross_reason=lambda wc: str(RUN_CONFIGS[wc.run_id].get("cross_convention_reason")),
        allow_mismatch=lambda wc: bool(
            RUN_CONFIGS[wc.run_id].get("allow_harmonise_hash_mismatch", False)
        ),
        mismatch_reason=lambda wc: str(
            RUN_CONFIGS[wc.run_id].get("harmonise_hash_mismatch_reason")
        ),
        evalml_parallel=lambda wc: evalml_parallel_launch(wc.run_id),
        metadata=lambda wc: (
            OUT_ROOT / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/anemoi.json"
        ).resolve(),
        init_dir=lambda wc: (OUT_ROOT / f"data/runs/{wc.run_id}/{wc.init_time}").resolve(),
        log_dir=lambda wc: (
            OUT_ROOT / f"logs/inference_execute/{wc.run_id}-{wc.init_time}"
        ).resolve(),
    run:
        import json
        from evalml.ic_label import (
            check_expected,
            check_harmonise_hash,
            check_no_spawn,
            derive_ic,
            find_train_harmonise_sha,
            find_trained_with_harmonise,
        )

        none = lambda s: None if s == "None" else s
        expected = none(params.expected_ic)
        with open(log[0], "w") as fh:
            from evalml.dataset_pins import load_pins

            result = derive_ic(params.init_dir, params.log_dir, load_pins())
            result["expected_ic"] = expected
            fh.write(json.dumps(result, indent=1, default=str) + "\n")
            check_expected(result["ic"], expected)
            fh.write(f"OK: ic={result['ic']} satisfies expected_ic={expected}\n")
            import yaml

            for cfg_path in sorted(params.init_dir.glob("config*.yaml")):
                msg = check_no_spawn(
                    yaml.safe_load(cfg_path.read_text()) or {},
                    expected_ic=expected,
                    evalml_parallel=params.evalml_parallel,
                )
                fh.write(f"{msg} [{cfg_path.name}]\n")
            result["process_model"] = "main" if result["ic"] == "kenda-zharm" else "unrestricted"
            with open(params.metadata) as mf:
                ckpt_meta = json.load(mf)
            embedded = find_train_harmonise_sha(ckpt_meta)
            trained_declared = {"True": True, "False": False, "None": None}[
                params.trained_declared
            ]
            result.update(
                check_harmonise_hash(
                    result["ic"],
                    result.get("vci_harmonise_sha256"),
                    embedded,
                    none(params.train_sha),
                    params.allow_mismatch,
                    none(params.mismatch_reason),
                    find_trained_with_harmonise(ckpt_meta),
                    trained_declared,
                    none(params.cross_reason),
                )
            )
            fh.write(f"OK: harmonise hash check: {result['harmonise_hash_check']}\n")
            if result.get("cross_convention_reason"):
                fh.write(
                    f"OK: cross-convention run, reason: {result['cross_convention_reason']}\n"
                )
            # canonical plugin provenance (board 1002 item 3): every member log of a test-zharm
            # run must carry the plugin's registry line, equal to the pre-run venv probe
            if input.venv_check:
                from evalml.plugin_guard import check_log_provenance

                with open(input.venv_check[0]) as vf:
                    vc = json.load(vf)
                result["inference_venv"] = {
                    k: vc.get(k)
                    for k in ("venv_realpath", "python_version", "versions", "distributions_sha256")
                }
                if result["ic"] == "kenda-zharm":
                    logs = {
                        lg.name: lg.read_text(errors="replace")
                        for lg in sorted(params.log_dir.glob("[0-9][0-9][0-9].log"))
                    }
                    result["plugin"] = vc["plugin"]
                    result["plugin_log_lines"] = check_log_provenance(logs, vc["plugin"])
                    fh.write(f"OK: canonical plugin in every member log: {result['plugin']}\n")
        with open(output[0], "w") as fh:
            json.dump(result, fh, indent=1, default=str)
