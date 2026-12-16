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


def get_leadtime(wc):
    """Get the lead time from the run config (in hours, or minutes for sub-hourly steps)."""
    end = STEP_PART_PATTERN.fullmatch(RUN_CONFIGS[wc.run_id]["steps"].split("/")[1])
    value, unit = int(end.group(1)), end.group(2) or "h"
    return f"{value}{unit}"


rule inference_prepare_forecaster:
    input:
        checkpoint=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/inference-last.ckpt",
        config=lambda wc: Path(RUN_CONFIGS[wc.run_id]["config"]).resolve(),
        holdout=lambda wc: holdout_dep(wc) if run_uses_holdout(wc.run_id) else [],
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
    script:
        "../scripts/inference_prepare.py"


# Ensemble runs (members > 1): one working directory per member, member_<id>, under the
# initialisation's directory. Member i runs with seed i.
use rule inference_prepare_forecaster as inference_prepare_forecaster_member with:
    # Must be repeated: a `with:` block resets localrule to False (Snakemake 9).
    localrule: True
    output:
        config=Path(
            OUT_ROOT / "data/runs/{run_id}/{init_time}/member_{member}/config.yaml"
        ),
        resources=directory(
            OUT_ROOT / "data/runs/{run_id}/{init_time}/member_{member}/resources"
        ),
        grib_out_dir=directory(
            OUT_ROOT / "data/runs/{run_id}/{init_time}/member_{member}/grib"
        ),
        okfile=OUT_ROOT
        / "logs/inference_prepare_forecaster_member/{run_id}-{init_time}-{member}.ok",
    log:
        OUT_ROOT
        / "logs/inference_prepare_forecaster_member/{run_id}-{init_time}-{member}.log",
    params:
        lead_time=lambda wc: get_leadtime(wc),
        output_root=(OUT_ROOT / "data").resolve(),
        resources_root=Path("resources/inference").resolve(),
        holdout_workdir_name=HOLDOUT_WORKDIR_NAME,
        reftime_to_iso=lambda wc: datetime.strptime(
            wc.init_time, "%Y%m%d%H%M"
        ).strftime("%Y-%m-%dT%H:%M"),
        seed=lambda wc: int(wc.member),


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
        forecaster_run_id=lambda wc: (
            "null"
            if RUN_CONFIGS[wc.run_id].get("forecaster") is None
            else _get_forecaster_run_id(wc.run_id)
        ),
    script:
        "../scripts/inference_prepare.py"


def _inference_routing_fn(wc):

    run_config = RUN_CONFIGS[wc.run_id]

    if run_config["model_type"] == "forecaster" and run_members(wc.run_id) > 1:
        # ensemble: the members run in inference_execute_member; this job only
        # finalises the run once all of them are done
        return [
            OUT_ROOT
            / f"logs/inference_execute_member/{wc.run_id}-{wc.init_time}-{member}.ok"
            for member in member_ids(wc.run_id)
        ]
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
        image=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/venv.squashfs",
    output:
        okfile=OUT_ROOT / "logs/inference_execute/{run_id}-{init_time}.ok",
    log:
        OUT_ROOT / "logs/inference_execute/{run_id}-{init_time}.log",
    localrule: True
    resources:
        slurm_partition=lambda wc: get_resource(wc, "slurm_partition", "short-shared"),
        cpus_per_task=lambda wc: get_resource(wc, "cpus_per_task", 24),
        mem_mb_per_cpu=lambda wc: get_resource(wc, "mem_mb_per_cpu", 8000),
        runtime=lambda wc: get_resource(wc, "runtime", "40m"),
        gres=lambda wc: f"gpu:{get_resource(wc, 'gpu',1)}",
        ntasks=lambda wc: get_resource(wc, "tasks", 1),
        gpus=lambda wc: get_resource(wc, "gpu", 1),
    params:
        env_path=lambda wc, input: f"{Path(input.image).resolve()}",
        workdir=lambda wc: (
            OUT_ROOT / f"data/runs/{wc.run_id}/{wc.init_time}"
        ).resolve(),
        ensemble=lambda wc: run_members(wc.run_id) > 1,
        disable_local_definitions=lambda wc: RUN_CONFIGS[wc.run_id].get(
            "disable_local_eccodes_definitions", False
        ),
        account_flag=lambda wc: (
            f"--account={config['profile']['default_resources']['slurm_account']}"
            if config["profile"]["default_resources"].get("slurm_account")
            else ""
        ),
    # fmt: off
    shell:
        """
        # Ensemble run: all members are done (see inference_execute_member). `grib` points
        # to member 000, the forecast used by the rest of the workflow.
        if [ "{params.ensemble}" = "True" ]; then
            ln -sfn member_000/grib {params.workdir}/grib
            echo "ensemble run: grib -> member_000/grib" >{log}
            touch {output.okfile}
            exit 0
        fi
        (
            set -euo pipefail

            cd {params.workdir}

            _run_inference() {{
                local VENV=/user-environment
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
                if [ {resources.gpus} -gt 1 ]; then
                    CMD_ARGS+=(runner.parallel.cluster=slurm)
                fi

                # Task 0 collects GPU metrics on the compute node while inference runs.
                # nvidia-smi is a system binary, available outside the uenv. Nodes are
                # shared and nvidia-smi sees all their GPUs, so restrict dmon to the
                # step's GPUs (SLURM_STEP_GPUS holds the physical nvidia-smi indices).
                if [ "${{SLURM_PROCID:-0}}" = "0" ]; then
                    echo "$SLURM_JOB_ID" > "$METRICS_DIR/slurm_job_id"
                    STEP_GPUS="${{SLURM_STEP_GPUS:-${{SLURM_JOB_GPUS:-}}}}"
                    echo "$STEP_GPUS" > "$METRICS_DIR/slurm_step_gpus"
                    nvidia-smi dmon -s pucvmet -d 5 -o DT ${{STEP_GPUS:+-i "$STEP_GPUS"}} \
                        > "$METRICS_DIR/gpu_metrics.log" 2>/dev/null &
                    DMON_PID=$!
                    trap 'kill $DMON_PID 2>/dev/null; wait $DMON_PID 2>/dev/null' EXIT INT TERM
                fi

                # Equivalent to `anemoi-inference run`, but imports pyproj before eccodes:
                # the eckitlib wheel bundles its own PROJ, which aborts at exit (double free)
                # if loaded before pyproj. See https://github.com/ecmwf/eckit/issues/354
                python -c 'import sys, importlib.util; importlib.util.find_spec("pyproj") and __import__("pyproj"); from anemoi.inference.__main__ import main; sys.argv[0] = "anemoi-inference"; sys.exit(main())' \
                    run config.yaml "${{CMD_ARGS[@]}}"
            }}
            export -f _run_inference
            export METRICS_DIR={params.workdir}

            # A batch job, not a blocking srun from this (login) node: when an srun has to
            # queue, the allocation is later granted but the step never starts (the job
            # fails after ~10 s) and the srun client hangs forever. sbatch --wait only
            # polls the job state and returns its exit code. The step is launched from
            # inside the allocation, where the uenv mounted by sbatch is inherited.
            JOB_OUT="$METRICS_DIR/slurm-inference.out"
            rc=0
            sbatch --wait \
                --job-name=anemoi-inference \
                --uenv={params.env_path}:/user-environment \
                {params.account_flag} \
                --partition={resources.slurm_partition} \
                --cpus-per-task={resources.cpus_per_task} \
                --mem-per-cpu={resources.mem_mb_per_cpu} \
                --time={resources.runtime} \
                --gres={resources.gres} \
                --ntasks={resources.ntasks} \
                --output="$JOB_OUT" \
                --wrap "srun --unbuffered bash -c _run_inference" || rc=$?
            cat "$JOB_OUT" 2>/dev/null || true
            [ "$rc" -eq 0 ] || {{ echo "inference batch job failed (exit $rc)"; exit "$rc"; }}

            # Post-job: collect Slurm CPU/memory accounting once sacct catches up
            if [ -f "$METRICS_DIR/slurm_job_id" ]; then
                SLURM_JOB=$(cat "$METRICS_DIR/slurm_job_id")
                sleep 5
                sacct -j "$SLURM_JOB" \
                    --parsable2 \
                    --format=JobID,JobName,Elapsed,CPUTime,TotalCPU,AllocCPUS,MaxRSS,MaxVMSize,AveRSS,MaxDiskRead,MaxDiskWrite \
                    > "$METRICS_DIR/slurm_metrics.log" 2>/dev/null || true
            fi
        ) >{log} 2>&1
        touch {output.okfile}
        """
# fmt: on


use rule inference_execute as inference_execute_member with:
    # Must be repeated: a `with:` block resets localrule to False (Snakemake 9).
    localrule: True
    input:
        okfile=OUT_ROOT
        / "logs/inference_prepare_forecaster_member/{run_id}-{init_time}-{member}.ok",
        image=lambda wc: OUT_ROOT
        / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/venv.squashfs",
    output:
        okfile=OUT_ROOT / "logs/inference_execute_member/{run_id}-{init_time}-{member}.ok",
    log:
        OUT_ROOT / "logs/inference_execute_member/{run_id}-{init_time}-{member}.log",
    params:
        env_path=lambda wc, input: f"{Path(input.image).resolve()}",
        workdir=lambda wc: (
            run_init_dir(wc.run_id, wc.init_time) / f"member_{wc.member}"
        ).resolve(),
        ensemble=False,
        disable_local_definitions=lambda wc: RUN_CONFIGS[wc.run_id].get(
            "disable_local_eccodes_definitions", False
        ),
        account_flag=lambda wc: (
            f"--account={config['profile']['default_resources']['slurm_account']}"
            if config["profile"]["default_resources"].get("slurm_account")
            else ""
        ),
