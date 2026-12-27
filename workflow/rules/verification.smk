# ----------------------------------------------------- #
# VERIFICATION WORKFLOW                                 #
# ----------------------------------------------------- #
from datetime import datetime

import pandas as pd


include: "common.smk"


def valid_masks_flag(wildcards, input):
    if not input.valid_masks:
        return ""
    return "--valid_masks " + " ".join(input.valid_masks)


# Where a participant has a value for the experiment.score_on_common_points parameters.
# The verification of every participant uses the masks of all participants.
rule verification_valid_mask_baseline:
    input:
        "src/verification/valid_mask.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_valid_mask.py",
        forecast=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["root"],
        truth_dep=truth_file_dep,
    output:
        OUT_ROOT
        / f"data/baselines/{{baseline_id}}/{{init_time}}/valid_mask_{VALID_MASK_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_valid_mask_baseline/{baseline_id}-{init_time}.log",
    resources:
        cpus_per_task=balfrin_cpus(40_000, actual_cpus=8),
        mem_mb=40_000,
        runtime="30m",
    params:
        baseline_steps=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["steps"],
        member=lambda wc: BASELINE_CONFIGS[wc.baseline_id].get("member", "000"),
        truth=config["truth"]["root"],
        mask_params=",".join(COMMON_POINTS_PARAMS),
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --forecast {input.forecast} \
            --truth "{params.truth}" \
            --reftime {wildcards.init_time} \
            --steps "{params.baseline_steps}" \
            --params "{params.mask_params}" \
            --member "{params.member}" \
            --output {output} >{log} 2>&1
        """


rule verification_valid_mask:
    input:
        "src/verification/valid_mask.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_valid_mask.py",
        inference_okfile=rules.inference_execute.output.okfile,
        ic_check=ic_check_dep,
        truth_dep=truth_file_dep,
    output:
        OUT_ROOT / f"data/runs/{{run_id}}/{{init_time}}/valid_mask_{VALID_MASK_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_valid_mask/{run_id}-{init_time}.log",
    # Ensembles: every member is loaded, so memory and runtime grow with N.
    resources:
        cpus_per_task=lambda wc: balfrin_cpus(
            ensemble_scaled(40_000, 1_000)(wc), actual_cpus=8
        ),
        mem_mb=ensemble_scaled(40_000, 1_000),
        runtime=ensemble_scaled(30, 3, unit="m"),
    params:
        fcst_steps=lambda wc: RUN_CONFIGS[wc.run_id]["steps"],
        truth=config["truth"]["root"],
        grib_out_dir=lambda wc: run_grib_root(wc.run_id, wc.init_time).resolve(),
        # ensembles: all members (grib/{NNN}/) are read
        members_flag=members_flag,
        mask_params=",".join(COMMON_POINTS_PARAMS),
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --forecast {params.grib_out_dir} \
            {params.members_flag} \
            --truth "{params.truth}" \
            --reftime {wildcards.init_time} \
            --steps "{params.fcst_steps}" \
            --params "{params.mask_params}" \
            --output {output} >{log} 2>&1
        """


rule verification_metrics_baseline:
    input:
        "src/verification/__init__.py",
        "src/verification/spatial.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_metrics.py",
        forecast=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["root"],
        truth_dep=truth_file_dep,
        holdout=holdout_dep,
        valid_masks=participant_valid_mask_files,
    output:
        OUT_ROOT / f"data/baselines/{{baseline_id}}/{{init_time}}/verif_{VERIF_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_metrics_baseline/{baseline_id}-{init_time}.log",
    resources:
        cpus_per_task=balfrin_cpus(80_000, actual_cpus=24),
        mem_mb=80_000,
        runtime="120m",
    params:
        baseline_steps=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["steps"],
        member=lambda wc: BASELINE_CONFIGS[wc.baseline_id].get("member", "000"),
        truth=config["truth"]["root"],
        truth_source_id=f"truth-{TRUTH_HASH}",
        regions=REGIONS,
        experiment_params=",".join(EXPERIMENT_PARAMS),
        threshold_dict=EXPERIMENT_CONFIG.get("thresholds", {}),
        holdout_flag=lambda wc, input: (
            f"--holdout_stations_file {input.holdout}" if input.holdout else ""
        ),
        lapse_rate_flag=(
            "--lapse_rate_correction"
            if config.get("lapse_rate_correction", True)
            else ""
        ),
        valid_masks_flag=valid_masks_flag,
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --forecast {input.forecast} \
            --truth "{params.truth}" \
            --reftime {wildcards.init_time} \
            --steps "{params.baseline_steps}" \
            --source_id "{wildcards.baseline_id}" \
            --truth_source_id "{params.truth_source_id}" \
            --regions '{params.regions}' \
            --params "{params.experiment_params}" \
            --threshold_dict "{params.threshold_dict}" \
            {params.holdout_flag} \
            --member "{params.member}" \
            {params.lapse_rate_flag} \
            {params.valid_masks_flag} \
            --output {output} >{log} 2>&1
        """


def _get_no_none(dict, key, replacement):
    out = dict.get(key, replacement)
    if out is None:
        out = replacement
    return out


rule verification_metrics:
    input:
        "src/verification/__init__.py",
        "src/verification/spatial.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_metrics.py",
        inference_okfile=rules.inference_execute.output.okfile,
        ic_check=ic_check_dep,
        truth_dep=truth_file_dep,
        holdout=holdout_dep,
        valid_masks=participant_valid_mask_files,
    output:
        OUT_ROOT / f"data/runs/{{run_id}}/{{init_time}}/verif_{VERIF_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_metrics/{run_id}-{init_time}.log",
    # Ensembles: sized by the measured peak (scoring_cpus), with more CPUs and memory on
    # the retry. Scoring 20 members x 13 steps takes about 10 minutes.
    retries: 1
    resources:
        cpus_per_task=scoring_cpus,
        mem_mb=scoring_mem_mb,
        runtime=ensemble_scaled(60, 1, unit="m"),
    # wildcard_constraints:
    # run_id="^" # to avoid ambiguitiy with run_baseline_verif
    # TODO: implement logic to use experiment name instead of run_id as wildcard
    params:
        fcst_steps=lambda wc: RUN_CONFIGS[wc.run_id]["steps"],
        truth=config["truth"]["root"],
        truth_source_id=f"truth-{TRUTH_HASH}",
        regions=REGIONS,
        grib_out_dir=lambda wc: run_grib_root(wc.run_id, wc.init_time).resolve(),
        # ensembles: all members (grib/{NNN}/) are read
        members_flag=members_flag,
        steps_per_group_flag=steps_per_group_flag,
        experiment_params=",".join(EXPERIMENT_PARAMS),
        threshold_dict=EXPERIMENT_CONFIG.get("thresholds", {}),
        holdout_flag=lambda wc, input: (
            f"--holdout_stations_file {input.holdout}" if input.holdout else ""
        ),
        lapse_rate_flag=(
            "--lapse_rate_correction"
            if config.get("lapse_rate_correction", True)
            else ""
        ),
        valid_masks_flag=valid_masks_flag,
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        # dask uses the CPUs; freed arrays go back to the system at once (glibc keeps them otherwise)
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
        export MALLOC_MMAP_THRESHOLD_=1048576
        uv run {input.script} \
            --forecast {params.grib_out_dir} \
            {params.members_flag} \
            {params.steps_per_group_flag} \
            --truth "{params.truth}" \
            --reftime {wildcards.init_time} \
            --steps "{params.fcst_steps}" \
            --source_id "{wildcards.run_id}" \
            --truth_source_id "{params.truth_source_id}" \
            --regions '{params.regions}' \
            --params "{params.experiment_params}" \
            --threshold_dict "{params.threshold_dict}" \
            {params.holdout_flag} \
            {params.lapse_rate_flag} \
            {params.valid_masks_flag} \
            --output {output} >{log} 2>&1
        """


def _restrict_reftimes_to_hours(reftimes, hours=None):
    """Restrict the reference times to specific hours."""
    if hours is None:
        return [t.strftime("%Y%m%d%H%M") for t in reftimes]
    return [t.strftime("%Y%m%d%H%M") for t in reftimes if t.hour in hours]


rule verification_metrics_aggregation:
    input:
        script="workflow/scripts/verification_aggregation.py",
        verif_nc=lambda wc: expand(
            rules.verification_metrics.output,
            init_time=_restrict_reftimes_to_hours(REFTIMES),
            allow_missing=True,
        ),
        env_record=lambda wc: ancient(
            OUT_ROOT / f"data/runs/{RUN_CONFIGS[wc.run_id]['env_id']}/env_record.json"
        ),
    output:
        OUT_ROOT / f"data/runs/{{run_id}}/verif_aggregated_{VERIF_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_metrics_aggregation/{run_id}.log",
    # MaxRSS 0.2-0.4 GB for 2-10 inits, ~0.4 busy cores (2026-12); 16 GB leaves room for O(100) inits.
    resources:
        cpus_per_task=balfrin_cpus(16_000, actual_cpus=4),
        mem_mb=16_000,
        runtime="2h",
    params:
        snapshot_dir=config_snapshot_dir,
        env_args=lambda wc, input: f"--env_record {input.env_record} --run_id {wc.run_id}",
    shell:
        """
        uv run python -m evalml.config_snapshot check "${{EVALML_CONFIG_SNAPSHOT_DIR:-{params.snapshot_dir}}}" >{log} 2>&1
        uv run {input.script} {input.verif_nc} --output {output} {params.env_args} >>{log} 2>&1
        """


use rule verification_metrics_aggregation as verification_metrics_aggregation_baseline with:
    input:
        script="workflow/scripts/verification_aggregation.py",
        verif_nc=lambda wc: expand(
            rules.verification_metrics_baseline.output,
            init_time=_restrict_reftimes_to_hours(REFTIMES),
            allow_missing=True,
        ),
        env_record=[],
    params:
        snapshot_dir=config_snapshot_dir,
        env_args="",
    output:
        OUT_ROOT / f"data/baselines/{{baseline_id}}/verif_aggregated_{VERIF_HASH}.nc",
    log:
        OUT_ROOT / "logs/verification_metrics_aggregation_baseline/{baseline_id}.log",


rule verification_metrics_plot:
    input:
        "src/verification/__init__.py",
        "src/verification/ensemble_report.py",
        script="workflow/scripts/verification_plot_metrics.py",
        verif=list(EXPERIMENT_PARTICIPANTS.values()),
    output:
        report(
            directory(OUT_ROOT / "results/{experiment}/plots"),
            patterns=["{name}.png"],
        ),
    log:
        OUT_ROOT / "logs/verification_metrics_plot/{experiment}.log",
    # MaxRSS 0.4-0.5 GB, ~0.4 busy cores (2026-12).
    resources:
        cpus_per_task=balfrin_cpus(8_000, actual_cpus=4),
        mem_mb=8_000,
        runtime="1h",
    params:
        snapshot_dir=config_snapshot_dir,
        label_map=",".join(
            "{}:{}".format(
                sid,
                (
                    BASELINE_CONFIGS[sid].get("label", sid)
                    if sid in BASELINE_CONFIGS
                    else RUN_CONFIGS[sid].get("label", sid)
                ),
            )
            for sid in EXPERIMENT_PARTICIPANTS
        )
        + ",truth-{}:{}".format(TRUTH_HASH, config["truth"]["label"]),
    shell:
        """
        uv run python -m evalml.config_snapshot check "${{EVALML_CONFIG_SNAPSHOT_DIR:-{params.snapshot_dir}}}" >{log} 2>&1
        uv run {input.script} {input.verif} --output_dir {output} --labels "{params.label_map}" >>{log} 2>&1
        """


rule verification_scoremaps:
    input:
        "src/verification/__init__.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_scoremaps.py",
        inference_okfiles=lambda wc: expand(
            rules.inference_execute.output.okfile,
            init_time=_restrict_reftimes_to_hours(REFTIMES),
            allow_missing=True,
        ),
        truth_dep=truth_file_dep,
    output:
        OUT_ROOT
        / f"data/runs/{{run_id}}/scoremaps/{{param}}_{{leadtime}}_{TRUTH_HASH}.nc",
    log:
        OUT_ROOT
        / f"logs/verification_scoremaps/{{run_id}}-{TRUTH_HASH}-{{param}}-{{leadtime}}.log",
    resources:
        cpus_per_task=balfrin_cpus(50_000, actual_cpus=2),
        mem_mb=50_000,
        runtime=scoremap_runtime,
    # wildcard_constraints:
    # run_id="^" # to avoid ambiguitiy with run_baseline_verif
    # TODO: implement logic to use experiment name instead of run_id as wildcard
    params:
        fcst_label=lambda wc: RUN_CONFIGS[wc.run_id].get("label"),
        fcst_steps=lambda wc: RUN_CONFIGS[wc.run_id]["steps"],
        truth=config["truth"]["root"],
        truth_label=config["truth"]["label"],
        reftimes=" ".join(t.strftime("%Y%m%d%H%M") for t in REFTIMES),
        run_root=lambda wc: (Path(OUT_ROOT) / f"data/runs/{wc.run_id}").resolve(),
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --run_root {params.run_root} \
            --reftimes {params.reftimes} \
            --truth "{params.truth}" \
            --step {wildcards.leadtime} \
            --steps "{params.fcst_steps}" \
            --param {wildcards.param} \
            --output {output} >{log} 2>&1
        """


rule verification_scoremaps_baseline:
    input:
        "src/verification/__init__.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_scoremaps.py",
        forecast=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["root"],
        truth_dep=truth_file_dep,
    output:
        OUT_ROOT
        / f"data/baselines/{{baseline_id}}/scoremaps/{{param}}_{{leadtime}}_{TRUTH_HASH}.nc",
    log:
        OUT_ROOT
        / f"logs/verification_scoremaps_baseline/{{baseline_id}}-{TRUTH_HASH}-{{param}}-{{leadtime}}.log",
    resources:
        cpus_per_task=balfrin_cpus(50_000, actual_cpus=24),
        mem_mb=50_000,
        runtime=scoremap_runtime,
    params:
        baseline_steps=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["steps"],
        member=lambda wc: BASELINE_CONFIGS[wc.baseline_id].get("member", "000"),
        reftimes=" ".join(t.strftime("%Y%m%d%H%M") for t in REFTIMES),
        truth=config["truth"]["root"],
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --baseline_root {input.forecast} \
            --reftimes {params.reftimes} \
            --truth "{params.truth}" \
            --step {wildcards.leadtime} \
            --steps "{params.baseline_steps}" \
            --param {wildcards.param} \
            --member "{params.member}" \
            --output {output} >{log} 2>&1
        """


# The SAL scoring raster is experiment-level (not per-participant); pass it from
# the validated config, which fills in the SalConfig defaults. Absent when there
# is no sal block at all, in which case these rules never fire and the script's
# own defaults would apply anyway.
_SAL_CONFIG = EXPERIMENT_CONFIG.get("sal") or {}
_SAL_ARGS = (
    f"--grid-extent {' '.join(str(x) for x in _SAL_CONFIG['grid_extent'])} "
    f"--grid-step-lat {_SAL_CONFIG['grid_step_lat']} "
    f"--grid-step-lon {_SAL_CONFIG['grid_step_lon']}"
    if _SAL_CONFIG
    else ""
)


rule verification_sal:
    input:
        "src/verification/__init__.py",
        "src/verification/spatial.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_sal.py",
        inference_okfiles=lambda wc: expand(
            rules.inference_execute.output.okfile,
            init_time=_restrict_reftimes_to_hours(REFTIMES),
            allow_missing=True,
        ),
        truth=config["truth"]["root"],
    output:
        OUT_ROOT / f"data/runs/{{run_id}}/sal/{{param}}_{{leadtime}}_{TRUTH_HASH}.csv",
    log:
        OUT_ROOT
        / f"logs/verification_sal/{{run_id}}-{TRUTH_HASH}-{{param}}-{{leadtime}}.log",
    resources:
        cpus_per_task=2,
        mem_mb=4_000,
        runtime="60m",
    params:
        reftimes=" ".join(t.strftime("%Y%m%d%H%M") for t in REFTIMES),
        run_root=lambda wc: (Path(OUT_ROOT) / f"data/runs/{wc.run_id}").resolve(),
        sal_args=_SAL_ARGS,
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --run_root {params.run_root} \
            --reftimes {params.reftimes} \
            --truth {input.truth} \
            --step {wildcards.leadtime} \
            --param {wildcards.param} \
            {params.sal_args} \
            --output {output} >{log} 2>&1
        """


rule verification_sal_baseline:
    input:
        "src/verification/__init__.py",
        "src/verification/spatial.py",
        "src/data_input/__init__.py",
        script="workflow/scripts/verification_sal.py",
        forecast=lambda wc: BASELINE_CONFIGS[wc.baseline_id]["root"],
        truth=config["truth"]["root"],
    output:
        OUT_ROOT
        / f"data/baselines/{{baseline_id}}/sal/{{param}}_{{leadtime}}_{TRUTH_HASH}.csv",
    log:
        OUT_ROOT
        / f"logs/verification_sal_baseline/{{baseline_id}}-{TRUTH_HASH}-{{param}}-{{leadtime}}.log",
    resources:
        cpus_per_task=2,
        mem_mb=4_000,
        runtime="60m",
    params:
        member=lambda wc: BASELINE_CONFIGS[wc.baseline_id].get("member", "000"),
        reftimes=" ".join(t.strftime("%Y%m%d%H%M") for t in REFTIMES),
        sal_args=_SAL_ARGS,
    shell:
        """
        export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)
        uv run {input.script} \
            --baseline_root {input.forecast} \
            --reftimes {params.reftimes} \
            --truth {input.truth} \
            --step {wildcards.leadtime} \
            --param {wildcards.param} \
            --member "{params.member}" \
            {params.sal_args} \
            --output {output} >{log} 2>&1
        """
