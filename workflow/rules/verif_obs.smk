import json
from pathlib import Path
from datetime import timedelta


def _parse_steps(steps: str) -> list[int]:
    # check that steps is in the format "start/stop/step"
    if "/" not in steps:
        raise ValueError(f"Expected steps in format 'start/stop/step', got '{steps}'")
    if len(steps.split("/")) != 3:
        raise ValueError(f"Expected steps in format 'start/stop/step', got '{steps}'")
    start, end, step = map(int, steps.split("/"))
    return list(range(start, end + 1, step))


def _reftimes_mec():
    """
    Return the subset of REFTIMES that can serve as MEC valid times.

    A time t is eligible if it is at least max_lead hours after the first REFTIMES
    entry, ensuring that at least some source inference runs predate t.
    Source init times that are missing from REFTIMES are handled gracefully by
    link_mec_input (warning, no failure).
    """
    candidates = [cfg for cfg in RUN_CONFIGS.values() if cfg.get("_is_candidate")]
    max_lead = max(max(_parse_steps(run_cfg["steps"])) for run_cfg in candidates)
    return [t for t in REFTIMES if t >= REFTIMES[0] + timedelta(hours=max_lead)]


if config["mec"] is not None:
    REFTIMES_MEC = _reftimes_mec()
else:
    REFTIMES_MEC = []


if config["mec"] is not None:

    rule prepare_mec_input:
        """Collect reference verSYNOP observation files into the MEC input_obs directory.
        Optional: also copy EKF SYNOP and monSYNOP if paths are provided in config.
        If ekf_root is set, MEC reads ekfSYNOP.nc instead of obsSYNOP.nc (see
        generate_mec_namelist) and the EKF file becomes mandatory.
        """
        input:
            inference_ok=lambda wc: expand(
                rules.inference_execute.output.okfile,
                run_id=wc.run_id,
                init_time=[t.strftime("%Y%m%d%H%M") for t in REFTIMES],
            ),
        output:
            obs=directory(OUT_ROOT / "data/runs/{run_id}/mec/{init_time}/input_obs"),
            obs_file=OUT_ROOT
            / "data/runs/{run_id}/mec/{init_time}/input_obs/obsSYNOP.nc",
        log:
            OUT_ROOT / "logs/prepare_mec_input/{run_id}-{init_time}.log",
        params:
            ekf_root=config["mec"].get("ekf_root"),
            mon_synop_root=config["mec"].get("mon_synop_root"),
            ver_synop_root=config["mec"]["ver_synop_root"],
        shell:
            """
            (
                set -euo pipefail

                mkdir -p {output.obs}

                # extract YYYYMM and date from init_time (which is YYYYMMDDHHMM)
                init="{wildcards.init_time}"
                ym="${{init:0:6}}"
                datestr="${{init:0:10}}"
                echo "init time: ${{init}}"

                # Always copy verSYNOP (reference observations) as obsSYNOP.nc — this is mandatory
                cp {params.ver_synop_root}/verSYNOP_${{init}}00.nc {output.obs_file}
                echo "Copied verSYNOP to obsSYNOP.nc in {output.obs}"

                # Copy EKF if ekf_root is provided. MEC then reads ekfSYNOP.nc (prefix_in='ekf'
                # in the namelist), so a missing file is an error.
                if [[ -n "{params.ekf_root}" ]] && [[ "{params.ekf_root}" != "None" ]]; then
                    cp "{params.ekf_root}/${{ym}}/ekfSYNOP_${{init}}00.nc" "{output.obs}/ekfSYNOP.nc"
                    echo "Copied ekfSYNOP to {output.obs}"
                else
                    echo "Skipping ekfSYNOP: ekf_root not configured"
                fi

                # Optionally copy monSYNOP if mon_synop_root is provided
                if [[ -n "{params.mon_synop_root}" ]] && [[ "{params.mon_synop_root}" != "None" ]]; then
                    if [[ -f "{params.mon_synop_root}/${{datestr}}/monSYNOP.nc" ]]; then
                        cp "{params.mon_synop_root}/${{datestr}}/monSYNOP.nc" "{output.obs}/monSYNOP.nc"
                        echo "Copied monSYNOP to {output.obs}"
                    else
                        echo "WARNING: monSYNOP file not found at {params.mon_synop_root}/${{datestr}}/monSYNOP.nc" >&2
                    fi
                else
                    echo "Skipping monSYNOP: mon_synop_root not configured"
                fi

            ) >{log} 2>&1
            """

    rule link_mec_input:
        """For each reference time, create one file per source init time containing:
        - Instantaneous forecast fields valid at the reference time (init + lead)
        - tp at lead and at lead - precip_period of the same run, so MEC can difference them
        Files named YYYYMMDDHHMM.grib (source init time) in input_mod/
        """
        input:
            # depend on ALL source grib dirs: for each lead l, source_init = reference_time - l hours
            obs_file=rules.prepare_mec_input.output.obs_file,
            src_dirs=lambda wc: expand(
                str(OUT_ROOT / "data/runs/{run_id}/{src_init}/grib"),
                run_id=wc.run_id,
                src_init=[
                    (
                        datetime.strptime(wc.init_time, "%Y%m%d%H%M")
                        - timedelta(hours=l)
                    ).strftime("%Y%m%d%H%M")
                    for l in _parse_steps(RUN_CONFIGS[wc.run_id]["steps"])
                    if datetime.strptime(wc.init_time, "%Y%m%d%H%M")
                    - timedelta(hours=l)
                    in set(REFTIMES)
                ],
            ),
        output:
            mod=directory(OUT_ROOT / "data/runs/{run_id}/mec/{init_time}/input_mod"),
        log:
            OUT_ROOT / "logs/link_mec_input/{run_id}-{init_time}.log",
        params:
            leads=lambda wc: " ".join(
                str(l) for l in _parse_steps(RUN_CONFIGS[wc.run_id]["steps"])
            ),
            # accumulation period (h) of the verified precipitation; only 6 h for now
            precip_period=6,
        shell:
            """
            (
                set -euo pipefail

                mkdir -p {output.mod}

                # eccodes tools (grib_copy) are inside the evalml venv — resolve before cd
                VENV_PKGS="$(pwd)/.venv/lib/python3.12/site-packages"
                export PATH="$VENV_PKGS/eccodeslib/bin:$PATH"
                export LD_LIBRARY_PATH="$VENV_PKGS/eckitlib/lib64:$VENV_PKGS/eccodeslib/lib:${{LD_LIBRARY_PATH:-}}"

                cd {output.mod}/../../..

                ref_init="{wildcards.init_time}"
                echo "Creating input_mod files for reference time $ref_init (leads: {params.leads})"

                # For each lead time, create one file named after the source init time
                # File contains fields valid at reference time, plus time-range variables
                for lead in {params.leads}; do
                    # Calculate source_init: the init time that produced this forecast
                    # reference_time = source_init + lead_hours
                    src_epoch=$(date -u -d "${{ref_init:0:4}}-${{ref_init:4:2}}-${{ref_init:6:2}}T${{ref_init:8:2}}:${{ref_init:10:2}}:00Z" +%s)
                    source_init=$(date -u -d "@$((src_epoch - lead * 3600))" +"%Y%m%d%H%M")

                    # anemoi-inference (Varda) writes one file per step type and lead:
                    #   {{date}}{{time_int}}_{{lead}}m.grib  instantaneous fields (the 'm' is the step
                    #                                     written in minutes, e.g. '6m')
                    #   {{date}}{{time_int}}_{{lead}}.grib   tp only, accumulated from forecast start
                    #                                     (stepRange 0-lead, in hours); absent at lead 0
                    src_date="${{source_init:0:8}}"
                    src_time_int=$((10#${{source_init:8:4}}))
                    src_prefix="$source_init/grib/${{src_date}}${{src_time_int}}"
                    grib_file="${{src_prefix}}_${{lead}}m.grib"

                    # Output file: named by source_init (MEC replaces _FCR_TIMEMM_ with this)
                    output_file="mec/{wildcards.init_time}/input_mod/${{source_init}}.grib"

                    if [[ ! -e "$grib_file" ]]; then
                        echo "WARNING: source file $grib_file not found" >&2
                        continue
                    fi

                    # Instantaneous fields valid at the reference time
                    inputs=("$grib_file")

                    # Precipitation: MEC computes the {params.precip_period} h sum ending at the
                    # reference time as tp(0->lead) - tp(0->lead-{params.precip_period}). Both totals
                    # must come from the same run and sit in the same file.
                    precip_period={params.precip_period}
                    if [[ "$lead" -gt 0 ]]; then
                        tp_cur="${{src_prefix}}_${{lead}}.grib"
                        if [[ -e "$tp_cur" ]]; then
                            inputs+=("$tp_cur")
                            prev_lead=$((lead - precip_period))
                            if [[ "$prev_lead" -gt 0 ]]; then
                                tp_prev="${{src_prefix}}_${{prev_lead}}.grib"
                                if [[ -e "$tp_prev" ]]; then
                                    inputs+=("$tp_prev")
                                else
                                    echo "WARNING: $tp_prev not found, no ${{precip_period}} h precip for lead $lead" >&2
                                fi
                            fi
                            # prev_lead == 0: tp(0->lead) already is the ${{precip_period}} h sum
                        else
                            echo "WARNING: $tp_cur not found, no precip for lead $lead" >&2
                        fi
                    fi

                    # Filter to only keep fields MEC needs. Extra fields (ccl, sdor, slor)
                    # with unusual level types cause MEC's GRIB scanner to crash.
                    MEC_FIELDS="sp/prmsl/u/v/t/q/z/2t/2d/10u/10v/lsm/tp"
                    tmp_file="${{output_file}}.tmp"

                    echo "lead $lead: ${{inputs[*]}} -> $output_file"
                    grib_copy -w shortName=$MEC_FIELDS "${{inputs[@]}}" "$tmp_file"

                    # Fix step units: templates use minutes (0), MEC expects hours (1)
                    grib_set -s indicatorOfUnitOfTimeRange=1 "$tmp_file" "$output_file"
                    rm -f "$tmp_file"
                done
            ) >{log} 2>&1
            """

    rule generate_mec_namelist:
        input:
            script="workflow/scripts/generate_mec_namelist.py",
            template="resources/mec/namelist.jinja2",
            mod_dir=directory(rules.link_mec_input.output.mod),
        output:
            namelist=OUT_ROOT / "data/runs/{run_id}/mec/{init_time}/namelist",
        localrule: True
        params:
            steps=lambda wc: RUN_CONFIGS[wc.run_id]["steps"],
            # MEC reads ekfSYNOP.nc when ekf_root is configured (has 6 h precip obs),
            # otherwise obsSYNOP.nc (copied from verSYNOP).
            prefix_in="ekf" if config["mec"].get("ekf_root") else "obs",
        shell:
            """
            uv run {input.script} \
                --steps {params.steps} \
                --init_time {wildcards.init_time} \
                --template {input.template} \
                --prefix_in {params.prefix_in} \
                --namelist {output.namelist}
            """

    # rule sarus_pull_mec:
    #     """Pull the MEC sarus container image once before parallel MEC jobs."""
    #     output:
    #         touch(OUT_ROOT / "logs/sarus_pull_mec.ok"),
    #     localrule: True
    #     shell:
    #         """
    #         export SARUS_IMAGESTORE=/users/paa/.parallax_imagestore
    #         sarus pull container-registry.meteoswiss.ch/mecctr/mec-container:0.1.0-main
    #         """
    rule run_mec:
        """Run the MEC executable for one initialisation time, producing a verSYNOP feedback file in fdbk_files/.
        TODO: Support not only 6h intervals for time-range variables such as precipitation.
        Rather, make this dependent on the steps of the forecasts.
        """
        input:
            namelist=rules.generate_mec_namelist.output.namelist,
            prepare_obs=rules.prepare_mec_input.output.obs_file,
            mod_dir=directory(rules.link_mec_input.output.mod),
        output:
            fdbk_file=OUT_ROOT
            / "data/runs/{run_id}/fdbk_files/verSYNOP_{init_time}00.nc",
        log:
            OUT_ROOT / "logs/run_mec/{run_id}-{init_time}.log",
        resources:
            mem_mb=4000,
            cpus_per_task=2,
            runtime=120,
        shell:
            """
            (
                set -euo pipefail

                run_dir=$(dirname {input.namelist})

                # Run MEC using local executable
                cd "$run_dir"
                export LM_HOST=balfrin-ln002
                source /oprusers/osm/opr.inn/abs/mec.env
                cp /oprusers/osm/opr.inn/abs/mec .
                ./mec >./mec_out.log 2>&1
                cd -

                # Run MEC using Sarus container (Alternative — currently hangs due to MPICH/OFI issue)
                # TODO: Container's MPICH 4.0 (ch4:ofi) hangs in MPI_Init without a fabric provider.
                # Needs container rebuild with ch3:sock or admin guidance on OFI setup.
                # abs_run_dir=$(realpath "$run_dir")
                # abs_mod_root=$(realpath "$run_dir/../..")
                # export SARUS_IMAGESTORE=/users/paa/.parallax_imagestore
                # sarus run \
                #     --mount=type=bind,source=$abs_run_dir,destination=/src/bin2 \
                #     --mount=type=bind,source=$abs_mod_root,destination=$abs_mod_root,readonly \
                #     --mount=type=bind,source=/oprusers/osm/opr.inn/data/,destination=/oprusers/osm/opr.inn/data/ \
                #     container-registry.meteoswiss.ch/mecctr/mec-container:0.1.0-main

                # copy the output file to the final location for the Feedback files
                # and rename to match NWP conventions
                mkdir -p "$run_dir/../../fdbk_files"
                cp "$run_dir/verSYNOP.nc" "$run_dir/../../fdbk_files/verSYNOP_{wildcards.init_time}00.nc"
                echo "...time at end of run_mec: $(date)"
            ) >{log} 2>&1
            """

    rule generate_ffv2_namelist:
        input:
            script="workflow/scripts/generate_ffv2_namelist.py",
            template="resources/ffv2/template_SYNOP_DET.nl.jinja2",
            # Block on MEC running for all input times, since FFV2 is across feedback files.
            mec_ok=lambda wc: expand(
                rules.run_mec.output.fdbk_file,
                run_id=wc.run_id,
                init_time=[t.strftime("%Y%m%d%H%M") for t in REFTIMES_MEC],
            ),
        output:
            # Question: Definitely want to aggregate over init time, but will we have 1 run_ffv2 per run_id, or 1 run of ffv2 for all run_ids?
            namelist=OUT_ROOT / "data/runs/{run_id}/SYNOP_DET.nl",
        log:
            OUT_ROOT / "logs/generate_ffv2_namelist/{run_id}.log",
        localrule: True
        params:
            # TODO: We may want more than one directory here, if we are comparing models.
            feedback_directory=lambda wc: str(
                OUT_ROOT / f"data/runs/{wc.run_id}/fdbk_files"
            ),
            # Keeping this as a param. We will create it in run_ffv2 rule.
            output_directory=lambda wc: str(OUT_ROOT / f"data/runs/{wc.run_id}/scores"),
            # TODO: consider including run_ids here?
            experiment_ids=config["ffv2"]["experiment_ids"],
            veri_ens_member=config["ffv2"]["veri_ens_member"],
            catthresholds=json.dumps(config["ffv2"]["catthresholds"]),
            pecthresholds=json.dumps(config["ffv2"]["pecthresholds"]),
            experiment_description=config["ffv2"]["experiment_description"],
            file_description=config["ffv2"]["file_description"],
            domain_table=config["ffv2"]["domain_table"],
            blacklists=config["ffv2"]["blacklists"],
        shell:
            """
            (
                set -euo pipefail
                mkdir -p {params.output_directory}
                uv run {input.script} \
                    --template {input.template} \
                    --namelist {output.namelist} \
                    --experiment_ids {params.experiment_ids} \
                    --veri_ens_member {params.veri_ens_member} \
                    --catthresholds '{params.catthresholds}' \
                    --pecthresholds '{params.pecthresholds}' \
                    --feedback_directories {params.feedback_directory} \
                    --output_directory {params.output_directory} \
                    --experiment_description {params.experiment_description} \
                    --file_description {params.file_description} \
                    --domain_table {params.domain_table} \
                    --blacklists {params.blacklists}
            ) >{log} 2>&1
            """

    rule sarus_pull_ffv2:
        """Pull the FFV2 sarus container image once before the FFV2 job."""
        output:
            touch(OUT_ROOT / "logs/sarus_pull_ffv2.ok"),
        localrule: True
        shell:
            "sarus pull container-registry.meteoswiss.ch/ffv2ctr/ffv2-container:0.1.0-main"

    rule run_ffv2:
        input:
            namelist=rules.generate_ffv2_namelist.output.namelist,
            pull_ok=rules.sarus_pull_ffv2.output,
            # Direct dependency on MEC outputs so that Snakemake re-evaluates this rule
            # when dates change and new fdbk_files are needed (even if scores/ and shiny/
            # already exist from a prior run with different dates).
            mec_files=lambda wc: expand(
                rules.run_mec.output.fdbk_file,
                run_id=wc.run_id,
                init_time=[t.strftime("%Y%m%d%H%M") for t in REFTIMES_MEC],
            ),
        output:
            scores=directory(OUT_ROOT / "data/runs/{run_id}/scores"),
        log:
            OUT_ROOT / "logs/run_ffv2/{run_id}.log",
        params:
            # domain_table and blacklists are locations on Balfrin, that will be
            # mounted into container (with the same filepaths)
            domain_table=rules.generate_ffv2_namelist.params.domain_table,
            blacklists=rules.generate_ffv2_namelist.params.blacklists,
            # QUESTION: Will we want to compare with other models?
            # Need to specify this in order to mount it.
            # Because namelist is a blocking input, and namelist generation
            # blocks on the MEC run, this should be OK to just use as param.
            feedback_directory=rules.generate_ffv2_namelist.params.feedback_directory,
        shell:
            """
            (
                set -euo pipefail
                echo "...time at start of run_ffv2: $(date)"

                # Create the output directory to hold scores, if it does not exist
                mkdir -p {output.scores}

                namelist=$(realpath {input.namelist})
                domain_table={params.domain_table}
                blacklists={params.blacklists}
                # Mount needs to have source as absolute path
                feedback_dir_abs=$(realpath {params.feedback_directory})
                output_dir_abs=$(realpath {output.scores})
                sarus run \
                    --mount=type=bind,source=$namelist,destination=/src/ffv2/SYNOP_DET.nl \
                    --mount=type=bind,source=$domain_table,destination=$domain_table \
                    --mount=type=bind,source=$blacklists,destination=$blacklists \
                    --mount=type=bind,source=$feedback_dir_abs,destination=/src/ffv2/input \
                    --mount=type=bind,source=$output_dir_abs,destination=/src/ffv2/output \
                    container-registry.meteoswiss.ch/ffv2ctr/ffv2-container:0.1.0-main

                echo "...time at end of run_ffv2: $(date)"
            ) >{log} 2>&1
            """

    rule reorganize_ffv2_files:
        input:
            scores=rules.run_ffv2.output.scores,
        output:
            shiny_dir=directory(OUT_ROOT / "data/runs/{run_id}/shiny/"),
        log:
            OUT_ROOT / "logs/reorganize_ffv2_files/{run_id}.log",
        localrule: True
        shell:
            """
            (
                set -euo pipefail
                echo "...time at start of reorganize_ffv2_files: $(date)"

                input_dir_abs=$(realpath {input.scores})
                output_dir_abs=$(realpath {output.shiny_dir})

                # move score files into app-specific subdirectories, for the Shiny app
                # display.
                mkdir -p $output_dir_abs/fdbk_cont/data
                mkdir -p $output_dir_abs/fdbk_cont_bystat/data
                mkdir -p $output_dir_abs/fdbk_cont_ts/data
                mkdir -p $output_dir_abs/fdbk_synop_categ/data
                mkdir -p $output_dir_abs/fdbk_synop_categ_bystat/data
                mkdir -p $output_dir_abs/fdbk_synop_categ_ts/data

                # DET surface continuous scores
                cp $input_dir_abs/CONT_exp* $output_dir_abs/fdbk_cont/data/
                # DET surface continuous scores as time series
                cp $input_dir_abs/CONT_TS_exp* $output_dir_abs/fdbk_cont_ts/data/
                # DET surface continuous by stations
                cp $input_dir_abs/CONT_bs_exp* $output_dir_abs/fdbk_cont_bystat/data/

                # Categorical verification against SYNOP
                cp $input_dir_abs/CATEG_exp* $output_dir_abs/fdbk_synop_categ/data
                cp $input_dir_abs/PEC_exp* $output_dir_abs/fdbk_synop_categ/data

                # Categorical verification against SYNOP by station
                # This is not presently generated, so skip.
                #cp $input_dir_abs/CATEG_TS_exp* $output_dir_abs/fdbk_synop_categ_ts/data

                # Categorical verification against SYNOP as time series
                cp $input_dir_abs/CATEG_bs_exp* $output_dir_abs/fdbk_synop_categ_bystat/data

                echo "...time at end of reorganize_ffv2_files: $(date)"
            ) >{log} 2>&1
            """
