#!/bin/bash
# Reuse verification results computed before merging main into paper-figures-noleak.
#
# main added station_holdout to the verification hash, so the same truth now maps to a
# new suffix, and main's no-op TOT_PREC filter (AIFS pins anemoi-inference 0.6.3, whose
# filters only see `tp`) changed the AIFS run hash. This script only creates symlinks
# from the new names to the existing files; it never modifies or deletes data.
#
#   KENDA-CH1     f791 -> ed14
#   jretrieve:1,2 6ae6 -> c781
#   AIFS run      6a44 -> f3a4 (directory + inference okfiles)
#   ICON-CH1-CTRL scoremaps: baseline-2162 (0/33/6) -> baseline-7e02 (0/33/1);
#                 a scoremap depends only on the lead time, not on the steps spec
#
# Usage: scripts/relink_reused_verif.sh [--apply]   (default: dry run)
set -euo pipefail

ROOT=/store_new/mch/msopr/ml/evaluation/varda-single_paper
DATA=$ROOT/data
LOGS=$ROOT/logs
APPLY=${1:-}
n_new=0
n_skip=0

link() { # link TARGET LINKNAME  (TARGET relative to LINKNAME's directory, or absolute)
    local target=$1 name=$2
    if [ -e "$name" ] || [ -L "$name" ]; then
        n_skip=$((n_skip + 1))
        return
    fi
    n_new=$((n_new + 1))
    if [ "$APPLY" = "--apply" ]; then
        ln -s "$target" "$name"
    else
        echo "ln -s $target $name"
    fi
}

relink_verif() { # relink_verif PARTICIPANT_DIR OLD NEW
    local dir=$1 old=$2 new=$3
    for f in "$dir"/2*/verif_"$old".nc; do
        [ -e "$f" ] || continue
        link "verif_$old.nc" "$(dirname "$f")/verif_$new.nc"
    done
    # aggregated last, so its link is newer than the per-date links
    if [ -e "$dir/verif_aggregated_$old.nc" ]; then
        link "verif_aggregated_$old.nc" "$dir/verif_aggregated_$new.nc"
    fi
}

# AIFS run directory and inference okfiles
AIFS=$DATA/runs/forecaster-aifs-single-mse-1-4caa
link 6a44 "$AIFS/f3a4"
for ok in "$LOGS"/inference_execute/forecaster-aifs-single-mse-1-4caa/6a44-*.ok \
    "$LOGS"/inference_prepare_forecaster/forecaster-aifs-single-mse-1-4caa/6a44-*.ok; do
    [ -e "$ok" ] || continue
    link "$(basename "$ok")" "${ok/6a44-/f3a4-}"
done

# Verification files: AIFS and the four ICON baselines
for dir in "$AIFS/6a44" \
    "$DATA"/baselines/baseline-7e02 "$DATA"/baselines/baseline-ce47 \
    "$DATA"/baselines/baseline-7342 "$DATA"/baselines/baseline-e0f0; do
    relink_verif "$dir" f791 ed14
    relink_verif "$dir" 6ae6 c781
done

# ICON-CH1-CTRL scoremaps (KENDA-CH1 truth hash ffde)
mkdir_cmd() { if [ "$APPLY" = "--apply" ]; then mkdir -p "$1"; else echo "mkdir -p $1"; fi; }
mkdir_cmd "$DATA/baselines/baseline-7e02/scoremaps"
for f in "$DATA"/baselines/baseline-2162/scoremaps/*_ffde.nc; do
    link "../../baseline-2162/scoremaps/$(basename "$f")" \
        "$DATA/baselines/baseline-7e02/scoremaps/$(basename "$f")"
done

echo "$([ "$APPLY" = "--apply" ] && echo created || echo would create) $n_new links, $n_skip already present"

# Snakemake (--rerun-triggers mtime) compares the mtimes of the links themselves, so
# order them along the DAG: prepare okfiles < inference okfiles < per-date verif <
# aggregated verif. touch -h changes only the links, never the reused files.
if [ "$APPLY" = "--apply" ]; then
    step() { find "$@" -maxdepth 2 -type l -print0 | xargs -0 -r touch -h; sleep 2; }
    step "$LOGS"/inference_prepare_forecaster/forecaster-aifs-single-mse-1-4caa -name 'f3a4-*.ok'
    step "$LOGS"/inference_execute/forecaster-aifs-single-mse-1-4caa -name 'f3a4-*.ok'
    for dir in "$AIFS/6a44" "$DATA"/baselines/baseline-{7e02,ce47,7342,e0f0}; do
        find "$dir" -mindepth 2 -maxdepth 2 -type l \( -name verif_ed14.nc -o -name verif_c781.nc \) -print0 |
            xargs -0 -r touch -h
    done
    sleep 2
    for dir in "$AIFS/6a44" "$DATA"/baselines/baseline-{7e02,ce47,7342,e0f0}; do
        find "$dir" -maxdepth 1 -type l -name 'verif_aggregated_*.nc' -print0 | xargs -0 -r touch -h
    done
    find "$DATA/baselines/baseline-7e02/scoremaps" -type l -print0 | xargs -0 -r touch -h
    echo "link mtimes ordered"

    # main changed these inputs of the AIFS env/prepare jobs in ways that are no-ops
    # for AIFS (requirements identical; QC/holdout staging unused; the extra
    # TOT_PREC filter is not seen by anemoi-inference 0.6.3). Snakemake re-runs a job
    # whose outputs are older than its script regardless of --rerun-triggers, so
    # date these working-tree files before the AIFS run (git ignores mtimes; any
    # checkout that rewrites them undoes this — then run this script again).
    REPO=$(cd "$(dirname "$0")/.." && pwd)
    touch -d 2026-07-01 \
        "$REPO"/workflow/scripts/inference_extract_requirements.py \
        "$REPO"/workflow/scripts/inference_prepare.py \
        "$REPO"/resources/inference/configs/aifs-single-forecaster.yaml
    echo "AIFS inputs dated 2026-07-01"
fi
