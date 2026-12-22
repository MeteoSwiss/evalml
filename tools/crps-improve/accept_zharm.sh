#!/bin/bash
#SBATCH --account=s83
#SBATCH --partition=postproc
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=accept-zharm
#SBATCH --output=/scratch/mch/cosuna/varda-crps-improve/eval/diag/accept_zharm.out
set -euo pipefail
E=/scratch/mch/cosuna/varda-crps-improve/eval
M=$(mktemp -d /tmp/venv-XXXX)
squashfuse $E/output/data/runs/forecaster-stormy-plateau-0953/venv.squashfs $M
trap 'fusermount -u $M || fusermount3 -u $M || true' EXIT
cd $E
PYTHONPATH=$E/evalml/tools/crps-improve/vci-anemoi-inference/src $M/bin/python -c 'import sys, importlib.util; importlib.util.find_spec("pyproj") and __import__("pyproj"); sys.argv=sys.argv[1:]; exec(open(sys.argv[0]).read())' scripts/accept_zharm_input.py
