"""Expose ICON-CH1/CH2-EPS archive members as evalml ensemble 'runs' (symlinks only)
and write one sbatch script per (model, init) that runs evalml's verification_metrics.py,
plus one aggregation script per model.

Adapted from /scratch/mch/cosuna/crps_eval/icon_ens_setup.py (crps-foehn, 2026-12-11) for
improve_varda-crps. The original is left unchanged. Differences:
  - paths point to /scratch/mch/cosuna/varda-crps-improve/eval
  - the truth source id and verification hash are read from an existing ML run of the same
    experiment, so ICON and ML files share the truth label and file naming
  - the archive member count is checked against the expected size
  - an aggregation sbatch script per model is written as well

evalml's native `baseline` entries take a single member (or mean/median), so they give no
ensemble scores (CRPS, spread, rank histogram); this helper feeds all members to the same
ensemble verification code path that the ML runs use.

usage: icon_ens_setup.py <experiment-config.yaml> <ml-run-dir> <init,init,...>
  e.g. icon_ens_setup.py evalml/config/e2e-sp-kenda-truth.yaml \
         output/data/runs/forecaster-stormy-plateau-0953/73df 202502100000,202503141200
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import xarray as xr
import yaml

BASE = Path("/scratch/mch/cosuna/varda-crps-improve/eval")
EVALML = BASE / "evalml"
RUNS = BASE / "output/data/runs"
LOGS = BASE / "output/logs"
MODELS = {
    # name: (archive root, gribname, n members incl. control, steps spec)
    "ICON-CH1-EPS-ens": ("/store_new/mch/msopr/osm/ICON-CH1-EPS", "i1eff", 11, "0/30/6"),
    "ICON-CH2-EPS-ens": ("/store_new/mch/msopr/osm/ICON-CH2-EPS", "i2eff", 21, "0/72/6"),
}
SBATCH = (
    "#!/bin/bash\n"
    "#SBATCH --account=s83\n#SBATCH --partition=postproc\n#SBATCH --nodes=1\n"
    "#SBATCH --time=01:00:00\n#SBATCH --cpus-per-task={cpus}\n#SBATCH --mem={mem}\n"
    "#SBATCH --job-name={name}\n#SBATCH --output={out}\n"
    "set -euo pipefail\n"
)

cfg = yaml.safe_load(open(sys.argv[1]))
ml_run = Path(sys.argv[2])
inits = sys.argv[3].split(",")

# truth source id and verification hash from the ML run of the same experiment
ml_verif = sorted(ml_run.glob("*/verif_*.nc"))[0]
VERIF_HASH = re.match(r"verif_(\w+)\.nc", ml_verif.name).group(1)
TRUTH_SOURCE_ID = [
    s for s in xr.open_dataset(ml_verif).source.values.tolist() if s.startswith("truth-")
][0]
print(f"verif hash {VERIF_HASH}, truth source id {TRUTH_SOURCE_ID}")

exp = cfg["experiment"]
strat = exp["stratification"]
sys.path.insert(0, str(EVALML / "src"))
from evalml.config import PREDEFINED_REGIONS  # noqa: E402

regions = []
for e in strat["regions"]:
    if e in PREDEFINED_REGIONS:
        regions.append({"type": "bbox", "name": e, "bbox": PREDEFINED_REGIONS[e]})
    else:
        regions.append({"type": "shp", "name": e, "path": f"{strat['root']}/{e}.shp"})
params = ",".join(exp["params"])
thresholds = exp.get("thresholds", {})

for name, (root, gribname, nmem, steps) in MODELS.items():
    first, last, inc = (int(x) for x in steps.split("/"))
    outs = []
    for init in inits:
        t = datetime.strptime(init, "%Y%m%d%H%M")
        cands = sorted(Path(root, f"FCST{t:%y}").glob(f"{t:%y%m%d%H}_*"))
        if not cands:
            sys.exit(f"MISSING archive {name} {init}")
        src = cands[-1] / "grib"
        found = sorted({p.name.rsplit("_", 1)[1] for p in src.glob(f"{gribname}00000000_???")})
        if len(found) != nmem:
            sys.exit(f"{name} {init}: expected {nmem} members, archive has {len(found)}")
        for m in range(nmem):
            d = RUNS / name / init / "grib" / f"{m + 1:03d}"
            d.mkdir(parents=True, exist_ok=True)
            for lt in range(first, last + 1, inc):
                f = src / f"{gribname}{lt // 24:02}{lt % 24:02}0000_{m:03d}"
                if not f.exists():
                    raise FileNotFoundError(f)
                link = d / f"{init}_{lt:03d}.grib"
                if not link.exists():
                    link.symlink_to(f)
        out = RUNS / name / init / f"verif_{VERIF_HASH}.nc"
        outs.append(out)
        log = LOGS / "verification_metrics" / f"{name}-{init}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        job = RUNS / name / init / "verif_job.sh"
        job.write_text(
            SBATCH.format(cpus=24, mem="200G", name=f"verif-{name}-{init}",
                          out=RUNS / name / init / "verif_job.out")
            + f"cd {EVALML}\n"
            "export ECCODES_DEFINITION_PATH=$(realpath .venv/share/eccodes-cosmo-resources/definitions)\n"
            f"[ -s {out} ] && exit 0\n"
            "uv run workflow/scripts/verification_metrics.py"
            f" --forecast {RUNS / name / init / 'grib'} --members {nmem}"
            f" --truth \"{cfg['truth']['root']}\" --reftime {init} --steps \"{steps}\""
            f" --source_id \"{name}\" --truth_source_id \"{TRUTH_SOURCE_ID}\""
            f" --regions '{json.dumps(regions)}' --params \"{params}\""
            f" --threshold_dict \"{thresholds}\" --lapse_rate_correction"
            f" --output {out} > {log} 2>&1\n"
        )
        print(job)
    agg = RUNS / name / f"verif_aggregated_{VERIF_HASH}.nc"
    job = RUNS / name / "agg_job.sh"
    job.write_text(
        SBATCH.format(cpus=24, mem="100G", name=f"agg-{name}", out=RUNS / name / "agg_job.out")
        + f"cd {EVALML}\n"
        "uv run workflow/scripts/verification_aggregation.py "
        + " ".join(str(o) for o in outs)
        + f" --output {agg} > {LOGS / 'verification_metrics_aggregation' / (name + '.log')} 2>&1\n"
    )
    (LOGS / "verification_metrics_aggregation").mkdir(parents=True, exist_ok=True)
    print(job)
