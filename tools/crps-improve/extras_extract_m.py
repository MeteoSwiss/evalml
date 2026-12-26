"""extras_extract.py for a run with another ensemble size than 10 (task F1, board 2156). From the evalml checkout:
  extras_extract_m.py MEMBERS extract STATION_DIR INTENSITY_DIR WORKERS RUN      (ONLY=init[,init..] as in extras_extract.py)
The reviewed scripts are not edited. They all take the size from intensity_rows.MEMBERS when they are imported, so it is set before that; every
array shape is checked against it by their own asserts, and every init of RUN must hold exactly MEMBERS member folders."""
import os, runpy, sys
from pathlib import Path
sys.dont_write_bytecode = True; here = Path(__file__).resolve().parent; sys.path[:0] = [str(here)]
m = int(sys.argv.pop(1)); assert 2 <= m <= 50 and sys.argv[1] == "extract"
import intensity_rows as ir
assert ir.MEMBERS == 10 and not {"station_scores", "intensity_inca", "intensity_crps"} & set(sys.modules); ir.MEMBERS = m
only = [i for i in os.environ.get("ONLY", "").split(",") if i]
for i in ir.inits(sys.argv[5]):
    if only and i not in only: continue
    got = sorted(p.name for p in Path(f"output/data/runs/{sys.argv[5]}/{i}/grib").iterdir() if p.is_dir()); assert got == [f"{k:03d}" for k in range(1, m + 1)], (i, got)
import intensity_crps, intensity_inca, station_scores
assert intensity_crps.M == intensity_inca.M == station_scores.M == m; print("members", m, flush=True)
sys.argv[0] = str(here / "extras_extract.py"); runpy.run_path(sys.argv[0], run_name="__main__")
