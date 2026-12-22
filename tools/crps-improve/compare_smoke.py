"""Check 3: smoke run (test-zharm input) vs task-5 runs at 2025-03-03T12, member 001 (seed 1),
all output fields at +0/+6/+12 h, LAM GRIB. 8e9e = overlay-harmonised (should match), 364c = raw."""
import sys, glob
import numpy as np, eccodes
def read(f):
    out = {}
    with open(f, 'rb') as fh:
        while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
            k = (eccodes.codes_get(h, 'shortName'), eccodes.codes_get(h, 'typeOfLevel'), eccodes.codes_get(h, 'level'))
            out[k] = eccodes.codes_get_values(h); eccodes.codes_release(h)
    return out
R = '/scratch/mch/cosuna/varda-crps-improve/eval/output/data/runs'
smoke = sys.argv[1]
for step in (0, 6, 12):
    s = read(glob.glob(f'{R}/{smoke}/202503031200/grib/001/*_{step:03d}.grib')[0])
    for ref in ('forecaster-stormy-plateau-0953/8e9e', 'forecaster-stormy-plateau-0953/364c'):
        r = read(glob.glob(f'{R}/{ref}/202503031200/grib/001/*_{step:03d}.grib')[0])
        common = sorted(set(s) & set(r))
        d = {k[0]: float(np.max(np.abs(s[k] - r[k]))) for k in common}
        same = all(np.array_equal(s[k], r[k]) for k in common)
        print(f'+{step:02d}h vs {ref.split("/")[-1]}: {len(common)} fields, bit-identical={same}, max|d| ' + ', '.join(f'{k}={v:.3g}' for k, v in d.items()))
