"""Checks of the z-harmonised KENDA overlay (task 5 variant 3)."""
import json, sys, numpy as np, zarr
sys.path.insert(0, "/scratch/mch/cosuna/varda-crps-improve/ops"); import vci_harmonise as H
D = '/store_new/mch/msopr/ml/datasets/'
R = zarr.open(D + 'mch-realch1-fdb-1km-2005-2025-1h-pl13-ifsnames-v1.0.zarr', mode='r')
K = zarr.open(D + 'mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr', mode='r')
O = zarr.open('/scratch/mch/cosuna/varda-crps-improve/eval/data/kenda-ich1-zharm-task5.zarr', mode='r')
rv, kv = R.attrs['variables'], K.attrs['variables']; assert list(O.attrs['variables']) == list(kv)
times = json.load(open('/scratch/mch/cosuna/varda-crps-improve/eval/data/kenda-ich1-zharm-task5.zarr/HARMONISED.json'))['times']
rd, kd = R['dates'][:].astype('datetime64[s]'), K['dates'][:].astype('datetime64[s]')
std = R['stdev'][:]; levs = H.LEVELS_HPA
acc = {l: dict(raw=[], harm=[], harm_abs=[], n=0) for l in sorted(set(levs) | {600})}; noop_max = 0.0; above_max = 0.0; other_max = 0.0
for t in times:
    a = R['data'][int(np.where(rd == np.datetime64(t))[0][0]), :, 0, :]; ik = int(np.where(kd == np.datetime64(t))[0][0])
    b = K['data'][ik, :, 0, :]; o = O['data'][ik, :, 0, :]
    # no-op on REA-L-CH1 (all 12 levels)
    fr = {v: a[i] for i, v in enumerate(rv)}; hr = H.harmonise_z_fields(fr)
    noop_max = max(noop_max, max(float(np.abs(hr[f'z_{l}'] - fr[f'z_{l}']).max()) for l in levs))
    sp = b[kv.index('sp')]
    for i, v in enumerate(kv):
        d = np.abs(o[i].astype('f8') - b[i])
        if v.startswith('z_') and v[2:].isdigit():
            l = int(v[2:]); below = sp < l * 100
            above_max = max(above_max, float(d[~below].max()) if (~below).any() else 0.0)
            if below.any():
                s = std[rv.index(v)]; ra = a[rv.index(v)][below].astype('f8')
                acc[l]['raw'].append((b[i][below] - ra).mean() / s); acc[l]['harm'].append((o[i][below] - ra).mean() / s)
                acc[l]['harm_abs'].append(np.abs(o[i][below] - ra).max() / s); acc[l]['n'] += int(below.sum())
        else:
            other_max = max(other_max, float(d.max()))
# an unchanged (symlinked) time reads identically
ik = int(np.where(kd == np.datetime64('2025-02-11T00'))[0][0]); same = bool(np.array_equal(O['data'][ik], K['data'][ik], equal_nan=True))
print(f'times {len(times)}; no-op on REA-L-CH1 (12 levels) max|dz| = {noop_max:.3g} m2/s2')
print(f'above-ground z_p max|harm-raw| = {above_max:.3g}; all non-z_p variables max|harm-raw| = {other_max:.3g}; unchanged time 2025-02-11T00 identical: {same}')
for l in acc:
    r = acc[l]
    if r['n']: print(f'z_{l:<4d} below-ground pts/time {r["n"]/len(times):9.0f}  mean (KENDA-REA-L)/sigma raw {np.mean(r["raw"]):+6.3f} -> harmonised {np.mean(r["harm"]):+7.4f}  max|harm-REA-L|/sigma {max(r["harm_abs"]):.4f}')
    else: print(f'z_{l:<4d} no below-ground points')
