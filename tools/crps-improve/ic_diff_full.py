"""Gate check (task 4 addendum): KENDA-CH1-ifsnames minus REA-L-CH1-ifsnames on the regional
1 km grid, for the 103 variables of the checkpoint's cutout (80 selected by the checkpoint and read
into the input tensor, plus the 23 the select drops). Every E2E/task-5 init at both input times
(t-6h, t): 12 inits x 2 = 24 times. sigma = REA-L-CH1 zarr stdev (statistics 2005-01-01T12..
2022-12-31T23 = the checkpoint's normaliser statistics for the LAM part; for the 23 unused
variables it is just the zarr's own std). Below-ground split for pressure levels (sp < p)."""
import json, sys, numpy as np, zarr
D = '/store_new/mch/msopr/ml/datasets/'
R = zarr.open(D + 'mch-realch1-fdb-1km-2005-2025-1h-pl13-ifsnames-v1.0.zarr', mode='r')
K = zarr.open(D + 'mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr', mode='r')
m = json.load(open('/store_new/mch/msopr/ml/models/stormy-plateau/metadata.json'))
s = m['dataset']['data']['specific']
v80, v103 = s['variables'], s['forward']['forward']['variables']
norm = m['config']['data']['datasets']['data']['processors']['normalizer']['config']
rv, kv = R.attrs['variables'], K.attrs['variables']
computed = [v for v in v103 if v not in rv]
vars_ = [v for v in v103 if v in rv]
print('103:', len(v103), ' 80 selected:', len(v80), ' computed (no zarr):', computed, ' missing in KENDA:', [v for v in vars_ if v not in kv])
inits = ['2025-02-10T00', '2025-03-14T12', '2025-01-03T00', '2025-01-11T12', '2025-01-20T00', '2025-01-28T12',
         '2025-02-06T00', '2025-02-14T12', '2025-02-23T00', '2025-03-03T12', '2025-03-12T00', '2025-03-20T12']
times = sorted({str(np.datetime64(t) - np.timedelta64(h, 'h')) for t in inits for h in (6, 0)})
rd, kd = R['dates'][:].astype('datetime64[s]'), K['dates'][:].astype('datetime64[s]')
std = R['stdev'][:]
def meta(z, v):
    vm = z.attrs.get('variables_metadata', {}).get(v, {})
    return {k: vm.get(k) for k in ('param', 'level', 'levtype', 'units', 'process', 'period') if k in vm} or vm
acc = {v: dict(d=[], ab=[], rmin=np.inf, rmax=-np.inf, kmin=np.inf, kmax=-np.inf, md_above=[], md_below=[], nb=0, n=0) for v in vars_}
for t in times:
    a = R['data'][int(np.where(rd == np.datetime64(t))[0][0]), :, 0, :].astype('f8')
    b = K['data'][int(np.where(kd == np.datetime64(t))[0][0]), :, 0, :].astype('f8')
    sp = a[rv.index('sp')]
    for v in vars_:
        x, y = a[rv.index(v)], b[kv.index(v)]; d = y - x; r = acc[v]
        r['d'].append(d.mean()); r['ab'].append(np.percentile(np.abs(d), 99))
        r['rmin'] = min(r['rmin'], np.nanmin(x)); r['rmax'] = max(r['rmax'], np.nanmax(x))
        r['kmin'] = min(r['kmin'], np.nanmin(y)); r['kmax'] = max(r['kmax'], np.nanmax(y))
        r['nanR'] = r.get('nanR', 0) + int(np.isnan(x).sum()); r['nanK'] = r.get('nanK', 0) + int(np.isnan(y).sum())
        if '_' in v and v.split('_')[1].isdigit():
            below = sp < int(v.split('_')[1]) * 100
            r['nb'] += int(below.sum()); r['n'] += below.size
            if (~below).any(): r['md_above'].append(d[~below].mean())
            if below.any(): r['md_below'].append(d[below].mean())
    print('read', t, file=sys.stderr, flush=True)
rows = []
for v in vars_:
    r = acc[v]; sg = float(std[rv.index(v)])
    kind = ('max' if v in (norm.get('max') or []) else 'none' if v in (norm.get('none') or []) else 'std' if v in (norm.get('std') or []) else 'mean-std') if v in v80 else 'unused'
    rows.append(dict(var=v, used=v in v80, norm=kind, sigma=sg, mean_d=float(np.mean(r['d'])), mean_d_sigma=float(np.mean(r['d']) / sg) if sg else None,
                     p99_abs_sigma=float(np.mean(r['ab']) / sg) if sg else None,
                     realch1_range=[float(r['rmin']), float(r['rmax'])], kenda_range=[float(r['kmin']), float(r['kmax'])],
                     below_frac=(r['nb'] / r['n'] if r['n'] else None),
                     mean_d_sigma_above=(float(np.mean(r['md_above']) / sg) if r['md_above'] else None),
                     mean_d_sigma_below=(float(np.mean(r['md_below']) / sg) if r['md_below'] else None),
                     nan_realch1=r['nanR'], nan_kenda=r['nanK'], meta_realch1=meta(R, v), meta_kenda=meta(K, v)))
rows.sort(key=lambda o: -abs(o['mean_d_sigma'] or 0))
json.dump(dict(times=times, computed=computed, rows=rows), open(sys.argv[1], 'w'), indent=1, default=str)
f = lambda x: '   -  ' if x is None else f'{x:+6.2f}'
for o in rows:
    print(f"{o['var']:8s} {'used' if o['used'] else 'UNUSED':6s} {o['norm']:8s} meanΔ/σ {f(o['mean_d_sigma'])} p99|Δ|/σ {o['p99_abs_sigma']:5.2f} "
          f"above {f(o['mean_d_sigma_above'])} below {f(o['mean_d_sigma_below'])} bfrac {('%4.0f%%' % (100*o['below_frac'])) if o['below_frac'] is not None else '   - '} "
          f"R[{o['realch1_range'][0]:.4g},{o['realch1_range'][1]:.4g}] K[{o['kenda_range'][0]:.4g},{o['kenda_range'][1]:.4g}] nan {o['nan_realch1']}/{o['nan_kenda']} "
          f"units R={o['meta_realch1'].get('units') if isinstance(o['meta_realch1'],dict) else '?'} K={o['meta_kenda'].get('units') if isinstance(o['meta_kenda'],dict) else '?'}")
