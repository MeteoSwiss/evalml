"""Task 5 report: 3 IC variants of stormy-plateau on 10 JFM-2025 inits (per-init verif files)."""
import sys, glob, numpy as np, xarray as xr
RUNS = '/scratch/mch/cosuna/varda-crps-improve/eval/output/data/runs/forecaster-stormy-plateau-0953'
variants = dict(arg.split('=') for arg in sys.argv[1:])   # label=run_hash
INITS = ['202501030000','202501111200','202501200000','202501281200','202502060000','202502141200','202502230000','202503031200','202503120000','202503201200']
H = lambda h: np.timedelta64(h, 'h')
def load(h):
    out = {}
    for i in INITS:
        ds = xr.open_dataset(f'{RUNS}/{h}/{i}/verif_028b.nc')
        s = [x for x in ds.source.values if not str(x).startswith('truth')][0]
        sel = dict(source=s, station_group=ds.station_group.values[0])
        sel = {k: v for k, v in sel.items() if k in ds.dims}
        ds = ds.sel(**sel)
        if 'forecast_reference_time' in ds.dims: ds = ds.isel(forecast_reference_time=0)
        out[i] = ds
    return out
D = {lab: load(h) for lab, h in variants.items()}
labs = list(variants); ref = labs[0]
g = lambda ds, v, reg, h: float(ds[v].sel(region=reg, step=H(h)))
print('## CRPS (mean of 10 inits)  [SSR in brackets]')
for reg in ('icon', 'alpennordhang'):
    print(f'### {reg}'); print('| param | variant | +6 | +30 | +48 | +72 |'); print('|---|---|---|---|---|---|')
    for p in ('SP_10M', 'T_2M', 'PMSL', 'TOT_PREC6'):
        for lab in labs:
            c = [np.mean([g(D[lab][i], p + '.CRPS', reg, h) for i in INITS]) for h in (6, 30, 48, 72)]
            # pooled SSR = sqrt(mean spread^2)/sqrt(mean mse)
            s = [np.sqrt(np.mean([g(D[lab][i], p + '.ENS_VAR', reg, h) for i in INITS])) / np.sqrt(np.mean([g(D[lab][i], p + '.MSE', reg, h) for i in INITS])) * np.sqrt(6 / 5) for h in (6, 30, 48, 72)]  # evalml SSR: spread/RMSE*sqrt((n+1)/n), n=5
            fmt = (lambda x: f'{x:.1f}') if p == 'PMSL' else (lambda x: f'{x:.3f}')
            print(f'| {p} | {lab} | ' + ' | '.join(f'{fmt(a)} [{b:.2f}]' for a, b in zip(c, s)) + ' |')
print('\n## Bias vs lead (mean of 10 inits), 0..72 h every 6 h')
for p in ('T_2M', 'PMSL'):
    for reg in ('icon', 'alpennordhang'):
        for lab in labs:
            b = [np.mean([g(D[lab][i], p + '.BIAS', reg, h) for i in INITS]) for h in range(0, 73, 6)]
            f = (lambda x: f'{x:+.0f}') if p == 'PMSL' else (lambda x: f'{x:+.2f}')
            print(f'{p:5s} {reg:13s} {lab:22s} ' + ' '.join(f(x) for x in b))
print('\n## Paired: inits where variant is worse (higher CRPS) than', ref, '; mean ± sd of CRPS(variant) - CRPS(ref)')
for lab in labs[1:]:
    for p in ('T_2M', 'SP_10M'):
        for h in (30, 48):
            for reg in ('icon', 'alpennordhang'):
                d = np.array([g(D[lab][i], p + '.CRPS', reg, h) - g(D[ref][i], p + '.CRPS', reg, h) for i in INITS])
                print(f'{lab:22s} {p:6s} +{h}h {reg:13s} worse in {int((d > 0).sum()):2d}/10   mean {d.mean():+.3f} sd {d.std(ddof=1):.3f}')
print('\n## Per-init bias (pass criterion): T_2M [K] and PMSL [Pa] at +24/+48 h; paired diff (variant - ref) mean ± sd')
for p in ('T_2M', 'PMSL'):
    for reg in ('icon', 'alpennordhang'):
        for h in (24, 48):
            print(f'### {p} {reg} +{h}h'); print('| init | ' + ' | '.join(labs) + ' |'); print('|---|' + '---|' * len(labs))
            f = (lambda x: f'{x:+.0f}') if p == 'PMSL' else (lambda x: f'{x:+.2f}')
            for i in INITS: print(f'| {i[:10]} | ' + ' | '.join(f(g(D[lab][i], p + '.BIAS', reg, h)) for lab in labs) + ' |')
            for lab in labs[1:]:
                d = np.array([g(D[lab][i], p + '.BIAS', reg, h) - g(D[ref][i], p + '.BIAS', reg, h) for i in INITS])
                print(f'paired {lab} - {ref}: mean {f(d.mean())} sd {abs(d.std(ddof=1)):.2f}' if p == 'T_2M' else f'paired {lab} - {ref}: mean {f(d.mean())} sd {d.std(ddof=1):.0f}')
