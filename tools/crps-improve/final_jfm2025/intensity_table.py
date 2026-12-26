"""Tables from intensity_rows.py output (info only). usage: intensity_table.py --inits FILE --members N OUTDIR REF_RUN B_RUN  (run from the evalml checkout)
CIs: paired 7-day block bootstrap over inits as in evalml.crps_cells (same draws, seed 20250101), 90 %."""
import sys, json, glob, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "src")
import final_common as fc
from evalml.crps_cells import block_ids, block_draws
O, REF, B = sys.argv[1:4]
def load(run):
    fs = sorted(glob.glob(f"{O}/{run.replace('/', '_')}_2*.npz")); fs = fc.keep(fs, lambda f: f[:-4].split("_")[-1])
    ds = [np.load(f) for f in fs]
    return [f[:-4].split("_")[-1] for f in fs], {k: np.stack([d[k] for d in ds]) for k in ds[0].files if k not in ("regions", "leads")}, list(ds[0]["regions"]), list(ds[0]["leads"])
ini, r, R, L = load(REF); ini2, b, R2, _ = load(B); assert ini == ini2 and R == R2
for k in ("q_SP_10M", "q_TOT_PREC6"): assert np.array_equal(r[k][..., 0, :], b[k][..., 0, :]), "truth differs"
w = block_draws(block_ids(ini)); W = {"+6..30h": [L.index(h) for h in range(6, 31, 6)], "+36..72h": [L.index(h) for h in range(36, 73, 6)]}
def ratio(x, y):  # x, y (init,): 100 * (mean x / mean y - 1) with CI
    q = np.percentile(100 * ((w @ x) / (w @ y) - 1), [5, 95]); return f"{100*(x.mean()/y.mean()-1):+6.1f} [{q[0]:+.1f},{q[1]:+.1f}]"
print("== quantiles: mean over inits and leads; % vs truth, 90 % CI")
for v in ("SP_10M", "TOT_PREC6"):
    for reg in ("icon", "alpennordhang", "alpensuedseite"):
        for n, l in W.items():
            for qi, q in enumerate(("p90", "p98", "p99.9")):
                g = lambda d, s: d[f"q_{v}"][:, l, R.index(reg), s, qi].mean(1)
                t = g(r, 0)
                print(f"{v:<10}{reg:<15}{n:<9}{q:<6} truth {t.mean():6.2f} | member: ref {ratio(g(r,3),t)}  B {ratio(g(b,3),t)} | ens mean: ref {100*(g(r,1).mean()/t.mean()-1):+6.1f} B {100*(g(b,1).mean()/t.mean()-1):+6.1f} | member max: ref {100*(g(r,2).mean()/t.mean()-1):+6.1f} B {100*(g(b,2).mean()/t.mean()-1):+6.1f}")
print("== wet fraction TOT_PREC6, ratio to truth (frequency bias)")
for reg in ("icon", "alpennordhang", "alpensuedseite"):
    for n, l in W.items():
        for i, th in enumerate((0.1, 1.0)):
            g = lambda d, s: d["wet"][:, l, R.index(reg), s, i].mean(1); t = g(r, 0)
            print(f"{reg:<15}{n:<9}>= {th} mm truth {t.mean():.3f} | ens mean: ref {g(r,1).mean()/t.mean():.2f} B {g(b,1).mean()/t.mean():.2f} | member: ref {g(r,2).mean()/t.mean():.2f} B {g(b,2).mean()/t.mean():.2f}")
thr = {x["key"]: x["by_q"] for x in json.load(open("../diag/event_thresholds_2024_final.json"))["rows"]}
i = np.load(f"{O}/inca.npz"); it = {t: k for k, t in enumerate(i["times"])}
inca = np.array([[[np.nan] * len(R) if (a, int(h)) in fc.EXCLUDED["inca_events"] else i["p95"][it[str(np.datetime64(f"{a[:4]}-{a[4:6]}-{a[6:8]}T{a[8:10]}", "h") + np.timedelta64(int(h), "h"))]] for h in L] for a in ini])
mv = max(i["times"]); print("max valid time", mv); assert np.datetime64(mv) <= np.datetime64("2025-04-03T00")
print("== region-windows (six Swiss regions, regional thresholds, summed); hits / misses / false alarms; member = mean over the", fc.M, "members")
print("   info only, NOT the pre-registered event evaluation (432 #4): one weather event can count in several regions and windows")
def ev(name, key, d, q, floor, truth):
    for n, l in W.items():
        res = {}
        for tag, x in (("ref", r[d]), ("B", b[d])):
            c = np.zeros((2, 3)); nobs = nw = 0; regs = {}
            for g in R[1:]:
                j = R.index(g); T = thr[f"{key}/{g}"][q]["threshold"]; o = truth(x)[:, l, j]; ok = np.isfinite(o)
                O_ = (o > T)[ok]; nobs += O_.sum(); nw += ok.sum(); regs[g] = int(O_.sum())
                e = (x[:, l, j, 1] > T)[ok]; c[0] += [(e & O_).sum(), (~e & O_).sum(), (e & ~O_).sum()]
                m = (x[:, l, j, 2:] > T)[ok]; c[1] += [(m & O_[:, None]).sum() / fc.M, (~m & O_[:, None]).sum() / fc.M, (m & ~O_[:, None]).sum() / fc.M]
            res[tag] = c
        f = lambda c: f"{c[0]:.1f}/{c[1]:.1f}/{c[2]:.1f} H {c[0]/max(c[0]+c[1],1e-9):.2f} FAR {c[2]/max(c[0]+c[2],1e-9):.2f} FB {(c[0]+c[2])/max(c[0]+c[1],1e-9):.2f}"
        print(f"{name:<8}{q} {n:<9} windows {nw} truth region-windows {nobs} {regs}")
        for tag in res: print(f"     {tag:<4} ens mean {f(res[tag][0])} | member {f(res[tag][1])}")
ev("W", "wind/land2000", "ev_W", "p97", None, lambda x: x[..., 0])
ev("P INCA", "precip/inca", "ev_P", "p98", 10, lambda x: inca)
ev("P KENDA", "precip/kenda", "ev_P", "p98", 10, lambda x: x[..., 0])
