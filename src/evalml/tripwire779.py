"""The 779 tripwire: is B's protocol validation loss at step 1000 worse than at step 0? (board 779, 1339, 1347-1387)

    python -m evalml.tripwire779 --dir <P>/runs/sp-kenda-B/protocol_val --step0-job 6008363 --step1000-job ID --out F.json
        [--path-check-job ID]

Reads protocol_val_<tag>_<job>_rank<r>.json of exactly the given jobs (written by ws val_protocol.ProtocolValRecorder).
The ranks of a model group must report the same loss for a sample, which is then counted once. Both tags must hold
the same samples (index and date), n_groups, sample -> group assignment, noise seeds and ranks.
  L0, L1 = mean per-sample combined loss at step 0 and at step 1000
  SE     = standard deviation of the mean of the STEP-0 losses under a bootstrap of whole calendar days (seeded)
  TRIGGERED if L1 > L0 * (1 + max(0.02, 2 * SE / L0)), else CLEAR
A sanity block comes first: a mean ratio >= 2 or <= 0.5, or bit-identical losses (the checkpoint was then not loaded),
gives STOP-AND-LOOK and no verdict. The writer's own `global_step` is reported, not judged: a validate-only job may
not restore it.
Refuses unless evalml is a clean tree at a commit on GitHub's crps-improve/eval-harness, like crps_cells (board 1416).
--path-check-job compares a step-0 validation made through the validate-job path (tag step0v) with step 0 itself; it
is evaluated only on TRIGGERED and never changes the status.

Exit codes: 0 CLEAR, 3 REFUSED (inputs not comparable), 4 TRIGGERED, 5 NOT_EVALUATED (step-1000 files missing or
incomplete: never a pass), 6 STOP-AND-LOOK. TRIGGERED asks for a decision to stop B before 2k; nothing is stopped here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

EXIT = {"CLEAR": 0, "REFUSED": 3, "TRIGGERED": 4, "NOT_EVALUATED": 5, "STOP-AND-LOOK": 6}
LIMIT = 0.02
N_SE = 2.0
N_BOOT = 10_000
RNG_SEED = 779
PATH_TOL = 1e-6


class TripwireError(RuntimeError):
    """The inputs cannot be compared."""


class Incomplete(TripwireError):
    """Files missing, unreadable or cut short."""


def load_tag(d: Path, tag: str, job: str) -> dict:
    """One value per sample, sorted by (index, date): {ids, group, loss, n_groups, ranks, seeds, global_step, files}."""
    name = re.compile(rf"protocol_val_{re.escape(tag)}_(.+)_rank(\d+)\.json")
    found = [(m[1], int(m[2]), f) for f in sorted(d.glob(f"protocol_val_{tag}_*.json")) if (m := name.fullmatch(f.name))]
    others = sorted({j for j, _, _ in found} - {job})
    if others:
        raise TripwireError(f"tag {tag}: files of other jobs {others} next to job {job}")
    if not found:
        raise Incomplete(f"tag {tag}: no files of job {job} in {d}")
    recs, files = {}, {}
    for _, rank, f in found:
        data = f.read_bytes()
        files[f.name] = hashlib.sha256(data).hexdigest()
        try:
            r = json.loads(data)
            rows = [((int(x["dataset_index"]), str(x["t0"])), float(x["loss"])) for x in r["rows"]]
            r = {k: r[k] for k in ("tag", "job", "rank", "group", "n_groups", "seed", "n", "n_expected", "global_step")}
        except (ValueError, KeyError, TypeError) as e:
            raise Incomplete(f"{f.name}: unreadable or incomplete ({type(e).__name__}: {e})") from None
        if (r["tag"], str(r["job"]), r["rank"]) != (tag, job, rank):
            raise TripwireError(f"{f.name}: content says tag, job, rank {(r['tag'], r['job'], r['rank'])}")
        if not rows or not len(rows) == r["n"] == r["n_expected"]:
            raise Incomplete(f"{f.name}: {len(rows)} rows, n={r['n']}, expected {r['n_expected']}")
        if len({k for k, _ in rows}) != len(rows):
            raise TripwireError(f"{f.name}: duplicate samples")
        recs[rank] = (r, dict(rows))
    n_groups = {r["n_groups"] for r, _ in recs.values()}
    if len(n_groups) != 1:
        raise TripwireError(f"tag {tag}: ranks disagree on n_groups {sorted(n_groups)}")
    (n_groups,) = n_groups
    by_group = {g: sorted(k for k, (r, _) in recs.items() if r["group"] == g) for g in {r["group"] for r, _ in recs.values()}}
    if sorted(by_group) != list(range(n_groups)) or sorted(recs) != list(range(len(recs))) or len({len(v) for v in by_group.values()}) != 1:
        raise Incomplete(f"tag {tag}: rank files incomplete, ranks per group {by_group} for {n_groups} groups")
    loss, group, seeds = {}, {}, {}
    for g, ranks in sorted(by_group.items()):
        seeds[g] = sorted({recs[k][0]["seed"] for k in ranks})
        if len(seeds[g]) != 1:
            raise TripwireError(f"tag {tag}: ranks of group {g} used different seeds {seeds[g]}")
        first = recs[ranks[0]][1]
        for k in ranks[1:]:
            other = recs[k][1]
            if set(other) != set(first) or not np.array_equal([other[s] for s in first], list(first.values()), equal_nan=True):
                raise TripwireError(f"tag {tag}: ranks {ranks[0]} and {k} of group {g} disagree")
        if set(first) & set(loss):
            raise TripwireError(f"tag {tag}: a sample appears in more than one group")
        loss.update(first)
        group.update(dict.fromkeys(first, g))
    ids = sorted(loss)
    x = np.array([loss[i] for i in ids])
    if not np.isfinite(x).all():
        raise TripwireError(f"tag {tag}: {int((~np.isfinite(x)).sum())} non-finite losses")
    return {"tag": tag, "job": job, "ids": ids, "group": [group[i] for i in ids], "loss": x, "n_groups": n_groups,
            "ranks": {g: v for g, v in sorted(by_group.items())}, "seeds": {g: v[0] for g, v in seeds.items()},
            "global_step": sorted({r["global_step"] for r, _ in recs.values()}), "files": files,
            "sample_ids_sha256": hashlib.sha256("\n".join(f"{i} {t}" for i, t in ids).encode()).hexdigest()}


def check_same(a: dict, b: dict) -> None:
    diffs = [k for k in ("ids", "n_groups", "group", "seeds", "ranks") if a[k] != b[k]]
    if diffs:
        raise TripwireError(f"{a['tag']} and {b['tag']} differ in {diffs} (sample-id sha256 {a['sample_ids_sha256'][:12]} "
                            f"and {b['sample_ids_sha256'][:12]})")


def day_block_se(loss: np.ndarray, days: list[str], n_boot: int = N_BOOT, seed: int = RNG_SEED) -> tuple[float, int]:
    u, inv = np.unique(days, return_inverse=True)
    if len(u) < 2:
        raise TripwireError("need at least 2 calendar days for the bootstrap")
    s, n = np.bincount(inv, weights=loss), np.bincount(inv)
    picks = np.random.default_rng(seed).integers(0, len(u), size=(n_boot, len(u)))
    return float((s[picks].sum(axis=1) / n[picks].sum(axis=1)).std(ddof=1)), len(u)


def describe(x: np.ndarray) -> dict:
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return {"n": len(x), "mean": float(x.mean()), "p5": float(p5), "p50": float(p50), "p95": float(p95)}


def sanity(l0: np.ndarray, l1: np.ndarray) -> list[str]:
    if l0.mean() <= 0:
        return [f"step-0 mean {l0.mean():.6g} is not positive"]
    ratio, out = l1.mean() / l0.mean(), []
    if ratio >= 2 or ratio <= 0.5:
        out.append(f"mean ratio step1000/step0 = {ratio:.4g}")
    if np.array_equal(l0, l1):
        out.append("per-sample losses are bit-identical")
    return out


def verdict(l0: np.ndarray, l1: np.ndarray, days: list[str], n_boot: int = N_BOOT, seed: int = RNG_SEED) -> dict:
    se, n_days = day_block_se(l0, days, n_boot, seed)
    m0, m1 = float(l0.mean()), float(l1.mean())
    margin = max(LIMIT, N_SE * se / m0)
    return {"status": "TRIGGERED" if m1 > m0 * (1 + margin) else "CLEAR", "L0": m0, "L1": m1, "delta_pct": 100 * (m1 / m0 - 1),
            "SE_step0": se, "two_SE_pct": 200 * se / m0, "margin_pct": 100 * margin, "threshold_L1": m0 * (1 + margin),
            "bootstrap": {"blocks": "calendar days", "n_blocks": n_days, "n_resamples": n_boot, "rng_seed": seed}}


def path_check(s0: dict, v: dict) -> dict:
    check_same(s0, v)
    d = v["loss"] - s0["loss"]
    rel = float(np.max(np.abs(d) / np.abs(s0["loss"])))
    return {"result": "PATH_EQUIVALENT" if rel <= PATH_TOL else "PATH_DIFFERS", "max_abs_delta": float(np.abs(d).max()),
            "mean_delta": float(d.mean()), "max_rel_delta": rel, "tolerance_rel": PATH_TOL, "job": v["job"], "files": v["files"]}


def evaluate(d: Path, job0: str, job1: str, path_job: str | None = None, n_boot: int = N_BOOT) -> dict:
    s0 = load_tag(d, "step0", job0)  # incomplete step-0 files are a refusal: there is nothing to compare with
    res = {"rule": f"TRIGGERED if L1 > L0 * (1 + max({LIMIT}, {N_SE:g} SE / L0)), SE from step 0"}

    def info(s):
        return {k: s[k] for k in ("job", "sample_ids_sha256", "n_groups", "ranks", "seeds", "global_step", "files")} | describe(s["loss"])

    res["step0"] = info(s0)
    try:
        s1 = load_tag(d, "step1000", job1)
    except Incomplete as e:
        return {"status": "NOT_EVALUATED", "reason": str(e), **res}
    res["step1000"] = info(s1)
    check_same(s0, s1)
    bad = sanity(s0["loss"], s1["loss"])
    res["sanity"] = bad or "OK"
    if bad:
        return {"status": "STOP-AND-LOOK", "reason": "; ".join(bad), **res}
    res = {**verdict(s0["loss"], s1["loss"], [t[:10] for _, t in s0["ids"]], n_boot), **res}
    if path_job is not None and res["status"] == "TRIGGERED":
        try:
            res["path_check"] = path_check(s0, load_tag(d, "step0v", path_job))
        except TripwireError as e:
            res["path_check"] = {"result": "NOT_EVALUATED", "reason": str(e)}
    return res


def report(r: dict) -> str:
    out = []
    for tag in ("step0", "step1000"):
        if tag in r:
            t = r[tag]
            out.append(f"{tag:<9} job {t['job']}  n={t['n']}  mean={t['mean']:.6f}  p5={t['p5']:.6f}  p50={t['p50']:.6f}  "
                       f"p95={t['p95']:.6f}  global_step={t['global_step']}  sample-ids sha256={t['sample_ids_sha256']}")
    if "sanity" in r:
        out.append("SANITY: " + ("OK" if r["sanity"] == "OK" else "STOP-AND-LOOK: " + "; ".join(r["sanity"])))
    if "L1" in r:
        out.append(f"L0={r['L0']:.6f}  L1={r['L1']:.6f}  change={r['delta_pct']:+.3f} %  2SE={r['two_SE_pct']:.3f} %  "
                   f"margin=+{r['margin_pct']:.3f} %  threshold L1>{r['threshold_L1']:.6f}")
    if r["status"] != "STOP-AND-LOOK":
        out.append(f"TRIPWIRE: {r['status']}" + (f" ({r['reason']})" if "reason" in r else ""))
    if p := r.get("path_check"):
        out.append(f"PATH CHECK: {p['result']}" + (f"  max|d|={p['max_abs_delta']:.3g} (rel {p['max_rel_delta']:.3g})  "
                   f"mean d={p['mean_delta']:.3g}" if "max_abs_delta" in p else f" ({p['reason']})"))
    return "\n".join(out)


def main(argv=None) -> int:
    from evalml.crps_cells import CellsError, check_commit
    from evalml.gate import evalml_commit

    ap = argparse.ArgumentParser(prog="evalml.tripwire779", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True, help="protocol_val folder (only read)")
    ap.add_argument("--step0-job", required=True)
    ap.add_argument("--step1000-job", required=True)
    ap.add_argument("--path-check-job", default=None, help="job of the step0v files; used only on TRIGGERED")
    ap.add_argument("--out", type=Path, required=True, help="JSON result; never overwritten")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT["REFUSED"] if e.code else 0
    if a.out.exists():
        print(f"REFUSED: {a.out} exists", file=sys.stderr)
        return EXIT["REFUSED"]
    try:
        commit = check_commit(evalml_commit())
        r = evaluate(a.dir, a.step0_job, a.step1000_job, a.path_check_job)
    except (TripwireError, CellsError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT["REFUSED"]
    r |= {"dir": str(a.dir.resolve()), "evalml": commit, "created": datetime.now().astimezone().isoformat(timespec="seconds")}
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(report(r))
    print(f"wrote {a.out} sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}  evalml {commit['commit'][:12]} on {commit['remote_branch']}")
    return EXIT[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
