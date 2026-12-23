"""The 8 CRPS cells of the "do no harm" rule: B vs the reference on one pinned init list (board 1282/1287).

    python -m evalml.crps_cells --config config/milestone-jfm2025.yaml --ref ENV/HASH --B ENV/HASH --out cells.json

Cells: SP_10M, TOT_PREC6, T_2M, PMSL x leads +6..30 h and +36..72 h (every 6 h), region icon. Per cell:
  m(run)  = mean fair CRPS over inits and leads (each verif value is a spatial mean)
  change  = 100 * (m(B) / m(ref) - 1)  in %: a ratio of means, recomputed on the resampled blocks in every draw; never a
            mean of per-init ratios, which dry inits with a reference CRPS near 0 would dominate (board 1289/1290)
  CI      = 90 % percentile interval of `change` from a paired block bootstrap: 7-day blocks of init dates counted from
            2025-01-01, whole blocks drawn with replacement, the same draws for both runs and all cells
  FAIL    if change > +2 and CI lower bound > 0.
alpennordhang and alpensuedseite, the spread-skill ratio and "% outside" (truth below or above all members) are
information only and never enter the verdict.

Refuses (exit 3) unless both runs have the same init-list sha256, inits, members, member seeds (as logged by the
jobs), env_sha256, truth identity and region-mask sha256s, and every init x lead has a finite CRPS. Also refuses
unless the reference ran on kenda-zharm and B on kenda-raw initial conditions (so swapped roles cannot pass), and
unless evalml is a clean tree at a commit that is on a GitHub branch (asked live; no answer = refusal) (board 1300).
"CRPS" is the fair (finite-ensemble) estimator: verification.verify_ensemble calls scores with method="fair".
If B was scored from another config file, pass it as --config-b; both are then checked separately.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from evalml import gate
from evalml.gate import GateError

VARS = ("SP_10M", "TOT_PREC6", "T_2M", "PMSL")
WINDOWS = {"+6..30h": (6, 12, 18, 24, 30), "+36..72h": (36, 42, 48, 54, 60, 66, 72)}
LEADS = tuple(h for w in WINDOWS.values() for h in w)
GATE_REGION = "icon"
INFO_REGIONS = ("alpennordhang", "alpensuedseite")
REGIONS = (GATE_REGION, *INFO_REGIONS)
LIMIT_PCT = 2.0
LEVEL = 0.90
BLOCK_DAYS = 7
BLOCK_ORIGIN = datetime(2025, 1, 1)
N_BOOT = 10_000
RNG_SEED = 20250101
ESTIMATOR = "ratio_of_means"
CRPS_KIND = "fair"
ROLE_IC = {"reference": "kenda-zharm", "B": "kenda-raw"}
REMOTE = "git@github.com:MeteoSwiss/evalml.git"
# identity that both runs must share, with the name used in refusals
SAME = {"dates_sha256": "init-list sha256", "inits": "inits", "members": "members", "seeds": "member seeds",
        "env_sha256": "env sha256", "truth": "truth pin", "region_masks": "region-mask sha256"}


class CellsError(GateError):
    pass


# --- statistics ----------------------------------------------------------------------------------------------------
def block_ids(inits: list[str]) -> np.ndarray:
    return np.array([(datetime.strptime(i, "%Y%m%d%H%M") - BLOCK_ORIGIN).days // BLOCK_DAYS for i in inits])


def block_draws(blocks: np.ndarray, n_boot: int = N_BOOT, seed: int = RNG_SEED) -> np.ndarray:
    """(n_boot, n_inits) weights: how often each init is drawn when whole blocks are resampled."""
    ids, inv = np.unique(blocks, return_inverse=True)
    if len(ids) < 2:
        raise CellsError("need at least 2 blocks for a block bootstrap")
    picks = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    counts = np.stack([(picks == k).sum(axis=1) for k in range(len(ids))], axis=1)
    return counts[:, inv].astype(float)


def cell(ref: np.ndarray, b: np.ndarray, weights: np.ndarray) -> dict:
    """ref, b: (init, lead) fair CRPS."""
    if ref.shape != b.shape or not (np.isfinite(ref).all() and np.isfinite(b).all()):
        raise CellsError("CRPS arrays differ in shape or are not finite")
    r, x = ref.mean(axis=1), b.mean(axis=1)
    if r.mean() <= 0:
        raise CellsError("reference CRPS is not positive: the relative change is undefined")
    boot = 100.0 * ((weights @ x) / (weights @ r) - 1.0)
    lo, hi = np.percentile(boot, [50 * (1 - LEVEL), 50 * (1 + LEVEL)])
    change = 100.0 * (x.mean() / r.mean() - 1.0)
    return {"crps_ref": float(r.mean()), "crps_B": float(x.mean()), "change_pct": float(change),
            "ci90_pct": [float(lo), float(hi)], "fail": bool(change > LIMIT_PCT and lo > 0)}


def spread_skill(d: dict, sel: list[int], members: int) -> float:
    """As workflow/scripts/verification_aggregation.py: sqrt(mean variance) / RMSE of the mean * sqrt((n + 1) / n)."""
    return float(np.sqrt(d["ENS_VAR"][:, sel].mean() / d["MSE"][:, sel].mean() * (members + 1) / members))


def pct_outside(rank_hist: np.ndarray, sel: list[int]) -> float:
    h = rank_hist[:, sel].sum(axis=(0, 1))
    return float(100.0 * (h[0] + h[-1]) / h.sum())


# --- inputs --------------------------------------------------------------------------------------------------------
SEED_LINE = re.compile(r"member (\d+): start on GPU \d+ \(seed (-?\d+)\)")


def member_seeds(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for m, s in SEED_LINE.findall(text):
        if out.setdefault(m, int(s)) != int(s):
            raise CellsError(f"member {m} was started with different seeds")
    return dict(sorted(out.items()))


def experiment_identity(cfg: dict) -> dict:
    """Init list, truth and region masks of one experiment config."""
    from evalml.dates_file import DatesFileError, read_dates_file

    dates = cfg.get("dates")
    if not (isinstance(dates, dict) and dates.get("file") and dates.get("sha256")):
        raise CellsError("the config's dates are not a pinned list (dates: {file, sha256})")
    try:
        inits = [datetime.fromisoformat(t).strftime("%Y%m%d%H%M") for t in read_dates_file(dates["file"], dates["sha256"])]
    except DatesFileError as e:
        raise CellsError(str(e)) from None
    masks = {r: gate.region_mask(gate.region_spec(cfg, r), cfg["truth"]["root"])["sha256"] for r in REGIONS}
    return {"dates_sha256": dates["sha256"], "inits": sorted(inits), "truth": gate.truth_identity(cfg), "region_masks": masks}


def load_run(out_root: Path, run_id: str, ident: dict) -> tuple[dict, dict]:
    """(identity, data); data[region][var][score] has shape (init, lead) or (init, lead, rank)."""
    import xarray as xr

    from evalml.env_identity import split_run_id

    env_id, _ = split_run_id(run_id)
    recf = out_root / f"data/runs/{env_id}/env_record.json"
    if not recf.is_file():
        raise CellsError(f"{recf} missing: env identity unrecorded")
    if not ident["inits"]:
        raise CellsError("no inits to compare")
    tid, steps = ident["truth"], [np.timedelta64(h, "h") for h in LEADS]
    parts, members, seeds, ics = [], set(), {}, set()
    for init in ident["inits"]:
        d = out_root / f"data/runs/{run_id}/{init}"
        f, job, icf = d / f"verif_{tid['verif_hash']}.nc", d / "inference_job.out", d / "ic_label.json"
        for p in (f, job, icf):
            if not p.is_file():
                raise CellsError(f"{run_id} init {init}: {p.name} missing")
        ics.add(json.loads(icf.read_text()).get("ic"))
        seeds[init] = member_seeds(job.read_text(errors="replace"))
        with xr.open_dataset(f) as ds:
            if tid["truth_label"] not in ds["source"].values:
                raise CellsError(f"{f}: truth {tid['truth_label']} not among its sources")
            members.add(int(ds.attrs.get("n_members", -1)))
            lost = [h for h, s in zip(LEADS, steps) if s not in ds["step"].values]
            if lost:
                raise CellsError(f"{run_id} init {init}: leads {lost} missing")
            one: dict = {}
            for r in REGIONS:
                sub = ds.sel(source=run_id, region=r, step=steps)
                if "station_group" in sub.dims:
                    sub = sub.sel(station_group="all")
                sub = sub.squeeze("forecast_reference_time")
                one[r] = {v: {s: sub[f"{v}.{s}"].transpose("step", ...).values.astype(float)
                              for s in ("CRPS", "ENS_VAR", "MSE", "rank_hist")} for v in VARS}
        bad = [(r, v) for r in REGIONS for v in VARS if not np.isfinite(one[r][v]["CRPS"]).all()]
        if bad:
            raise CellsError(f"{run_id} init {init}: CRPS not finite in {bad}")
        parts.append(one)
    if len(members) != 1:
        raise CellsError(f"{run_id}: member counts differ between inits: {sorted(members)}")
    first = seeds[ident["inits"][0]]
    if len(first) != next(iter(members)) or any(s != first for s in seeds.values()):
        raise CellsError(f"{run_id}: member seeds not logged for all members, or they differ between inits")
    if len(ics) != 1 or None in ics:
        raise CellsError(f"{run_id}: ic label not unique: {ics}")
    rec = json.loads(recf.read_text())
    out = {**ident, "run": run_id, "members": next(iter(members)), "seeds": first, "env_sha256": rec["env_sha256"],
           "ic": next(iter(ics))}
    data = {r: {v: {s: np.stack([p[r][v][s] for p in parts]) for s in parts[0][r][v]} for v in VARS} for r in REGIONS}
    return out, data


def check_same(a: dict, b: dict) -> None:
    diffs = [f"{name}: reference {a.get(k)!r}, B {b.get(k)!r}" for k, name in SAME.items()
             if a.get(k) is None or a.get(k) != b.get(k)]
    if diffs:
        raise CellsError("the runs are not comparable: " + "; ".join(diffs))


def check_roles(ref: dict, b: dict) -> None:
    wrong = [f"{role} ran on {d.get('ic')!r}, expected {ROLE_IC[role]!r}" for role, d in (("reference", ref), ("B", b))
             if d.get("ic") != ROLE_IC[role]]
    if wrong:
        raise CellsError("initial conditions do not match the roles (swapped --ref/--B?): " + "; ".join(wrong))


def check_commit(commit: dict, repo: Path | None = None, remote: str = REMOTE) -> dict:
    """The commit record plus the remote branches holding it; refuses a dirty, unknown or unpushed commit."""
    repo = repo or Path(__file__).resolve().parents[2]
    if commit.get("dirty") or not commit.get("commit"):
        raise CellsError(f"evalml tree dirty or unknown ({commit}): commit and push first")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_SSH_COMMAND": "ssh -o BatchMode=yes -o ConnectTimeout=20"}
    try:
        r = subprocess.run(["git", "ls-remote", "--heads", remote], capture_output=True, text=True, env=env, timeout=60)
    except subprocess.TimeoutExpired:
        raise CellsError(f"no answer from {remote}: cannot tell whether {commit['commit'][:12]} is pushed") from None
    if r.returncode or not r.stdout.strip():
        raise CellsError(f"cannot list the branches of {remote}: {r.stderr.strip()[:200]}")
    on = []
    for line in r.stdout.splitlines():
        tip, ref = line.split("\t")
        # a tip unknown locally makes merge-base fail: it then does not count
        if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit["commit"], tip],
                          capture_output=True).returncode == 0:
            on.append(ref.removeprefix("refs/heads/"))
    if not on:
        raise CellsError(f"evalml commit {commit['commit'][:12]} is on no branch of {remote}: push it first")
    return {**commit, "remote": remote, "remote_branches": on}


# --- result --------------------------------------------------------------------------------------------------------
def table(ref_id: dict, ref: dict, b_id: dict, b: dict, n_boot: int = N_BOOT, seed: int = RNG_SEED) -> dict:
    check_same(ref_id, b_id)
    check_roles(ref_id, b_id)
    blocks = block_ids(ref_id["inits"])
    w = block_draws(blocks, n_boot, seed)
    rows = []
    for region in REGIONS:
        for v in VARS:
            for name, leads in WINDOWS.items():
                sel = [LEADS.index(h) for h in leads]
                row = {"region": region, "gate_input": region == GATE_REGION, "var": v, "window": name,
                       **cell(ref[region][v]["CRPS"][:, sel], b[region][v]["CRPS"][:, sel], w)}
                for tag, d in (("ref", ref), ("B", b)):
                    row[f"ssr_{tag}"] = spread_skill(d[region][v], sel, ref_id["members"])
                    row[f"pct_outside_{tag}"] = pct_outside(d[region][v]["rank_hist"], sel)
                if not row["gate_input"]:
                    row["exceeds_limit_info"] = row.pop("fail")
                rows.append(row)
    failed = [f"{r['var']} {r['window']}" for r in rows if r["gate_input"] and r["fail"]]
    return {"verdict": "FAIL" if failed else "PASS", "failed_cells": failed, "n_gate_cells": len(VARS) * len(WINDOWS),
            "crps": CRPS_KIND,
            "rule": f"{CRPS_KIND} CRPS: fail if change > +{LIMIT_PCT:g} % and the {LEVEL:.0%} CI lower bound > 0, region {GATE_REGION}",
            "bootstrap": {"type": "paired block bootstrap by init date", "block_days": BLOCK_DAYS,
                          "block_origin": BLOCK_ORIGIN.isoformat(), "n_blocks": len(set(blocks.tolist())),
                          "inits_per_block": np.unique(blocks, return_counts=True)[1].tolist(),
                          "n_resamples": n_boot, "estimator": ESTIMATOR, "rng": "numpy default_rng", "rng_seed": seed},
            "n_inits": len(ref_id["inits"]), "cells": rows, "reference": ref_id, "B": b_id}


def report(res: dict) -> str:
    out = [f"{res['verdict']}: {len(res['failed_cells'])} of {res['n_gate_cells']} cells fail {res['failed_cells'] or ''}",
           f"n = {res['n_inits']} inits, {res['bootstrap']['n_blocks']} blocks; {res['rule']}",
           f"estimator {res['bootstrap']['estimator']}, bootstrap seed {res['bootstrap']['rng_seed']}",
           f"{'region':<15}{'var':<11}{'window':<10}{'ref':>10}{'B':>10}{'change %':>10}{'90 % CI':>18}  {'':<5}"
           f"{'SSR ref/B':>12}{'% out ref/B':>14}"]
    for r in res["cells"]:
        mark = ("FAIL" if r["fail"] else "ok") if r["gate_input"] else "info"
        ci = f"[{r['ci90_pct'][0]:+.2f}, {r['ci90_pct'][1]:+.2f}]"
        out.append(f"{r['region']:<15}{r['var']:<11}{r['window']:<10}{r['crps_ref']:>10.4g}{r['crps_B']:>10.4g}"
                   f"{r['change_pct']:>+10.2f}{ci:>18}  {mark:<5}{r['ssr_ref']:>6.2f}/{r['ssr_B']:.2f}"
                   f"{r['pct_outside_ref']:>8.0f}/{r['pct_outside_B']:.0f}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evalml.crps_cells", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True, help="experiment config (or its snapshot) the reference was scored with")
    ap.add_argument("--config-b", type=Path, default=None, help="B's config or snapshot, if it is another file")
    ap.add_argument("--ref", required=True, metavar="ENV_ID/RUN_HASH")
    ap.add_argument("--B", required=True, metavar="ENV_ID/RUN_HASH")
    ap.add_argument("--out", type=Path, required=True, help="JSON result; never overwritten")
    a = ap.parse_args(argv)
    import yaml

    from evalml.dataset_pins import PinError
    from evalml.env_identity import EnvIdentityError

    try:
        if a.out.exists():
            raise CellsError(f"{a.out} exists")
        commit = check_commit(gate.evalml_commit())
        files = {"reference": a.config, "B": a.config_b or a.config}
        ids, data = {}, {}
        for role, run in (("reference", a.ref), ("B", a.B)):
            cfg = yaml.safe_load(files[role].read_text())
            ident = experiment_identity(cfg)
            ids[role], data[role] = load_run(Path(cfg["locations"]["output_root"]), run, ident)
        res = table(ids["reference"], data["reference"], ids["B"], data["B"])
        res["configs"] = {k: {"path": str(p.resolve()), "sha256": gate._file_sha(p)} for k, p in files.items()}
        res["evalml"] = commit
        res["created"] = datetime.now().astimezone().isoformat(timespec="seconds")
    except (GateError, PinError, EnvIdentityError, OSError, KeyError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(report(res))
    print(f"wrote {a.out} sha256 {gate._file_sha(a.out)}  evalml {commit['commit'][:12]} on {', '.join(commit['remote_branches'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
