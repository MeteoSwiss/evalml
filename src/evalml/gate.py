"""Gate tripwire row (board 1111): Alpennordhang T_2M bias at +24...48 h, paired over inits.

Roles (one run each, given as `<env_id>/<run_hash>`):
  reference    harmonised-IC stormy-plateau (the reference model),
  denominator  raw-KENDA-IC stormy-plateau (the known artefact: +1.24 K at +48 h in task 5),
  B            the candidate (sp-kenda-B).
Per init i and role r: x_r(i) = mean of the region's T_2M BIAS over the leads 24, 30, 36, 42, 48 h.
  gap_B(i)   = x_B(i)   - x_reference(i)
  gap_den(i) = x_den(i) - x_reference(i)
Row: mean gap_B with a two-sided 90 % t interval over inits (paired), mean gap_den with its interval,
and gap_B as % of the denominator: 100 * mean(gap_B) / mean(gap_den), interval = the gap_B interval
scaled by the same factor.

Fail closed (GateError) unless:
- every role's rows come from exactly one source and all three share ONE env_sha256 (evalml.env_identity:
  dists + editable anemoi-* git state + plugin + vci_harmonise), and every z-harm row carries the same
  plugin sha256;
- all roles have the same set of inits and every (role, init) has every lead.
The env sha is printed and returned, for the frozen post.

    python -m evalml.gate --out-root output --reference ENV/HASH --denominator ENV/HASH --B ENV/HASH
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

LEADS_H = (24, 30, 36, 42, 48)
ROLES = ("reference", "denominator", "B")


class GateError(RuntimeError):
    pass


def _t_interval(xs: list[float], level: float) -> tuple[float, float, float]:
    from scipy import stats

    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        raise GateError("need at least 2 inits for an interval")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return m, m - h, m + h


def check_identity(rows: list[dict]) -> dict:
    """Same env sha for all roles, same plugin sha for z-harm rows, one source per role."""
    by_role: dict = {r: {"sources": set(), "env": set(), "plugin": set()} for r in ROLES}
    for row in rows:
        r = row["role"]
        if r not in by_role:
            raise GateError(f"unknown role {r!r}")
        by_role[r]["sources"].add(row["source_id"])
        by_role[r]["env"].add(row.get("env_sha256"))
        if row.get("ic") == "kenda-zharm":
            if not row.get("plugin_sha256"):
                raise GateError(f"{row['source_id']} init {row['init']}: z-harm row without plugin sha256")
            by_role[r]["plugin"].add(row["plugin_sha256"])
    for r, v in by_role.items():
        if len(v["sources"]) != 1:
            raise GateError(f"role {r}: need exactly one run, got {sorted(v['sources'])}")
        if len(v["env"]) != 1 or None in v["env"]:
            raise GateError(f"role {r}: env sha256 not unique/recorded: {v['env']}")
    envs = {r: next(iter(v["env"])) for r, v in by_role.items()}
    if len(set(envs.values())) != 1:
        raise GateError(f"env sha256 differs between roles (software mixed inside the rule): {envs}")
    plugins = set().union(*(v["plugin"] for v in by_role.values()))
    if len(plugins) > 1:
        raise GateError(f"z-harm rows with different plugin sha256: {sorted(plugins)}")
    return {"env_sha256": next(iter(envs.values())), "plugin_sha256": next(iter(plugins)) if plugins else None,
            "runs": {r: next(iter(v["sources"])) for r, v in by_role.items()}}


def tripwire(rows: list[dict], *, region: str = "alpennordhang", param: str = "T_2M",
             leads=LEADS_H, level: float = 0.90) -> dict:
    ident = check_identity(rows)
    sel = [r for r in rows if r["region"] == region and r["param"] == param and int(r["lead_h"]) in leads]
    vals: dict = {}
    for r in sel:
        key = (r["role"], r["init"], int(r["lead_h"]))
        if key in vals:
            raise GateError(f"duplicate row {key}")
        vals[key] = float(r["bias"])
    inits = {role: sorted({i for (ro, i, _) in vals if ro == role}) for role in ROLES}
    if any(inits[r] != inits["reference"] for r in ROLES) or not inits["reference"]:
        raise GateError(f"inits differ between roles (or none): " + "; ".join(f"{r}: {inits[r]}" for r in ROLES))
    missing = [(ro, i, h) for ro in ROLES for i in inits["reference"] for h in leads if (ro, i, int(h)) not in vals]
    if missing:
        raise GateError(f"missing (role, init, lead) rows: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    mean = lambda ro, i: sum(vals[(ro, i, int(h))] for h in leads) / len(leads)  # noqa: E731
    ii = inits["reference"]
    gap_b = [mean("B", i) - mean("reference", i) for i in ii]
    gap_d = [mean("denominator", i) - mean("reference", i) for i in ii]
    mb, lb, ub = _t_interval(gap_b, level)
    md, ld, ud = _t_interval(gap_d, level)
    if md == 0:
        raise GateError("denominator gap is zero: % undefined")
    f = 100.0 / md
    return {"region": region, "param": param, "leads_h": list(leads), "level": level, "n_inits": len(ii),
            "inits": ii, "gap_B_K": [mb, lb, ub], "gap_denominator_K": [md, ld, ud],
            "pct_of_denominator": [mb * f, min(lb * f, ub * f), max(lb * f, ub * f)], **ident}


def rows_from_runs(out_root: Path, role_runs: dict, verif_glob: str = "verif_*.nc",
                   region: str = "alpennordhang", param: str = "T_2M") -> list[dict]:
    """Per-init verif files + env_record.json + ic_label.json of each run -> rows for `tripwire`."""
    import xarray as xr

    from evalml.env_identity import split_run_id

    rows = []
    for role, run_id in role_runs.items():
        env_id, _ = split_run_id(run_id)
        rec = json.loads((out_root / f"data/runs/{env_id}/env_record.json").read_text())
        files = sorted((out_root / f"data/runs/{run_id}").glob(f"*/{verif_glob}"))
        if not files:
            raise GateError(f"{role} {run_id}: no per-init verif files")
        for f in files:
            init = f.parent.name
            ic = json.loads((f.parent / "ic_label.json").read_text()) if (f.parent / "ic_label.json").is_file() else {}
            ds = xr.open_dataset(f)
            da = ds[f"{param}.BIAS"].sel(source=run_id, region=region)
            if "station_group" in da.dims:
                da = da.sel(station_group="all")
            for step in da["step"].values:
                h = int(step / 3_600_000_000_000)
                rows.append({"role": role, "source_id": run_id, "env_sha256": rec["env_sha256"],
                             "ic": ic.get("ic"), "plugin_sha256": (ic.get("plugin") or {}).get("file_sha256"),
                             "init": init, "lead_h": h, "region": region, "param": param,
                             "bias": float(da.sel(step=step).squeeze())})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evalml.gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", type=Path, default=Path("output"))
    for r in ROLES:
        ap.add_argument(f"--{r}", required=True, metavar="ENV_ID/RUN_HASH")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        res = tripwire(rows_from_runs(a.out_root, {r: getattr(a, r) for r in ROLES}))
    except GateError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    print(f"env_sha256 {res['env_sha256']}  plugin_sha256 {res['plugin_sha256']}")
    print(f"{res['region']} {res['param']} bias +{res['leads_h'][0]}..{res['leads_h'][-1]} h, n={res['n_inits']}: "
          f"B-ref {res['gap_B_K'][0]:+.3f} K [{res['gap_B_K'][1]:+.3f}, {res['gap_B_K'][2]:+.3f}], "
          f"den-ref {res['gap_denominator_K'][0]:+.3f} K, "
          f"{res['pct_of_denominator'][0]:.0f} % of denominator [{res['pct_of_denominator'][1]:.0f}, {res['pct_of_denominator'][2]:.0f}]")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
