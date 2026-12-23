"""Gate tripwire (board 1111; formula confirmed 1155/1157): Alpennordhang T_2M bias at +24..48 h, paired over inits.

Roles (one run each, `<env_id>/<run_hash>`), stormy-plateau except B:
  realch1  REA-L-CH1 ICs (the model's training convention)
  raw      raw KENDA-CH1 ICs (the known artefact)
  zharm    KENDA-CH1 ICs z-harmonised at read time (the reference)
  B        the candidate (sp-kenda-B)
Per init i and role r: x_r(i) = Alpennordhang T_2M BIAS of the 5-member ensemble mean (the verif files score the
ensemble mean), averaged over the leads 24, 30, 36, 42, 48 h.
  D    = mean_i(x_raw - x_realch1), 90 % t CI         (the denominator; frozen once, then a fixed constant)
  ref  = mean_i(x_zharm - x_realch1), 90 % t CI       (reported)
  Brow = mean_i(x_B - x_zharm), 90 % paired t CI, df = n - 1
  %    = 100 * Brow / D, CI scaled by the same D.     Informational: raw - zharm, B - realch1.
  (c) B % < -25: "INFO: overshoot to cold (< -25 %)" (information, not a refusal).

Fails closed (GateError, exit 3) unless
- each role is one run, all roles share one env_sha256 (evalml.env_identity) and z-harm rows one plugin sha;
- all roles have the same inits, every (role, init) has every lead, every verif file has the expected members;
- the per-init verif files are those of `--config`'s truth and verification settings (verif hash, truth label),
  the truth dataset matches its pin, and the Alpennordhang node mask sha256 is recorded (b);
- `--freeze`: D > 0 and D's CI excludes 0 (a); clean evalml tree; no frozen file yet. Writes gate_frozen.json + .sha256.
- with a frozen file: its sha256 matches, and B's inits, leads, members, env sha, truth, verif hash and mask sha
  equal the frozen ones; D, ref and the baseline per-init values are taken from the file.

    python -m evalml.gate --config CFG --realch1 E/H --raw E/H --zharm E/H --freeze
    python -m evalml.gate --config CFG --B E/H                      # against eval/diag/gate_frozen.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

LEADS_H = (24, 30, 36, 42, 48)
BASE_ROLES = ("realch1", "raw", "zharm")
ROLES = BASE_ROLES + ("B",)
REGION = "alpennordhang"
PARAM = "T_2M"
LEVEL = 0.90
MEMBERS = 5
OVERSHOOT_PCT = -25.0
FORMULA = "D=raw-realch1; ref=zharm-realch1; Brow=B-zharm; pct=100*Brow/D (1155/1157)"
DEFAULT_FROZEN = Path(__file__).resolve().parents[3] / "diag" / "gate_frozen.json"
# IC label each baseline role must carry on every init (evalml.ic_label, written by rule inference_ic_check)
ROLE_IC = {"realch1": "reach1", "raw": "kenda-raw", "zharm": "kenda-zharm"}
# identity fields a B call must reproduce exactly from the frozen record
FROZEN_MATCH = ("formula", "level", "region", "param", "leads_h", "members", "env_sha256", "truth", "region_mask")


class GateError(RuntimeError):
    pass


def _t_interval(xs: list[float], level: float = LEVEL) -> list[float]:
    from scipy import stats

    n = len(xs)
    if n < 2:
        raise GateError("need at least 2 inits for an interval")
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sd / math.sqrt(n)
    return [m, m - h, m + h]


def check_identity(rows: list[dict], roles) -> dict:
    """One run per role; one env sha over all roles; one plugin sha over all z-harm rows."""
    by_role = {r: {"sources": set(), "env": set(), "plugin": set()} for r in roles}
    for row in rows:
        r = row["role"]
        if r not in by_role:
            raise GateError(f"unknown role {r!r}")
        by_role[r]["sources"].add(row["source_id"])
        want = ROLE_IC.get(r)
        if not row.get("ic") or (want and row["ic"] != want):
            raise GateError(f"role {r} {row['source_id']} init {row['init']}: ic label {row.get('ic')!r}, "
                            f"need {want or 'a recorded label'}")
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


def per_init_x(rows: list[dict], roles, *, region=REGION, param=PARAM, leads=LEADS_H, members=MEMBERS,
               inits: list[str] | None = None) -> dict:
    """{role: {init: mean bias over leads}}; same inits for all roles, every lead present. With `inits`, only those
    inits are used and every role must have all of them."""
    required = sorted(set(inits)) if inits is not None else None
    if required is not None:
        rows = [r for r in rows if r["init"] in set(required)]
    bad = sorted({(r["role"], r["init"], r.get("n_members")) for r in rows if r.get("n_members") != members})
    if bad:
        raise GateError(f"verif files without {members} members: {bad[:5]}")
    vals: dict = {}
    for r in rows:
        if r["region"] != region or r["param"] != param or int(r["lead_h"]) not in leads:
            continue
        key = (r["role"], r["init"], int(r["lead_h"]))
        if key in vals:
            raise GateError(f"duplicate row {key}")
        vals[key] = float(r["bias"])
    found = {ro: sorted({i for (o, i, _) in vals if o == ro}) for ro in roles}
    first = required or found[roles[0]]
    if not first or any(found[ro] != first for ro in roles):
        raise GateError("inits differ between roles (or none): " + "; ".join(f"{ro}: {found[ro]}" for ro in roles)
                        + (f"; required: {required}" if required else ""))
    missing = [(ro, i, h) for ro in roles for i in first for h in leads if (ro, i, int(h)) not in vals]
    if missing:
        raise GateError(f"missing (role, init, lead) rows: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    out = {ro: {i: sum(vals[(ro, i, int(h))] for h in leads) / len(leads) for i in first} for ro in roles}
    if any(math.isnan(v) for d in out.values() for v in d.values()):
        raise GateError("NaN bias in the tripwire leads")
    return out


def _diff(x: dict, a: str, b: str) -> list[float]:
    return [x[a][i] - x[b][i] for i in sorted(x[a])]


def baseline(x: dict, level=LEVEL) -> dict:
    return {"D_K": _t_interval(_diff(x, "raw", "realch1"), level),
            "ref_K": _t_interval(_diff(x, "zharm", "realch1"), level),
            "raw_minus_zharm_K": _t_interval(_diff(x, "raw", "zharm"), level)}


def check_freezable(base: dict) -> None:
    """(a): the % is only defined for a positive denominator whose own CI excludes 0."""
    d, lo, hi = base["D_K"]
    if d <= 0:
        raise GateError(f"D = raw - REA-L = {d:+.3f} K <= 0: % undefined, not freezing")
    if lo <= 0 <= hi:
        raise GateError(f"D's {int(LEVEL * 100)} % CI [{lo:+.3f}, {hi:+.3f}] K includes 0: not freezing")


def b_row(x: dict, base: dict, level=LEVEL) -> dict:
    """B - zharm (paired), as K and as % of the fixed D; informational B - realch1."""
    brow = _t_interval(_diff(x, "B", "zharm"), level)
    d = base["D_K"][0]
    pct = [100.0 * v / d for v in brow]
    res = {"B_row_K": brow, "pct_of_D": [pct[0], min(pct[1:]), max(pct[1:])],
           "B_minus_realch1_K": _t_interval(_diff(x, "B", "realch1"), level),
           "df": len(x["B"]) - 1}
    res["info"] = ["INFO: overshoot to cold (< -25 %)"] if pct[0] < OVERSHOOT_PCT else []
    return res


# --- identity of truth and region mask (b) ------------------------------------------------------------------------
def _json_hash4(obj) -> str:  # == common.smk generate_json_hash (HASH_LENGTH 4)
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode()).hexdigest()[:4]


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def truth_identity(cfg: dict) -> dict:
    """Truth label + verif hash as common.smk computes them, and the truth dataset's pin."""
    from evalml.dataset_pins import check_pin, fingerprint, load_pins

    exp = cfg.get("experiment") or {}
    if exp.get("station_holdout") or exp.get("score_on_common_points"):
        raise GateError("station_holdout / score_on_common_points set: verif hash not reproduced here, refusing")
    truth = {k: v for k, v in cfg["truth"].items() if k != "label"}
    verif = {"lapse_rate_correction": cfg.get("lapse_rate_correction", True), "station_holdout": []}
    fp = fingerprint(truth["root"])
    pin = check_pin(fp, load_pins())
    return {"truth_label": f"truth-{_json_hash4(truth)}", "verif_hash": _json_hash4({"truth": truth, "verif": verif}),
            "realpath": fp["realpath"], "pin": pin["name"], "uuid": fp["uuid"], "zattrs_sha256": fp["zattrs_sha256"]}


def region_spec(cfg: dict, region: str = REGION) -> dict:
    from evalml.config import PREDEFINED_REGIONS

    strat = (cfg.get("experiment") or {}).get("stratification") or {}
    if region not in (strat.get("regions") or []):
        raise GateError(f"region {region!r} not in the config's stratification.regions")
    if region in PREDEFINED_REGIONS:
        return {"type": "bbox", "name": region, "bbox": PREDEFINED_REGIONS[region]}
    return {"type": "shp", "name": region, "path": f"{strat.get('root', '')}/{region}.shp"}


def region_mask(spec: dict, truth_root: str) -> dict:
    """sha256 of the scoring node mask: the same ShapefileSpatialAggregationMasks call the verification makes, on the
    truth grid; hashed with the shapefile sidecars so a changed polygon or grid shows."""
    import numpy as np
    import xarray as xr
    import zarr

    from verification import ShapefileSpatialAggregationMasks

    g = zarr.open(os.path.realpath(truth_root), mode="r")
    lat, lon = np.asarray(g["latitudes"][:]), np.asarray(g["longitudes"][:])
    ok = np.isfinite(lat) & np.isfinite(lon)
    lat, lon = lat[ok], lon[ok]
    m = ShapefileSpatialAggregationMasks(regions=[spec]).get_masks(
        lat=xr.DataArray(lat, dims="values"), lon=xr.DataArray(lon, dims="values")).sel(region=spec["name"]).values
    h = hashlib.sha256()
    h.update(json.dumps({k: v for k, v in spec.items() if k != "path"}, sort_keys=True).encode())
    files = {}
    if spec["type"] == "shp":
        stem = Path(spec["path"]).with_suffix("")
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            files[ext] = _file_sha(Path(str(stem) + ext))
            h.update(files[ext].encode())
    h.update(np.packbits(m.astype(bool)).tobytes())
    return {"name": spec["name"], "sha256": h.hexdigest(), "n_nodes": int(m.sum()), "n_grid": int(m.size),
            "shapefile_sha256": files}


# --- rows from the per-init verif files --------------------------------------------------------------------------
def rows_from_runs(out_root: Path, role_runs: dict, tid: dict, *, region=REGION, param=PARAM) -> list[dict]:
    """Rows of each run's `verif_<verif hash>.nc` + env_record.json + ic_label.json; truth label asserted."""
    import xarray as xr

    from evalml.env_identity import split_run_id

    rows = []
    for role, run_id in role_runs.items():
        env_id, _ = split_run_id(run_id)
        recf = out_root / f"data/runs/{env_id}/env_record.json"
        if not recf.is_file():
            raise GateError(f"{recf} missing: env identity unrecorded (rule inference_env_record makes it)")
        rec = json.loads(recf.read_text())
        name = f"verif_{tid['verif_hash']}.nc"
        files = sorted((out_root / f"data/runs/{run_id}").glob(f"*/{name}"))
        if not files:
            raise GateError(f"{role} {run_id}: no {name} (scored with another truth or verification setting?)")
        for f in files:
            init = f.parent.name
            icf = f.parent / "ic_label.json"
            if not icf.is_file():
                raise GateError(f"{icf} missing: IC label unrecorded (rule inference_ic_check makes it)")
            ic = json.loads(icf.read_text())
            with xr.open_dataset(f) as ds:
                if tid["truth_label"] not in ds["source"].values:
                    raise GateError(f"{f}: truth {tid['truth_label']} not among sources {list(ds['source'].values)}")
                n_members = int(ds.attrs.get("n_members", -1))
                da = ds[f"{param}.BIAS"].sel(source=run_id, region=region)
                if "station_group" in da.dims:
                    da = da.sel(station_group="all")
                da = da.load()
            for step in da["step"].values:
                h = int(step / 3_600_000_000_000)
                rows.append({"role": role, "source_id": run_id, "env_sha256": rec["env_sha256"],
                             "ic": ic.get("ic"), "plugin_sha256": (ic.get("plugin") or {}).get("file_sha256"),
                             "init": init, "lead_h": h, "region": region, "param": param, "n_members": n_members,
                             "bias": float(da.sel(step=step).squeeze())})
    return rows


# --- freeze / reuse ------------------------------------------------------------------------------------------------
def evalml_commit(repo: Path | None = None) -> dict:
    repo = repo or Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def freeze(x: dict, ident: dict, tid: dict, mask: dict, path: Path, commit: dict, *, members=MEMBERS) -> dict:
    """(a) + write the frozen record and its sha256. Refuses a dirty tree and an existing record."""
    if commit.get("dirty") or not commit.get("commit"):
        raise GateError(f"evalml tree dirty or unknown ({commit}): commit first, then freeze")
    if path.exists():
        raise GateError(f"{path} exists: a frozen record is never overwritten (move it aside explicitly)")
    base = baseline(x)
    check_freezable(base)
    rec = {"formula": FORMULA, "region": REGION, "param": PARAM, "leads_h": list(LEADS_H), "level": LEVEL,
           "members": members, "inits": sorted(x["zharm"]), "n_inits": len(x["zharm"]),
           "x_K": {r: x[r] for r in BASE_ROLES}, **base,
           "runs": {r: ident["runs"][r] for r in BASE_ROLES}, "env_sha256": ident["env_sha256"],
           "plugin_sha256": ident["plugin_sha256"], "truth": tid, "region_mask": mask,
           "evalml": commit, "frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    path.write_text(data)
    sha = hashlib.sha256(data.encode()).hexdigest()
    Path(str(path) + ".sha256").write_text(f"{sha}  {path.name}\n")
    rec["file_sha256"] = sha
    return rec


def load_frozen(path: Path) -> dict:
    data = path.read_bytes()
    side = Path(str(path) + ".sha256")
    if not side.is_file():
        raise GateError(f"{side} missing: frozen record unverifiable")
    want = side.read_text().split()[0]
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise GateError(f"{path}: sha256 {got} != recorded {want} (edited after freezing?)")
    rec = json.loads(data)
    rec["file_sha256"] = got
    return rec


def check_against_frozen(frozen: dict, current: dict) -> None:
    diffs = [f"{k}: frozen {frozen.get(k)!r}, now {current.get(k)!r}" for k in FROZEN_MATCH
             if frozen.get(k) != current.get(k)]
    if diffs:
        raise GateError("differs from the frozen record: " + "; ".join(diffs))


def evaluate_b(b_rows: list[dict], frozen: dict, tid: dict, mask: dict) -> dict:
    """B against the frozen baseline: D, ref and the baseline per-init x come from the record; B must have exactly
    the frozen inits (extra B inits are ignored, missing ones refused)."""
    ident = check_identity(b_rows, ("B",))
    # "now" is what this code would compute, never the record's own values: a record made with other settings refuses
    check_against_frozen(frozen, {"formula": FORMULA, "level": LEVEL, "region": REGION, "param": PARAM,
                                  "leads_h": list(LEADS_H), "members": MEMBERS, "env_sha256": ident["env_sha256"],
                                  "truth": tid, "region_mask": mask})
    xb = per_init_x(b_rows, ("B",), inits=frozen["inits"])["B"]
    if sorted(xb) != frozen["inits"]:
        raise GateError(f"B inits {sorted(xb)} != frozen inits {frozen['inits']}")
    x = {**frozen["x_K"], "B": xb}
    return {**b_row(x, frozen), "B_run": ident["runs"]["B"], "env_sha256": ident["env_sha256"],
            "D_K": frozen["D_K"], "ref_K": frozen["ref_K"], "raw_minus_zharm_K": frozen["raw_minus_zharm_K"],
            "frozen_sha256": frozen["file_sha256"], "n_inits": len(xb)}


def tripwire(rows: list[dict], inits: list[str] | None = None) -> dict:
    """All four roles live (no frozen record): identity, per-init x, baseline, B row."""
    ident = check_identity(rows, ROLES)
    x = per_init_x(rows, ROLES, inits=inits)
    base = baseline(x)
    if base["D_K"][0] == 0:
        raise GateError("D = raw - REA-L is zero: % undefined")
    return {**ident, **base, **b_row(x, base), "n_inits": len(x["zharm"]), "inits": sorted(x["zharm"])}


def parse_inits(spec: str) -> list[str]:
    """`a,b,c` or `@file`; file lines `init` or `run_id:init` (the submit_guard inits file); unique inits."""
    if spec.startswith("@"):
        items = [ln.split("#", 1)[0].strip() for ln in Path(spec[1:]).read_text().splitlines()]
    else:
        items = [x.strip() for x in spec.split(",")]
    out = sorted({(x.split(":", 1)[1] if ":" in x else x) for x in items if x})
    bad = [i for i in out if len(i) != 12 or not i.isdigit()]
    if bad or not out:
        raise GateError(f"inits must be YYYYmmddHHMM: {bad or 'none given'}")
    return out


def _fmt(name: str, v: list[float], unit=" K") -> str:
    return f"{name:<22} {v[0]:+.3f}{unit} [{v[1]:+.3f}, {v[2]:+.3f}]"


def report(res: dict) -> str:
    lines = [f"{REGION} {PARAM} bias of the ensemble mean, mean over +{LEADS_H[0]}..{LEADS_H[-1]} h, "
             f"n={res['n_inits']}, {int(LEVEL * 100)} % t CI",
             _fmt("D raw-REA-L", res["D_K"]), _fmt("ref zharm-REA-L", res["ref_K"]),
             _fmt("(info) raw-zharm", res["raw_minus_zharm_K"])]
    if "B_row_K" in res:
        lines += [_fmt(f"B-zharm (df {res['df']})", res["B_row_K"]),
                  f"{'B as % of D':<22} {res['pct_of_D'][0]:+.0f} % [{res['pct_of_D'][1]:+.0f}, {res['pct_of_D'][2]:+.0f}]",
                  _fmt("(info) B-REA-L", res["B_minus_realch1_K"]), *res["info"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evalml.gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True, help="experiment config the runs were scored with")
    ap.add_argument("--out-root", type=Path, default=None, help="default: the config's locations.output_root")
    for r in ROLES:
        ap.add_argument(f"--{r}", metavar="ENV_ID/RUN_HASH")
    ap.add_argument("--freeze", action="store_true", help="freeze D/ref from realch1/raw/zharm")
    ap.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    ap.add_argument("--inits", default=None,
                    help="comma list of YYYYmmddHHMM inits or @file (lines `init` or `run_id:init`; # comments); "
                         "required for --freeze and live mode")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    import yaml

    from evalml.dataset_pins import PinError

    try:
        inits = parse_inits(a.inits) if a.inits else None
        if inits is None and (a.freeze or not a.frozen.exists()):
            raise GateError("--inits is required for --freeze and for a live (unfrozen) gate")
        cfg = yaml.safe_load(a.config.read_text())
        out_root = a.out_root or Path(cfg["locations"]["output_root"])
        tid = truth_identity(cfg)
        mask = region_mask(region_spec(cfg), cfg["truth"]["root"])
        print(f"truth {tid['pin']} {tid['truth_label']} verif_{tid['verif_hash']}  "
              f"region mask {mask['name']} sha256 {mask['sha256']} ({mask['n_nodes']} nodes)")
        if a.freeze:
            if not all(getattr(a, r) for r in BASE_ROLES):
                raise GateError("--freeze needs --realch1 --raw --zharm")
            rows = rows_from_runs(out_root, {r: getattr(a, r) for r in BASE_ROLES}, tid)
            ident = check_identity(rows, BASE_ROLES)
            res = freeze(per_init_x(rows, BASE_ROLES, inits=inits), ident, tid, mask, a.frozen, evalml_commit())
            print(f"env_sha256 {res['env_sha256']}  plugin_sha256 {res['plugin_sha256']}")
            print(report(res))
            print(f"FROZEN {a.frozen} sha256 {res['file_sha256']}")
        elif a.frozen.exists():
            if not a.B:
                raise GateError("--B needed (a frozen record exists)")
            frozen = load_frozen(a.frozen)
            for r in BASE_ROLES:
                if getattr(a, r) and getattr(a, r) != frozen["runs"][r]:
                    raise GateError(f"--{r} {getattr(a, r)} != frozen {frozen['runs'][r]}")
            res = evaluate_b(rows_from_runs(out_root, {"B": a.B}, tid), frozen, tid, mask)
            print(f"env_sha256 {res['env_sha256']}  frozen {a.frozen} sha256 {res['frozen_sha256']}")
            print(report(res))
        else:
            if not all(getattr(a, r) for r in ROLES):
                raise GateError(f"no frozen record at {a.frozen}: need all of --realch1 --raw --zharm --B")
            res = tripwire(rows_from_runs(out_root, {r: getattr(a, r) for r in ROLES}, tid), inits)
            print(f"env_sha256 {res['env_sha256']}  plugin_sha256 {res['plugin_sha256']}  (NOT FROZEN: D is live)")
            print(report(res))
    except (GateError, PinError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
