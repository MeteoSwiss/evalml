"""Initial-condition (IC) label of a forecaster run, derived from what the run actually used.

improve_varda-crps guard (reviewer-1): the `ic=` label in tables, dashboards and provenance is never
taken from a separate setting. It is derived per (run, init) from
  1. the resolved anemoi-inference config of every member (`config_NNN.yaml` in the run's init
     directory): input type and, for the plain `test` input, the regional (first) dataset of the
     cutout in the metadata patch it points to;
  2. the members' inference logs: `test-zharm` must have logged at least one
     `[vci-zharm] prognostics state ... harmonised` line per member, every other input none;
and asserted against the run entry's declared `expected_ic`.

Labels: `kenda-zharm` (test-zharm input: read-time harmonisation via ops/vci_harmonise.py),
`kenda-zharm(overlay)` (plain test input on the task-5 harmonised overlay zarr), `kenda-raw`
(plain test input on the KENDA-CH1 zarr), `reach1` (REA-L-CH1 ICs). `kenda-zharm(overlay)`
satisfies `expected_ic: kenda-zharm`.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ZHARM_LINE = re.compile(r"\[vci-zharm\] prognostics state .*harmonised \d+ z levels")
EXPECTED = ("kenda-zharm", "kenda-raw", "reach1")


def _regional_dataset(patch: dict) -> str | None:
    try:
        cutout = patch["config"]["dataloader"]["test"]["datasets"]["data"]["dataset_config"]["dataset"]["cutout"]
        return str(cutout[0]["dataset"])
    except (KeyError, IndexError, TypeError):
        return None


def _label_from_name(key, regional: str | None) -> str:
    if key == "test" and regional:
        name = Path(regional).name
        if "zharm" in name and "ich1" in name:
            return "kenda-zharm(overlay)"
        if name.startswith("mch-ich1-"):
            return "kenda-raw"
        if name.startswith("mch-realch1-"):
            return "reach1"
    return "unknown"


def _label_from_config(cfg: dict, init_dir: Path, pins: dict | None = None) -> tuple[str, dict]:
    """IC label of one resolved inference config. With `pins` (evalml.dataset_pins.load_pins, keyed by
    realpath, never by uuid: the overlay carries raw KENDA's uuid) the regional dataset is identified by
    its realpath's pin `ic_label`; the file-name rule must agree, and an unpinned dataset is `unknown`."""
    inp = cfg.get("input")
    key = next(iter(inp)) if isinstance(inp, dict) and len(inp) == 1 else inp
    ev = {"input": key}
    patch_path = cfg.get("patch_metadata")
    regional = None
    if isinstance(patch_path, str):
        p = Path(patch_path)
        p = p if p.is_absolute() else init_dir / p
        ev["patch_metadata"] = str(p)
        if p.is_file():
            regional = _regional_dataset(yaml.safe_load(p.read_text()))
    ev["regional_dataset"] = regional
    pin_label = None
    if pins is not None and regional:
        import os

        pin = pins.get(os.path.realpath(regional))
        ev["regional_pin"] = pin["name"] if pin else None
        pin_label = pin.get("ic_label") if pin else None
        if pin_label is None:
            ev["label_source"] = "pins: regional dataset not pinned or no ic_label"
    if key == "test-zharm":
        ev["vci_harmonise_path"] = (inp.get(key) or {}).get("vci_harmonise_path")
        if pins is not None and pin_label != "kenda-raw":
            raise ValueError(f"test-zharm must read raw KENDA; regional dataset {regional} is pinned as {pin_label}")
        return "kenda-zharm", ev
    by_name = _label_from_name(key, regional)
    if pins is None:
        ev["label_source"] = "file name"
        return by_name, ev
    if pin_label is None or key != "test":
        return "unknown", ev
    if by_name != pin_label:
        raise ValueError(f"regional dataset {regional}: pinned as {pin_label} but its name says {by_name}")
    ev["label_source"] = "pin (realpath)"
    return pin_label, ev


def derive_ic(init_dir: Path, log_dir: Path, pins: dict | None = None) -> dict:
    """Derive the IC label of one (run, init) and cross-check it with the inference logs.
    Raises ValueError if members disagree or the log evidence contradicts the label."""
    init_dir, log_dir = Path(init_dir), Path(log_dir)
    cfgs = sorted(init_dir.glob("config_*.yaml")) or sorted(init_dir.glob("config.yaml"))
    if not cfgs:
        raise ValueError(f"no resolved inference config in {init_dir}")
    labels, evidence = set(), {}
    for c in cfgs:
        lab, ev = _label_from_config(yaml.safe_load(c.read_text()), init_dir, pins)
        labels.add(lab)
        evidence[c.name] = ev
    if len(labels) != 1:
        raise ValueError(f"members disagree on the IC: {sorted(labels)} in {init_dir}")
    label = labels.pop()
    logs = sorted(log_dir.glob("[0-9][0-9][0-9].log"))
    if not logs:
        raise ValueError(f"no member inference logs in {log_dir}")
    counts = {lg.name: sum(1 for line in lg.read_text(errors="replace").splitlines() if ZHARM_LINE.search(line))
              for lg in logs}
    if label == "kenda-zharm" and min(counts.values()) < 1:
        raise ValueError(f"input test-zharm but no [vci-zharm] harmonisation line in {[k for k, v in counts.items() if v < 1]}")
    if label != "kenda-zharm" and max(counts.values()) > 0:
        raise ValueError(f"label {label} but [vci-zharm] harmonisation lines found: {counts}")
    sha = None
    if label == "kenda-zharm":
        for lg in logs:
            m = re.search(r"\[vci-zharm\] prognostics state .*sha256=([0-9a-f]{64})", lg.read_text(errors="replace"))
            if m:
                sha = m.group(1)
                break
    return {"ic": label, "members": len(cfgs), "zharm_log_lines": counts, "vci_harmonise_sha256": sha,
            "evidence": evidence}


def _uses_zharm(cfg: dict, expected_ic: str | None) -> bool:
    inp = cfg.get("input")
    key = next(iter(inp)) if isinstance(inp, dict) and len(inp) == 1 else inp
    return key == "test-zharm" or expected_ic == "kenda-zharm"


def _runner_name(runner) -> str | None:
    if runner is None:
        return None
    if isinstance(runner, str):
        return runner
    if isinstance(runner, dict) and len(runner) == 1:
        return str(next(iter(runner)))
    return repr(runner)


def check_no_spawn(cfg: dict, *, expected_ic: str | None = None, evalml_parallel: bool = False) -> str:
    """Fail-closed process-model rule for z-harmonised runs (dev-eval msg 996).

    A run whose inference config uses the `test-zharm` input, or whose run entry declares
    `expected_ic: kenda-zharm`, must run the input in the main inference process: the default
    runner, no `cluster`, and no evalml multi-GPU launch (which adds `runner.parallel.cluster=slurm`,
    workflow/rules/inference.smk). anemoi-inference's `runner: parallel` can hand the whole runner,
    input included, to a ComputeSpawner (clusters/manual.py: `mp.set_start_method("spawn")`), and
    the harmonisation is only validated in the main process (fork-only). Any other runner is
    rejected, not just `parallel`, so an unknown spawning runner cannot slip through.

    Returns a one-line OK message; raises ValueError otherwise. Runs that do not use z
    harmonisation are not restricted."""
    if not _uses_zharm(cfg, expected_ic):
        return "OK: no z harmonisation; runner not restricted"
    problems = []
    name = _runner_name(cfg.get("runner"))
    if name not in (None, "default"):
        problems.append(f"runner={name!r} (only the default runner is allowed)")
    if cfg.get("cluster") is not None:
        problems.append(f"cluster={cfg.get('cluster')!r}")
    if evalml_parallel:
        problems.append("evalml multi-GPU launch (adds runner.parallel.cluster=slurm)")
    if problems:
        raise ValueError("test-zharm / expected_ic kenda-zharm must run in the main inference process "
                         "(spawn unsupported, anemoi/inference/clusters/manual.py); found: " + "; ".join(problems))
    return f"OK: z-harmonised run uses runner={name or 'default'} in the main process"


def check_expected(derived: str, expected: str | None) -> None:
    """Raise if the derived label does not satisfy the declared expectation.
    A KENDA-IC run (any `kenda-*` label) must declare `expected_ic`."""
    if expected is None:
        if derived.startswith("kenda") or derived == "unknown":
            raise ValueError(f"derived ic={derived} but the run entry declares no expected_ic")
        return
    if expected not in EXPECTED:
        raise ValueError(f"expected_ic={expected!r} is not one of {EXPECTED}")
    base = derived.split("(")[0]
    if base != expected:
        raise ValueError(f"IC mismatch: run entry expects ic={expected}, run used ic={derived}")


SHA_KEY = re.compile(r"harmonise_sha256$")


def find_train_harmonise_sha(metadata) -> str | None:
    """sha256 of ops/vci_harmonise.py recorded by training in the checkpoint metadata (anemoi.json),
    under any key ending in `harmonise_sha256` (e.g. MLflow param `vci/harmonise_sha256`, or a
    `vci.harmonise_sha256` config entry). Raises if several different values are found."""
    found = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str) and SHA_KEY.search(k) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v):
                    found.add(v)
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(metadata)
    if len(found) > 1:
        raise ValueError(f"checkpoint metadata records several harmonise sha256 values: {sorted(found)}")
    return found.pop() if found else None


TRUE_STR = {"1", "true", "yes", "on"}
FALSE_STR = {"0", "false", "no", "off", ""}


def find_trained_with_harmonise(metadata) -> bool | None:
    """Whether the checkpoint was trained with z harmonisation, from its embedded config:
    `dataloader.vci.harmonise_z` (any key `harmonise_z`) or a `VCI_HARMONISE_Z` record.
    None if not recorded; raises if records disagree."""
    found = set()

    def as_bool(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str) and v.strip().lower() in TRUE_STR | FALSE_STR:
            return v.strip().lower() in TRUE_STR
        return None

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str) and k.split("/")[-1].split(".")[-1] in ("harmonise_z", "VCI_HARMONISE_Z"):
                    b = as_bool(v)
                    if b is not None:
                        found.add(b)
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(metadata)
    if len(found) > 1:
        raise ValueError("checkpoint metadata records harmonise_z both true and false")
    return found.pop() if found else None


def check_harmonise_hash(derived: str, inference_sha: str | None, train_sha_embedded: str | None,
                         train_sha_declared: str | None, allow_mismatch: bool = False,
                         reason: str | None = None, trained_embedded: bool | None = None,
                         trained_declared: bool | None = None, cross_convention_reason: str | None = None) -> dict:
    """Harmonisation-hash rule for KENDA-IC runs (reviewer-1).

    trained-with-harmonisation comes from the checkpoint config (find_trained_with_harmonise), else
    from the run entry's mandatory `trained_with_harmonise`; one of them is required for every
    KENDA-IC run. A checkpoint trained with harmonisation REQUIRES a training hash (checkpoint
    metadata, else run entry `train_harmonise_sha256`), and a kenda-zharm run must match it at
    inference (override: allow_harmonise_hash_mismatch + reason). "Inference hash recorded only" is
    allowed just for checkpoints trained without harmonisation.

    Convention match ("each model runs in the convention it was trained in", reviewer-1): a
    checkpoint trained with harmonisation must run on kenda-zharm ICs (kenda-raw fails); one trained
    without it may run on kenda-zharm ICs only with a run-entry `cross_convention_reason`, which is
    recorded (stormy-plateau: REA-L-trained; harmonised KENDA reproduces its training convention)."""
    base = derived.split("(")[0]
    out = {"inference_harmonise_sha256": inference_sha, "train_harmonise_sha256": None,
           "train_harmonise_sha256_source": None, "trained_with_harmonise": None,
           "trained_with_harmonise_source": None, "harmonise_hash_check": "n/a",
           "cross_convention_reason": None}
    if trained_embedded is not None and trained_declared is not None and trained_embedded != trained_declared:
        raise ValueError(f"run entry trained_with_harmonise={trained_declared} contradicts the checkpoint "
                         f"config (harmonise_z={trained_embedded})")
    trained = trained_embedded if trained_embedded is not None else trained_declared
    if trained is not None:
        out["trained_with_harmonise"] = trained
        out["trained_with_harmonise_source"] = "checkpoint config" if trained_embedded is not None else "run entry"
    if train_sha_embedded and train_sha_declared and train_sha_embedded != train_sha_declared:
        raise ValueError(f"declared train_harmonise_sha256 {train_sha_declared} != checkpoint metadata {train_sha_embedded}")
    train = train_sha_embedded or train_sha_declared
    if train:
        out["train_harmonise_sha256"] = train
        out["train_harmonise_sha256_source"] = "checkpoint metadata" if train_sha_embedded else "run entry"
    if not base.startswith("kenda"):
        return out
    if trained is None:
        raise ValueError("KENDA-IC run: the checkpoint config does not record harmonise_z; declare "
                         "trained_with_harmonise: true|false in the run entry")
    if trained and base == "kenda-raw":
        raise ValueError("convention mismatch: checkpoint trained with harmonisation run on raw KENDA ICs "
                         "(must be kenda-zharm)")
    if not trained and base == "kenda-zharm":
        if not cross_convention_reason:
            raise ValueError("convention mismatch: checkpoint trained without harmonisation run on kenda-zharm ICs; "
                             "set cross_convention_reason in the run entry if intended")
        out["cross_convention_reason"] = cross_convention_reason
    if trained and not train:
        raise ValueError("checkpoint trained with harmonisation but no training hash: not in the checkpoint "
                         "metadata and no train_harmonise_sha256 in the run entry")
    if base != "kenda-zharm":
        out["harmonise_hash_check"] = "n/a (raw KENDA input)"
        return out
    if derived == "kenda-zharm" and not inference_sha:
        raise ValueError("kenda-zharm run but no vci_harmonise sha256 in the inference log")
    if not trained:
        out["harmonise_hash_check"] = "checkpoint trained without harmonisation: inference hash recorded"
        return out
    if inference_sha == train:
        out["harmonise_hash_check"] = "match"
        return out
    if allow_mismatch:
        if not reason:
            raise ValueError("allow_harmonise_hash_mismatch is set but no reason is given")
        out["harmonise_hash_check"] = f"MISMATCH ALLOWED: {reason}"
        return out
    raise ValueError(f"vci_harmonise sha256 at inference {inference_sha} != training {train} "
                     f"({out['train_harmonise_sha256_source']}); set allow_harmonise_hash_mismatch with a reason to accept")
