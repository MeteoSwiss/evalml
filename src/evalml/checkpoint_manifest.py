"""Integrity of our own training checkpoints before any eval (board 1302/1303): sha256, run id and step.

Training writes `<PROJECT>/checkpoints/<run_name>/<label>/MANIFEST.json` (label 1k, 2k, 3k, 5k, last) as the last act of
saving a milestone: {run_id, step, label, files: {name: {sha256, bytes}}}. Every checkpoint of a config that lies under
PROJECT must be an inference checkpoint listed there, with the same size and sha256, and its own metadata must carry the
manifest's run id and step; the label must fit the step and the folder. A manifest that
training rebuilt after a crash (status other than "written") hashed the file only afterwards, so its sha256 does not
prove that the save finished: so every member of the checkpoint zip must also pass its CRC, whatever the status. Anything missing or different refuses, so a
half-written file or a milestone without a manifest cannot be evaluated. Checkpoints elsewhere are not covered (they
are reported as such). `submit_guard` runs this for every submission; there is no flag to forget.

    python -m evalml.checkpoint_manifest <PROJECT>/checkpoints/<run_name>/<label>

checks a whole milestone folder without submitting anything (board 1360): every *.ckpt must be listed and the other way
round, with exactly one inference and one training checkpoint. The training checkpoint gets the same checks except the
run id and step inside the file: it has no anemoi metadata, and unpickling it is not worth it here. Exit 0 or 3.
"""

from __future__ import annotations

import json
import os
import re
import sys
import zipfile
from pathlib import Path

from evalml.checkpoint_denylist import identity, read_checkpoint_metadata, sha256_file

PROJECT = Path("/scratch/mch/cosuna/varda-crps-improve")


class CheckpointManifestError(RuntimeError):
    pass


def label_step(label: str) -> int | None:
    """1k -> 1000, step1500 -> 1500; None for `last`, whose step is free."""
    if label == "last":
        return None
    m = re.fullmatch(r"(\d+)k|step(\d+)", label)
    if not m:
        raise CheckpointManifestError(f"unknown milestone label {label!r}")
    return int(m[1]) * 1000 if m[1] else int(m[2])


def config_checkpoints(node) -> set[str]:
    """Every `checkpoint` value anywhere in the config."""
    if isinstance(node, dict):
        own = {str(node["checkpoint"])} if node.get("checkpoint") else set()
        return own.union(*(config_checkpoints(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(config_checkpoints(v) for v in node))
    return set()


def verify(path: Path, project: Path = PROJECT, training: bool = False) -> dict:
    """The checkpoint's verified identity; CheckpointManifestError on anything missing or different."""
    def refuse(msg):
        raise CheckpointManifestError(f"{path}: {msg}")

    parts = path.relative_to(project).parts
    if len(parts) != 4 or parts[0] != "checkpoints":
        refuse(f"not at {project}/checkpoints/<run_name>/<label>/<file>")
    if not path.name.endswith(".ckpt") or (not training and not path.name.startswith("inference-")):
        refuse("not an inference-*.ckpt")
    manf = path.parent / "MANIFEST.json"
    if not manf.is_file():
        refuse("no MANIFEST.json next to it: the milestone is not complete")
    try:
        man = json.loads(manf.read_text())
        run_id, step, label, files = man["run_id"], man["step"], man["label"], man["files"]
        entry, status = files.get(path.name), man.get("status", "not recorded")
        want = (entry["sha256"], entry["bytes"]) if entry is not None else None
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        refuse(f"MANIFEST.json unreadable or incomplete ({type(e).__name__}: {e})")
    if want is None:
        refuse(f"not listed in MANIFEST.json (has {sorted(files)})")
    if not run_id or type(step) is not int:
        refuse(f"MANIFEST.json has no valid run_id/step ({run_id!r}, {step!r})")
    if label != path.parent.name or label_step(label) not in (None, step):
        refuse(f"MANIFEST.json label {label!r} and step {step} do not fit folder {path.parent.name!r}")
    if not path.is_file():
        refuse("file missing")
    if path.stat().st_size != want[1]:
        refuse(f"{path.stat().st_size} bytes, MANIFEST.json says {want[1]}")
    sha = sha256_file(path)
    if sha != want[0]:
        refuse(f"sha256 {sha}, MANIFEST.json says {want[0]}")
    try:
        with zipfile.ZipFile(path) as z:
            if (broken := z.testzip()) is not None:
                raise ValueError(f"CRC error in {broken}")
        meta = None if training else read_checkpoint_metadata(path)
    except Exception as e:  # noqa: BLE001 - zip/JSON errors of any kind mean the same here
        refuse(f"metadata unreadable ({type(e).__name__}: {e})")
    have = None if training else (identity(meta)["run_id"], (meta.get("training") or {}).get("global_step"))
    if not training and have != (run_id, step):
        refuse(f"metadata run_id, step {have}, MANIFEST.json says {(run_id, step)}")
    return {"path": str(path), "sha256": sha, "run_id": run_id, "step": step, "label": label, "status": status,
            "manifest": str(manf), "manifest_sha256": sha256_file(manf)}


def verify_folder(folder: Path, project: Path = PROJECT) -> list[dict]:
    folder, project = Path(os.path.realpath(folder)), Path(os.path.realpath(project))
    if project not in folder.parents:
        raise CheckpointManifestError(f"{folder} is not under {project}")
    ckpts = sorted(folder.glob("*.ckpt"))
    inf = [f for f in ckpts if f.name.startswith("inference-")]
    if len(ckpts) != 2 or len(inf) != 1:
        raise CheckpointManifestError(f"{folder}: expected one training and one inference checkpoint, found {[f.name for f in ckpts]}")
    out = [verify(f, project, training=f not in inf) for f in ckpts]
    listed = json.loads((folder / "MANIFEST.json").read_text())["files"]
    if sorted(listed) != [f.name for f in ckpts]:
        raise CheckpointManifestError(f"{folder}: MANIFEST.json lists {sorted(listed)}, found {[f.name for f in ckpts]}")
    return out


def check_config(cfg: dict, project: Path = PROJECT) -> list[str]:
    """Report lines for every checkpoint of the config."""
    lines, root = [], Path(os.path.realpath(project))
    for c in sorted(config_checkpoints(cfg)):
        real = Path(os.path.realpath(c))  # a link into the project is ours too
        if root not in real.parents:
            lines.append(f"checkpoint {c}: outside {project}, no manifest expected")
            continue
        r = verify(real, root)
        lines.append(f"checkpoint {c}: sha256={r['sha256']} run_id={r['run_id']} step={r['step']} status={r['status']} equals {r['manifest']} "
                     f"(sha256 {r['manifest_sha256']}) and the file's own metadata")
    return lines or ["checkpoint check: no checkpoint in the config"]


def main(argv=None, project: Path = PROJECT) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m evalml.checkpoint_manifest <milestone folder>", file=sys.stderr)
        return 3
    try:
        rows = verify_folder(Path(args[0]), project)
    except (CheckpointManifestError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    for r in rows:
        kind = "inference" if Path(r["path"]).name.startswith("inference-") else "training"
        inside = "run_id and step also match the file's metadata" if kind == "inference" else "run_id and step from the manifest only"
        print(f"OK {kind} {r['path']}\n   sha256={r['sha256']} size, sha256, CRC match; run_id={r['run_id']} step={r['step']} ({inside})")
    print(f"MANIFEST {rows[0]['manifest']} sha256={rows[0]['manifest_sha256']} label={rows[0]['label']} status={rows[0]['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
