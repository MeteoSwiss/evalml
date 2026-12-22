"""Checkpoint denylist (improve_varda-crps, reviewer-1 msg 460 / dev-eval msgs 467, 482).

A checkpoint is refused BEFORE inference when
  - it is itself on the denylist (direct hit): its training run id, its checkpoint `uuid`, or the
    sha256 of the checkpoint file matches an entry; or
  - any ANCESTOR matches (ancestor hit): the run it was forked / warm-started / resumed from
    (`fork_run_id`, `warm_start` path, `parent_uuid`), and recursively that run's ancestors.

The walk goes UPWARD only (child -> parent). A denylisted run's own parent (e.g. stormy-plateau
505f8, the parent of 353a2ed4) and that parent's other children (e.g. an sp-kenda fork of 505f8)
are not affected.

Only checkpoint metadata (`anemoi-metadata/anemoi.json` inside the zip) and file hashes are read,
never weights, scores or outputs.

Denylist file (config/denylist_checkpoints.yaml):
  ancestor_search_roots: [<dir>, ...]   # where `<root>/**/checkpoint/<run_id>/` folders live
  entries:
    - id: <short name>
      reason: <why>                      # required
      run_ids: [<training run id>, ...]
      uuids: [<checkpoint uuid>, ...]
      sha256: [<file sha256>, ...]
      paths: [<run folder>, ...]         # a warm_start path under one of these is a hit
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml

DEFAULT_DENYLIST = Path(__file__).resolve().parents[2] / "config" / "denylist_checkpoints.yaml"
MAX_DEPTH = 20


class DenylistError(RuntimeError):
    """Raised when a checkpoint or one of its ancestors is denylisted."""


@dataclass
class Entry:
    id: str
    reason: str
    run_ids: set = field(default_factory=set)
    uuids: set = field(default_factory=set)
    sha256: set = field(default_factory=set)
    paths: list = field(default_factory=list)


@dataclass
class Denylist:
    entries: list
    ancestor_search_roots: list

    def match_ids(self, *, run_id=None, uuid=None, sha256=None, path=None) -> tuple[Entry, str] | None:
        for e in self.entries:
            if run_id and str(run_id) in e.run_ids:
                return e, f"run_id {run_id}"
            if uuid and str(uuid) in e.uuids:
                return e, f"uuid {uuid}"
            if sha256 and str(sha256) in e.sha256:
                return e, f"sha256 {sha256}"
            if path:
                p = str(path)
                for root in e.paths:
                    if p == root or p.startswith(root.rstrip("/") + "/"):
                        return e, f"path {p}"
        return None


def load_denylist(path: str | Path = DEFAULT_DENYLIST) -> Denylist:
    data = yaml.safe_load(Path(path).read_text()) or {}
    entries = []
    for raw in data.get("entries") or []:
        if not raw.get("reason"):
            raise ValueError(f"denylist entry {raw.get('id')!r} has no reason")
        entries.append(Entry(id=str(raw["id"]), reason=str(raw["reason"]),
                             run_ids={str(x) for x in raw.get("run_ids") or []},
                             uuids={str(x) for x in raw.get("uuids") or []},
                             sha256={str(x).lower() for x in raw.get("sha256") or []},
                             paths=[str(x) for x in raw.get("paths") or []]))
    return Denylist(entries=entries, ancestor_search_roots=[str(x) for x in data.get("ancestor_search_roots") or []])


# --- metadata -----------------------------------------------------------------------------
def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def read_checkpoint_metadata(path: str | Path) -> dict:
    """anemoi.json from the checkpoint zip (metadata only, no weights)."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("anemoi-metadata/anemoi.json")] or \
                [n for n in z.namelist() if n.endswith("anemoi-metadata/ai-models.json")]
        if not names:
            raise ValueError(f"no anemoi metadata in {path}")
        return json.loads(z.read(names[0]))


def identity(meta: dict) -> dict:
    """The checkpoint's own identifiers."""
    return {"run_id": _get(meta, "config", "training", "run_id") or meta.get("run_id"),
            "uuid": meta.get("uuid")}


def parents(meta: dict) -> list[tuple[str, str]]:
    """Immediate ancestors as (kind, value): fork_run_id, warm_start path, parent_uuid."""
    out = []
    for kind, val in (("fork_run_id", _get(meta, "config", "training", "fork_run_id")),
                      ("warm_start", _get(meta, "config", "system", "input", "warm_start")),
                      ("warm_start", _get(meta, "config", "hardware", "files", "warm_start")),
                      ("warm_start", _get(meta, "config", "hardware", "paths", "warm_start")),
                      ("parent_uuid", meta.get("parent_uuid"))):
        if val and (kind, str(val)) not in out:
            out.append((kind, str(val)))
    return out


def sha256_file(path: str | Path, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


# --- ancestor resolution ------------------------------------------------------------------
def _run_dirs(roots: Iterable[str], run_id: str) -> list[Path]:
    hits = []
    for root in roots:
        r = Path(root)
        if r.is_dir():
            hits += [p for p in r.glob(f"*/*/checkpoint/{run_id}") if p.is_dir()]
    return hits


def default_resolver(roots: Iterable[str]) -> Callable[[str, str], dict | None]:
    """Resolve an ancestor reference to its checkpoint metadata, or None if not found locally.
    warm_start: the file itself (or its folder's last/inference-last.ckpt); fork_run_id: the
    `checkpoint/<run_id>/` folder under a search root. parent_uuid cannot be resolved to a file
    and is only matched directly."""
    roots = list(roots)

    def resolve(kind: str, value: str) -> dict | None:
        cands: list[Path] = []
        if kind == "warm_start":
            p = Path(value)
            cands = [p] if p.is_file() else [p / "inference-last.ckpt", p / "last.ckpt"]
        elif kind == "fork_run_id":
            for d in _run_dirs(roots, value):
                cands += [d / "inference-last.ckpt", d / "last.ckpt"]
        for c in cands:
            if c.is_file():
                try:
                    return read_checkpoint_metadata(c)
                except (OSError, ValueError, zipfile.BadZipFile):
                    continue
        return None

    return resolve


# --- the check ----------------------------------------------------------------------------
def check_checkpoint(meta: dict, denylist: Denylist, *, file_sha256: str | None = None,
                     checkpoint_path: str | None = None,
                     resolver: Callable[[str, str], dict | None] | None = None) -> dict:
    """Raise DenylistError on a direct or ancestor hit; return a report dict otherwise.
    The report lists the ancestor chain that was walked and anything left unresolved."""
    if resolver is None:
        resolver = default_resolver(denylist.ancestor_search_roots)
    me = identity(meta)
    hit = denylist.match_ids(run_id=me["run_id"], uuid=me["uuid"],
                             sha256=(file_sha256 or "").lower() or None, path=checkpoint_path)
    if hit:
        e, what = hit
        raise DenylistError(f"checkpoint is denylisted (direct hit, {what}): entry {e.id!r}: {e.reason}")
    walked, unresolved = [], []
    frontier = [(k, v, 1) for k, v in parents(meta)]
    seen = {("run_id", str(me["run_id"])), ("uuid", str(me["uuid"]))}
    while frontier:
        kind, value, depth = frontier.pop(0)
        if (kind, value) in seen:
            continue
        seen.add((kind, value))
        walked.append({"depth": depth, kind: value})
        if kind == "fork_run_id":
            hit = denylist.match_ids(run_id=value)
        elif kind == "warm_start":
            hit = denylist.match_ids(path=value) or denylist.match_ids(run_id=Path(value).parent.name)
        else:
            hit = denylist.match_ids(uuid=value)
        if hit:
            e, what = hit
            raise DenylistError(f"checkpoint descends from a denylisted run (ancestor hit at depth {depth}, "
                                f"{kind} -> {what}): entry {e.id!r}: {e.reason}")
        if depth >= MAX_DEPTH or kind == "parent_uuid":
            continue
        pmeta = resolver(kind, value)
        if pmeta is None:
            unresolved.append({kind: value})
            continue
        pid = identity(pmeta)
        hit = denylist.match_ids(run_id=pid["run_id"], uuid=pid["uuid"])
        if hit:
            e, what = hit
            raise DenylistError(f"checkpoint descends from a denylisted run (ancestor hit at depth {depth}, "
                                f"{what}): entry {e.id!r}: {e.reason}")
        frontier += [(k, v, depth + 1) for k, v in parents(pmeta)]
    return {"status": "PASS", "run_id": me["run_id"], "uuid": me["uuid"], "file_sha256": file_sha256,
            "entries_checked": [e.id for e in denylist.entries], "ancestors_walked": walked,
            "ancestors_unresolved": unresolved}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Check a checkpoint against the denylist (metadata + sha256 only).")
    ap.add_argument("checkpoint", nargs="?", help="checkpoint file (metadata read from the zip; sha256 hashed)")
    ap.add_argument("--metadata", help="anemoi.json instead of reading it from the checkpoint")
    ap.add_argument("--denylist", default=str(DEFAULT_DENYLIST))
    ap.add_argument("--no-sha", action="store_true", help="skip hashing the checkpoint file")
    a = ap.parse_args(argv)
    dl = load_denylist(a.denylist)
    meta = json.loads(Path(a.metadata).read_text()) if a.metadata else read_checkpoint_metadata(a.checkpoint)
    sha = sha256_file(a.checkpoint) if (a.checkpoint and not a.no_sha) else None
    ckpt = str(Path(a.checkpoint).resolve()) if a.checkpoint else None
    try:
        rep = check_checkpoint(meta, dl, file_sha256=sha, checkpoint_path=ckpt)
    except DenylistError as e:
        print(f"FAIL: {e}")
        return 1
    print(f"PASS: run_id={rep['run_id']} uuid={rep['uuid']} sha256={rep['file_sha256']} "
          f"entries={rep['entries_checked']} ancestors={rep['ancestors_walked']} "
          f"unresolved={rep['ancestors_unresolved']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
