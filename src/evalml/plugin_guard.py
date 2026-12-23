"""Canonical `test-zharm` plugin guard for runs that use an existing venv (`inference_venv`).

improve_varda-crps (board 1002/1021): the canonical read-time z harmonisation is the workspace's
packages/local `vci_anemoi_inference:TestZHarmInput`, installed in the workspace `.venv`. The
evalml copy (tools/crps-improve/vci-anemoi-inference) is retired for new runs.

Before any inference job, `probe_venv` runs the venv's own interpreter (`python -I`, nothing from
evalml on its path) and reports the `anemoi.inference.inputs:test-zharm` entry points, the module
file each one resolves to, the vci_harmonise source sha256, interpreter and package versions and a
sha256 over the installed distributions. `validate` fails closed unless there is exactly one entry,
its value is `vci_anemoi_inference:TestZHarmInput`, its module file resolves under the canonical
`<ws>/packages/local/`, the retired copy is not installed, and importing the plugin pulls in no
packages/local module that env_sha256 does not hash (board 1156/1160). The record goes to
data/runs/{env_id}/venv_check.json; inference_ic_check then asserts that every member log carries
the plugin's `[vci-zharm] registry:` line with the same values (`check_log_provenance`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

GROUP = "anemoi.inference.inputs"
NAME = "test-zharm"
ENTRY_POINT = "vci_anemoi_inference:TestZHarmInput"
RETIRED_DISTS = {"vci-anemoi-inference", "vci_anemoi_inference"}
DEFAULT_CANONICAL_DIR = "/scratch/mch/cosuna/varda-crps-improve/ws/packages/local"

# Runs in the target venv with -I. Prints one JSON object as its last stdout line. Imports the plugin module
# itself (hence anemoi.inference, a few seconds) to list the modules it takes from its own directory
# (packages/local): sys.modules after the import, plus an ast scan of those files so that an import inside a
# function counts too. Writes no bytecode into the workspace.
PROBE = r"""
import ast, hashlib, importlib, importlib.metadata as md, importlib.util, json, os, sys
sys.dont_write_bytecode = True
def origin(mod):
    try:
        s = importlib.util.find_spec(mod)
    except Exception as e:
        return "error: %r" % (e,)
    return os.path.realpath(s.origin) if s is not None and s.origin else None
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.isfile(p) else None
eps = [{"value": e.value, "dist": e.dist.name if e.dist else None,
        "file": origin(e.value.split(":", 1)[0])}
       for e in md.entry_points(group="@GROUP@", name="@NAME@")]
for e in eps:
    e["file_sha256"] = sha(e["file"])
dists = sorted({"%s==%s" % (d.metadata["Name"], d.version) for d in md.distributions()})
# editable sources (anemoi-* checkouts): their code is not captured by the dist list, so record the git
# state of each (HEAD + sha256 of `git diff HEAD` + untracked files). workspace-local is excluded: of it,
# only the plugin and vci_harmonise matter for inference and both are hashed file by file.
import subprocess
editable = {}
for d in md.distributions():
    name = d.metadata["Name"]
    if name == "workspace-local":
        continue
    try:
        du = json.loads(d.read_text("direct_url.json") or "null")
    except Exception:
        du = None
    if not du or not (du.get("dir_info") or {}).get("editable"):
        continue
    path = du["url"].replace("file://", "", 1)
    git = lambda *a: subprocess.run(["git", "-C", path] + list(a), capture_output=True, text=True).stdout
    head = git("rev-parse", "HEAD").strip() or None
    diff = git("diff", "HEAD", "--", ".") + git("ls-files", "--others", "--exclude-standard", "--", ".")
    editable[name] = {"path": path, "git_head": head, "dirty": bool(diff.strip()),
                      "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()}
vh = origin("vci_harmonise")
def local_modules(ep_files):
    # {module: realpath} imported from the plugin directories, or needed lazily by the files found there
    roots = {os.path.dirname(f) for f in ep_files}
    found = {}
    for n, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and any(os.path.realpath(f).startswith(r + os.sep) for r in roots):
            found[n] = os.path.realpath(f)
    todo, seen = list(found.values()), set()
    while todo:
        path = todo.pop()
        if path in seen or not path.endswith(".py"):
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(open(path, "rb").read())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                for r in roots:
                    for c in (os.path.join(r, top + ".py"), os.path.join(r, top, "__init__.py")):
                        if os.path.isfile(c):
                            found.setdefault(top, os.path.realpath(c))
                            todo.append(os.path.realpath(c))
    return dict(sorted(found.items()))
local_error, local = None, {}
try:
    for e in eps:
        importlib.import_module(e["value"].split(":", 1)[0])
    local = local_modules([e["file"] for e in eps if e["file"] and os.path.isfile(e["file"])])
except BaseException as e:
    local_error = "%s: %s" % (type(e).__name__, e)
ver = lambda n: next((d.version for d in md.distributions() if d.metadata["Name"] == n), None)
print(json.dumps({
    "python": sys.executable, "prefix": sys.prefix, "python_version": "%d.%d.%d" % sys.version_info[:3],
    "entry_points": eps,
    "retired_installed": sorted(d.split("==")[0] for d in dists
                                if d.split("==")[0].lower().replace("_", "-") == "vci-anemoi-inference"),
    "vci_harmonise_file": vh, "vci_harmonise_sha256": sha(vh),
    "versions": {n: ver(n) for n in ("anemoi-inference", "anemoi-models", "anemoi-datasets", "torch",
                                     "eccodes", "earthkit-data", "workspace-local")},
    "editable": editable,
    "local_modules": local, "local_modules_error": local_error,
    "n_distributions": len(dists),
    "distributions_sha256": hashlib.sha256("\n".join(dists).encode()).hexdigest(),
}))
""".replace("@GROUP@", GROUP).replace("@NAME@", NAME)


class PluginGuardError(RuntimeError):
    pass


def venv_python(venv: str | Path) -> Path:
    py = Path(venv) / "bin" / "python"
    if not py.exists():
        raise PluginGuardError(f"inference_venv {venv}: no bin/python")
    return py


def probe_venv(venv: str | Path, timeout: int = 300) -> dict:
    """Run PROBE with the venv's interpreter; return its report."""
    py = venv_python(venv)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.pop("VIRTUAL_ENV", None)
    r = subprocess.run([str(py), "-I", "-c", PROBE], capture_output=True, text=True, timeout=timeout, env=env)
    if r.returncode != 0:
        raise PluginGuardError(f"probe of {venv} failed (rc {r.returncode}): {r.stderr.strip()[-800:]}")
    rep = json.loads(r.stdout.strip().splitlines()[-1])
    rep["venv"] = str(venv)
    rep["venv_realpath"] = os.path.realpath(venv)
    from evalml.env_identity import env_sha256_of_probe

    rep["env_sha256"] = env_sha256_of_probe(rep)
    return rep


def check_local_modules(report: dict) -> None:
    """The packages/local modules the plugin imports must be exactly covered by the files env_sha256 hashes (the
    entry-point file and vci_harmonise): anything else could change the inference without changing the env sha."""
    who = report.get("venv")
    if report.get("local_modules_error"):
        raise PluginGuardError(f"{who}: importing the plugin failed: {report['local_modules_error']}")
    local = report.get("local_modules")
    if not local:
        raise PluginGuardError(f"{who}: no list of packages/local modules imported by the plugin")
    hashed = {os.path.realpath(e["file"]) for e in report.get("entry_points") or [] if e.get("file")}
    if report.get("vci_harmonise_file"):
        hashed.add(os.path.realpath(report["vci_harmonise_file"]))
    extra = {n: f for n, f in local.items() if os.path.realpath(f) not in hashed}
    if extra:
        raise PluginGuardError(f"{who}: the plugin imports packages/local modules that env_sha256 does not cover: "
                               f"{extra}; add them to env_sha256 first (new env record)")


def validate(report: dict, canonical_dir: str | Path = DEFAULT_CANONICAL_DIR) -> dict:
    """Fail closed (PluginGuardError) unless the venv has exactly the canonical test-zharm plugin.
    Returns the plugin record that member logs must reproduce."""
    eps = report.get("entry_points") or []
    found = [f"{e.get('value')} ({e.get('dist')}) -> {e.get('file')}" for e in eps]
    if len(eps) != 1:
        raise PluginGuardError(
            f"{report.get('venv')}: {len(eps)} entry points {GROUP}:{NAME} {found}; need exactly one, "
            f"{ENTRY_POINT} from {canonical_dir}")
    ep = eps[0]
    if ep.get("value") != ENTRY_POINT:
        raise PluginGuardError(f"{report.get('venv')}: {GROUP}:{NAME} = {ep.get('value')!r}, expected {ENTRY_POINT!r}")
    f = ep.get("file")
    root = os.path.realpath(canonical_dir)
    if not f or f.startswith("error") or os.path.commonpath([os.path.realpath(f), root]) != root:
        raise PluginGuardError(f"{report.get('venv')}: {ENTRY_POINT} resolves to {f}, not under the canonical {root}")
    if report.get("retired_installed"):
        raise PluginGuardError(
            f"{report.get('venv')}: the retired evalml copy is installed ({report['retired_installed']}); uninstall it")
    if not report.get("vci_harmonise_sha256"):
        raise PluginGuardError(f"{report.get('venv')}: vci_harmonise not importable from the venv")
    check_local_modules(report)
    return {
        "entry_point": ep["value"],
        "module": ep["value"].split(":", 1)[0],
        "file": os.path.realpath(f),
        "file_sha256": ep.get("file_sha256"),
        "vci_harmonise_sha256": report["vci_harmonise_sha256"],
    }


REGISTRY_LINE = re.compile(
    r"\[vci-zharm\] registry: entry_point=(?P<entry_point>\S+) module=(?P<module>\S+) file=(?P<file>\S+) "
    r"file_sha256=(?P<file_sha256>[0-9a-f]{64}) vci_harmonise_sha256=(?P<vci_harmonise_sha256>[0-9a-f]{64})")


def check_log_provenance(log_texts: dict[str, str], expected: dict) -> dict:
    """Every member log must carry >= 1 `[vci-zharm] registry:` line and every such line must equal
    `expected` (from venv_check.json). Returns {log name: n lines}; raises PluginGuardError."""
    if not log_texts:
        raise PluginGuardError("no member logs to check the plugin provenance in")
    counts = {}
    for name, text in log_texts.items():
        recs = [m.groupdict() for m in REGISTRY_LINE.finditer(text)]
        if not recs:
            raise PluginGuardError(f"{name}: no [vci-zharm] registry line (plugin not the canonical one?)")
        for r in recs:
            diff = {k: (r[k], expected.get(k)) for k in r if r[k] != expected.get(k)}
            if diff:
                raise PluginGuardError(f"{name}: [vci-zharm] registry line differs from venv_check: {diff}")
        counts[name] = len(recs)
    return counts


def uses_test_zharm(inference_cfg: dict) -> bool:
    inp = (inference_cfg or {}).get("input")
    return isinstance(inp, dict) and "test-zharm" in inp or inp == "test-zharm"
