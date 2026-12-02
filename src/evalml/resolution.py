"""Pure, importable resolution helpers shared by the Snakemake workflow and the
standalone publication tooling.

These functions used to live in ``workflow/rules/common.smk`` where they were only
reachable from inside the Snakemake process. They are pure (no Snakemake globals,
no I/O) so that the publication resolver/CLI can reuse the *exact same* logic for
lead-time producibility and baseline label resolution instead of duplicating it.
``common.smk`` now imports thin wrappers around them.
"""

from typing import Iterable

# The workflow's lead-time logic (evalml.leadtimes) is the single implementation;
# re-exported here so the publication tooling resolves lead times identically.
from evalml.leadtimes import resolve_leadtimes  # noqa: F401

# Period-accumulated params verify a [lead - period, lead] window, so they have
# no value at lead times shorter than one step spacing (e.g. no 0h precip map).
# Short and canonical names both appear across the workflow (showcases vs maps).
ACCUMULATED_PARAMS = {"TOT_PREC", "tp"}


def resolve_baseline_id(label: str, baseline_configs: dict) -> str:
    """Resolve a baseline label to its hash-based ID.

    Scorecard / publication configs reference baselines by human-readable label
    (e.g. 'IFS'). This finds the matching baseline_id in ``baseline_configs``
    (a mapping of baseline_id -> config dict). Raises ValueError with the list
    of available labels if the label doesn't match any registered baseline.
    """
    for baseline_id, cfg in baseline_configs.items():
        if cfg.get("label") == label:
            return baseline_id
    available = [cfg.get("label") for cfg in baseline_configs.values()]
    raise ValueError(
        f"No baseline with label {label!r} found. "
        f"Available baseline labels: {available}"
    )


def leadtime_producible(
    steps_spec: str, leadtime: int, param: str | None = None
) -> bool:
    """Whether a single ``leadtime`` (hours) is produced by ``steps_spec``.

    Thin convenience wrapper over :func:`resolve_leadtimes` for the common
    single-lead-time coherence check (publication scoremaps).
    """
    return leadtime in resolve_leadtimes(steps_spec, [leadtime], param=param)


def steps_to_leadtimes(steps_spec: str) -> list[int]:
    """All lead times (hours) produced by a ``start/stop/step`` spec."""
    start, end, step = map(int, steps_spec.split("/"))
    return list(range(start, end + 1, step))


__all__ = [
    "ACCUMULATED_PARAMS",
    "resolve_leadtimes",
    "resolve_baseline_id",
    "leadtime_producible",
    "steps_to_leadtimes",
]


def _coerce_int_list(values: Iterable) -> list[int]:
    """Best-effort coercion of an iterable of lead-time values to ints."""
    return [int(v) for v in values]
