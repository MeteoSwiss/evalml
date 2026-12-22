"""`test-zharm`: the anemoi-inference `test` dataset input, plus below-ground geopotential
harmonisation of the regional (LAM) part of every state it builds.

Why an input and not a `pre_processors:` entry: in anemoi-inference 0.11.1 configured
pre-processors are only applied by the ekd/GRIB inputs (inputs/ekd.py); DatasetInput (and so
`test`, used with `use_original_paths`) never calls them, so a pre-processor would be silently
ignored. This input therefore subclasses `TestInput` and harmonises inside create_input_state /
load_forcings_state.

The rule is NOT implemented here: it is imported at run time, read-only, from the team-shared file
given by `vci_harmonise_path` (ops/vci_harmonise.py, function `harmonise_z_array`), the same code the
training reader uses. Its path and sha256 are logged for every state and the run fails hard if
  - the file cannot be loaded or (if `expect_sha256` is set) its sha256 differs,
  - a prognostic state has no z_<level> fields or no `sp` (surface `z`, a constant forcing, is read
    from the same dataset for the state's dates when the state does not carry it),
  - anything other than z_<level> values would change.

Config (anemoi-inference run config):
  input:
    test-zharm:
      use_original_paths: true
      vci_harmonise_path: /scratch/mch/cosuna/varda-crps-improve/ops/vci_harmonise.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from anemoi.inference.inputs.dataset import TestInput

LOG = logging.getLogger(__name__)
ZP = re.compile(r"^z_(\d+)$")


def _load_rule(path: str):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"[vci-zharm] vci_harmonise_path not found: {p}")
    spec = importlib.util.spec_from_file_location("vci_harmonise_shared", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("harmonise_z_array", "Z_OFFSET", "LEVELS_HPA"):
        if not hasattr(mod, attr):
            raise AttributeError(f"[vci-zharm] {p} has no {attr}")
    return mod, hashlib.sha256(p.read_bytes()).hexdigest()


class TestZHarmInput(TestInput):
    """`test` dataset input with z harmonisation on the LAM points (see module docstring)."""

    trace_name = "dataset/test-zharm"
    name = "test"  # the checkpoint dataloader split to open, as for `test`

    def __init__(self, context: Any, metadata: Any, *, vci_harmonise_path: str,
                 expect_sha256: str | None = None, **kwargs: Any) -> None:
        super().__init__(context, metadata, **kwargs)
        self.vci_harmonise_path = str(vci_harmonise_path)
        self._rule, self.vci_harmonise_sha256 = _load_rule(self.vci_harmonise_path)
        if expect_sha256 and expect_sha256 != self.vci_harmonise_sha256:
            raise RuntimeError(f"[vci-zharm] {self.vci_harmonise_path} sha256 {self.vci_harmonise_sha256} "
                               f"!= expected {expect_sha256}")
        self.n_states_harmonised = 0
        LOG.info("[vci-zharm] input %s (purpose=%s): vci_harmonise=%s sha256=%s Z_OFFSET=%r LEVELS_HPA=%s",
                 type(self).__name__, getattr(self, "purpose", None), self.vci_harmonise_path,
                 self.vci_harmonise_sha256, self._rule.Z_OFFSET, list(self._rule.LEVELS_HPA))

    def __repr__(self) -> str:
        return f"TestZHarmInput({self.open_dataset_args}, {self.open_dataset_kwargs}, vci_harmonise={self.vci_harmonise_path})"

    # ------------------------------------------------------------------
    def _lam_mask(self, n_points: int) -> np.ndarray:
        grids = getattr(self.ds, "grids", None)
        if not grids or len(grids) < 2:
            raise RuntimeError(f"[vci-zharm] dataset is not a LAM/global cutout (grids={grids}); refusing to harmonise")
        n_lam, n_full = int(grids[0]), int(sum(grids))
        mask = (np.arange(n_full) < n_lam)[self.grid_indices]
        if mask.shape[0] != n_points:
            raise RuntimeError(f"[vci-zharm] grid size mismatch: fields {n_points}, mask {mask.shape[0]}")
        return mask

    @property
    def _zsurf_ds(self) -> Any:
        # Surface geopotential is a constant forcing, so the prognostic input does not select it;
        # read it from the same dataset (same cutout, same grid) only to evaluate the rule.
        if not hasattr(self, "_zsurf_cache"):
            from anemoi.datasets import open_dataset
            self._zsurf_cache = open_dataset(open_dataset(*self.open_dataset_args, **self.open_dataset_kwargs), select=["z"])
        return self._zsurf_cache

    def _surface_z(self, dates: list) -> np.ndarray:
        ds = self._zsurf_ds
        all_dates = ds.dates
        rows = []
        for d in dates:
            i = np.where(all_dates == np.datetime64(d, "s").astype(all_dates.dtype))[0]
            if len(i) != 1:
                raise RuntimeError(f"[vci-zharm] surface z: date {d} not in dataset")
            rows.append(np.asarray(ds[int(i[0])])[0, 0][self.grid_indices])  # (var=1, ens=1, grid)
        return np.stack(rows)  # (date, grid)

    def _harmonise(self, fields: dict, what: str, required: bool, dates: list | None = None) -> None:
        zvars = [v for v in fields if ZP.match(v)]
        if not zvars:
            if required:
                raise RuntimeError(f"[vci-zharm] {what}: configured but no z_<level> field in the input state "
                                   f"(variables: {sorted(fields)})")
            return
        if "sp" not in fields:
            raise RuntimeError(f"[vci-zharm] {what}: need sp to harmonise {zvars}")
        variables = list(fields)
        arrays = [np.asarray(fields[v]) for v in variables]
        zsrc = "state"
        if "z" not in fields:
            if dates is None:
                raise RuntimeError(f"[vci-zharm] {what}: no surface z in the state and no dates to read it")
            zs = self._surface_z(dates).astype(arrays[0].dtype)
            if zs.shape != arrays[variables.index("sp")].shape:
                raise RuntimeError(f"[vci-zharm] {what}: surface z shape {zs.shape} != sp {arrays[variables.index('sp')].shape}")
            variables.append("z"); arrays.append(zs); zsrc = "dataset"
        x = np.stack(arrays)  # (var, date, grid)
        mask = self._lam_mask(x.shape[-1])
        y = self._rule.harmonise_z_array(x, variables, var_axis=0, grid_mask=mask)
        changed = {}
        for i, v in enumerate(variables):
            if v == "z" and zsrc == "dataset":
                continue  # helper only, not part of the state
            diff = y[i] != x[i]
            if not ZP.match(v):
                if diff.any():
                    raise RuntimeError(f"[vci-zharm] {what}: non-z variable {v} changed")
                continue
            if diff.any() and not mask[np.nonzero(diff)[-1]].all():
                raise RuntimeError(f"[vci-zharm] {what}: {v} changed outside the LAM")
            fields[v] = y[i]
            changed[v] = [int(n) for n in diff.reshape(diff.shape[0], -1).sum(axis=1)] if diff.ndim > 1 else int(diff.sum())
        processed = [v for v in zvars if int(ZP.match(v).group(1)) in tuple(self._rule.LEVELS_HPA)]
        if not processed:
            raise RuntimeError(f"[vci-zharm] {what}: none of {zvars} is in LEVELS_HPA {self._rule.LEVELS_HPA}")
        self.n_states_harmonised += 1
        order = sorted(changed, key=lambda v: -int(ZP.match(v).group(1)))
        LOG.info("[vci-zharm] %s: harmonised %d z levels (surface z from %s), LAM points %d of %d; changed points "
                 "per input step: %s; vci_harmonise=%s sha256=%s",
                 what, len(processed), zsrc, int(mask.sum()), mask.size,
                 ", ".join(f"{v}={changed[v]}" for v in order if np.any(changed[v])) or "none",
                 self.vci_harmonise_path, self.vci_harmonise_sha256)

    def create_input_state(self, *, date: Any = None, constant: bool = False, **kwargs: Any) -> Any:
        state = super().create_input_state(date=date, constant=constant, **kwargs)
        purpose = getattr(self, "purpose", None)
        d0 = np.datetime64(date)
        dates = [d0] if constant else [d0 + np.timedelta64(h) for h in self.metadata.lagged]
        self._harmonise(state["fields"], f"{purpose} state date={date}",
                        required=(purpose == "prognostics" and not constant), dates=dates)
        return state

    def load_forcings_state(self, *, dates: list, current_state: Any) -> Any:
        state = super().load_forcings_state(dates=dates, current_state=current_state)
        self._harmonise(state["fields"], f"{getattr(self, 'purpose', None)} forcings dates={dates}", required=False,
                        dates=list(dates))
        return state
