# eval/data

## kenda-ich1-zharm-task5.zarr
Sparse overlay of `/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr`
for the task-5 causal test ("KENDA ICs, z harmonised").

- Built by `eval/scripts/build_zharm_zarr.py` (git: evalml branch `crps-eval`, `scripts/` copy).
- All arrays, attributes and data chunks are **symlinks to the original**, except the data chunks of the
  input times listed in `HARMONISED.json` (t-6h and t of the 10 task-5 inits and the 2 E2E inits).
- Those chunks are rewritten with the team-shared rule
  `/scratch/mch/cosuna/varda-crps-improve/ops/vci_harmonise.py:harmonise_z_fields`
  (every pressure level with sp < p: `z_p := z_surf + 98.0665 m^2 s^-2`, the REA-L-CH1 convention),
  imported, not copied, so training and inference use one definition.
- Only `z_<level>` values at below-ground points change (asserted at build time; counts in `HARMONISED.json`).
- Any other time read from this zarr is the raw KENDA value: use it only for the listed inits.
