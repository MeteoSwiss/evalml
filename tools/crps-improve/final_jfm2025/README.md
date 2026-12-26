# Final January-March 2025 evaluation (task F1)

Table scripts for B step 5000 against the reference: 65 inits x 20 members, all results "info".
The files are byte-identical to the ones that produced the reviewed tables (sha256 in RUNS.md), so they are not reformatted.

- They run from the evalml checkout and expect the workspace layout `eval/{evalml,scripts/final_jfm2025,lists,configs,diag,stations}`; paths such as `../diag` are relative to it.
- `final_common.py` checks the init list, its 33/32 subsets, the member count and the excluded windows at start-up, and stops if any of them differs.
- `final_tables.sh` makes all tables. `cells_blocks.py` is the 14-day block sensitivity, `pmsl_residual.py` the split of the PMSL change, `dashboard_export.py` the CSV export.
- `../intensity_rows.py` is imported by several scripts. `event_thresholds.py` is already in the parent folder.
- `regression.sh` compares with the earlier milestone scripts in `eval/scripts/`, which are not in this repository. It is kept as a record.
- No data is included: station observations, forecasts and score files stay on Balfrin.
