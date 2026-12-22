# vci-anemoi-inference

anemoi-inference (0.11.1) input plugin `test-zharm`: the `test` dataset input plus below-ground
geopotential harmonisation (ops/vci_harmonise.py, imported read-only at run time) of the LAM part of
every input state. Install into the inference venv through evalml `extra_requirements`
(`- /scratch/mch/cosuna/varda-crps-improve/evalml/tools/crps-improve/vci-anemoi-inference`).
See `src/vci_anemoi_inference/inputs.py` for the rationale (configured `pre_processors` are not applied
to dataset inputs in 0.11.1) and the fail-hard checks.
