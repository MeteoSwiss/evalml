#!/bin/bash
# all tables of the final JFM 2025 evaluation, reference 378d against B 1b96: 65 inits, 33 milestone inits, 32 new inits. Stops if the output folder exists.
cd /scratch/mch/cosuna/varda-crps-improve/eval/evalml || exit 1; F=../scripts/final_jfm2025; O=../diag/final_jfm2025/tables; mkdir $O || exit 1; P=.venv/bin/python
r=forecaster-stormy-plateau-2a79/378d; b=forecaster-5k-e2dc/1b96; S=../diag/station_scores I=../diag/intensity C=../configs/final_jfm2025/final-jfm2025.yaml
tar -C ../scripts --exclude=__pycache__ -cf $O/scripts.tar final_jfm2025; (cd $O; sha256sum scripts.tar > scripts.tar.sha256); sha256sum $F/*.* > $O/scripts.sha256
H="# final_common.py sha256 $(sha256sum $F/final_common.py | cut -c1-64)"; bad=0
run(){ n=$1; shift; { echo "$H"; "$@"; } > $O/$n.txt 2> $O/$n.err; rc=$?; echo "$n rc $rc ${SECONDS}s"; return $rc; }
for s in all65:../lists/final_jfm2025_inits.txt milestone33:$F/inits_milestone33.txt new32:$F/inits_new32.txt; do
  n=${s%%:*}; A="--inits ${s#*:} --members 20"; pids=()
  if [ $n = all65 ]; then run ${n}_cells $P -m evalml.crps_cells --config $C --ref $r --B $b --out $O/${n}_cells.json & else run ${n}_cells $P $F/cells_subset.py $A $C $C $r $b $O/${n}_cells.json & fi; pids+=($!)
  run ${n}_check $P $F/check_cells.py $A $r $b & pids+=($!)
  run ${n}_split $P $F/crps_split.py $A $r $b & pids+=($!)
  run ${n}_intensity $P $F/intensity_table.py $A $I $r $b & pids+=($!)
  run ${n}_inca $P $F/intensity_inca.py $A table $I $r $b & pids+=($!)
  for p in ${pids[@]}; do wait $p || bad=1; done; pids=()
  run ${n}_stations $P $F/station_scores.py $A table $S $r $b & pids+=($!)
  run ${n}_p999 $P $F/station_p999.py $A $S $r $b & pids+=($!)
  run ${n}_inca_crps $P $F/intensity_crps.py $A table $I 6 $r $b & pids+=($!)
  for p in ${pids[@]}; do wait $p || bad=1; done
done
(cd $O; sha256sum *.txt *.json > tables.sha256); grep -h '^# [a-z0-9_]*\.py |' $O/*.txt; echo "failed $bad"; exit $bad
