#!/bin/bash
# copies with 33 inits x 10 members against the stored 5k-milestone tables (or the originals, run now)
cd /scratch/mch/cosuna/varda-crps-improve/eval/evalml; F=../scripts/final_jfm2025; O=../diag/final_jfm2025/regression; mkdir -p $O; P=.venv/bin/python
A="--inits $F/inits_milestone33.txt --members 10"; r=forecaster-stormy-plateau-2a79/8ebb; b=forecaster-5k-e2dc/8514; all="$r forecaster-1k-70c8/8514 forecaster-2k-e877/8514 forecaster-3k-56dc/8514 $b"; S=../diag/station_scores I=../diag/intensity
run(){ n=$1; shift; "$@" > $O/$n.txt 2> $O/$n.err; echo "$n rc $? ${SECONDS}s"; }
run intensity $P $F/intensity_table.py $A $I $r $b &
run inca $P $F/intensity_inca.py $A table $I $r $b &
run split $P $F/crps_split.py $A $r $b &
run split_orig $P ../scripts/crps_split.py $r $b &
run check $P $F/check_cells.py $A $r $b &
run check_orig $P ../scripts/check_cells.py $r $b &
run cells $P $F/cells_subset.py $A config/milestone-jfm2025.yaml ../configs/B5k/milestone-jfm2025-B-5k.yaml $r $b $O/cells.json &
wait
run stations $P $F/station_scores.py $A table $S $all &
run p999 $P $F/station_p999.py $A $S $all &
run inca_crps $P $F/intensity_crps.py $A table $I 6 $all &
wait
cmp_(){ echo "== $1 vs $2"; diff <(grep -v '^#' $O/$1.txt) $2 && echo IDENTICAL "$(grep -vc '^#' $O/$1.txt) lines"; }
cmp_ intensity $I/table_5k_vs_ref.txt; cmp_ inca $I/table_inca_5k_vs_ref.txt; cmp_ split $O/split_orig.txt; cmp_ check $O/check_orig.txt
cmp_ stations $S/table_1k_2k_3k_5k_vs_ref.txt; cmp_ p999 $S/table_p999_1k_2k_3k_5k_vs_ref.txt; cmp_ inca_crps $I/table_inca_crps_1k_2k_3k_5k.txt
$P -I -c "
import json; a=json.load(open('$O/cells.json')); b=json.load(open('../diag/cells_B_5k.json')); print('cells json: cells equal', a['cells']==b['cells'], 'bootstrap equal', a['bootstrap']==b['bootstrap'], len(a['cells']))"
head -qn1 $O/{intensity,inca,inca_crps,stations,p999,check,split,cells}.txt; tail -n3 $O/*.err | cut -c1-300
