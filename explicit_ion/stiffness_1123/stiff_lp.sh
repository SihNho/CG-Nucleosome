#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate nucmd
export CUDA_VISIBLE_DEVICES=""
E=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion; M=$E/model_flex_v1123; O=$E/stiffness_1123
cd $M
for R in bare150_authorsTpl_lammpsRules bare150_openabcTpl_lammpsRules; do
  A=$O/analysis/$R; mkdir -p $A
  echo "##### $R lp_robust"
  python lp_robust.py $O/$R --skip-ns 5 --trim 5 --kmin 10 --blocks 5 --out $A/lp_robust.json 2>&1 | grep -v -i warn
  echo "##### $R dna_stiffness --free (skip 5, smax 30)"
  python dna_stiffness.py --free $O/$R --skip-ns 5 --smax 30 --out $A/tangent 2>&1 | grep -v -i warn
  echo "##### $R lp_robust halves"
  python lp_robust.py $O/$R --skip-ns 5 --trim 5 --kmin 10 --blocks 2 --out $A/lp_robust_halves.json 2>&1 | grep -E 'Lp_R2|blocks' -A2
  echo "##### $R twist"
  cp /mnt/c/Users/Analysis/AppData/Local/Temp/claude/d4835779c3fb7526/81769d6e-a54c-47a9-a1b6-c8ead0cd56ed/scratchpad/twist_stiff.py $O/
  python $O/twist_stiff.py $O/$R --skip-ns 5 --out $A/twist.json 2>&1 | grep -v -i warn
done
