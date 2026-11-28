#!/bin/bash
# Free 150 bp bare DNA, 150 ns, same settings as the office PC run bare150_free except template / rules:
#   bash stiff_run.sh <name> <gpu> <template variant openabc|authors> <dna rules openabc|lammps>
set -uo pipefail
NAME=$1; GPU=$2; TV=$3; RULES=$4
source ~/miniconda3/etc/profile.d/conda.sh; conda activate nucmd
W=${CG_ROOT:-$HOME/md_nucleosome_WT}; E=$W/explicit_ion; M=$E/model_flex_v1123; O=$E/stiffness_1123
T=$O/templates/cg_tpl_${TV}_template.pdb
PC=$E/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
mkdir -p $O/$NAME
python $E/model/provenance.py $O/$NAME/provenance $M $E/model > /dev/null 2>&1
if grep -qx 'finished' "$O/$NAME/run.log" 2>/dev/null; then echo "skip $NAME"; exit 0; fi
echo "=== $NAME gpu $GPU template $TV rules $RULES  $(date)" | tee -a $O/$NAME/run.log
python $M/pull_mono.py $O/$NAME --pair-coeff $PC --platform CUDA --device $GPU --na 150 --mg 2 \
  --bare 150 --bare-start 0 --template $T --mode free --box 70,70,70 --ns 150 --dna-rules $RULES --seed 1 \
  2>&1 | grep -v Warning | tee -a $O/$NAME/run.log
echo "exit $(date)" >> $O/$NAME/run.log
