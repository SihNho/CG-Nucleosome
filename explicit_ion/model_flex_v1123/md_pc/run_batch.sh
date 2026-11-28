#!/usr/bin/env bash
# Flexible-core explicit-ion pulling batch for the MD PC (WSL). Run from anywhere:
#   bash run_batch.sh <stage> <gpu>        stage = A | B | C | D | all ; gpu = CUDA device index
# A: bare-DNA stiffness (free 150 bp, 50 ns; clamp 200 bp at 0.5,1,2,5,10 pN, 20 ns each)
# B: mononucleosome checks (finite-difference force check; free 20 ns, zero-force stability)
# C: force clamp 2,4,6,8,10,12 pN, 100 ns each (stops early when fully extended)
# D: constant velocity 0.5 nm/ns (k 10 pN/nm) and force ramp 0 -> 30 pN at 0.3 pN/ns (100 ns), 2 seeds each
# Every run is resumable: rerunning the same stage continues unfinished runs and skips finished ones.
set -euo pipefail
STAGE=${1:?stage}; GPU=${2:-0}
W=${W:-${CG_ROOT:-$HOME/md_nucleosome_WT}}
M=$W/explicit_ion/model_flex
OUT=${OUT:-$W/explicit_ion/flex_runs}
PC=$W/explicit_ion/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
RF=$W/explicit_ion/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt
ARR=$W/explicit_ion/array/n12_l20_tw34.3                    # straight 20 bp linkers (build_array.py)
TPL=$W/explicit_ion/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb
SALT="--na 150 --mg 2"
COMMON="--pair-coeff $PC --platform CUDA --device $GPU $SALT"
NUC="--array $ARR --k 5 --nrl 167 --flank 20 --template $TPL --rigid-file $RF"
mkdir -p "$OUT"

run() {   # run <name> <args...>
  local name=$1; shift
  if grep -qx 'finished' "$OUT/$name/run.log" 2>/dev/null; then
    echo "skip $name (finished)"; return; fi
  echo "=== $name  $(date)"; mkdir -p "$OUT/$name"
  python "$M/pull_mono.py" "$OUT/$name" $COMMON "$@" 2>&1 | grep -v Warning | tee -a "$OUT/$name/run.log"
}

if [[ $STAGE == A || $STAGE == all ]]; then
  run bare150_free --bare 150 --bare-start 100 --template $TPL --mode free --box 70,70,70 --ns 50
  for F in 0.5 1 2 5 10; do
    run bare200_F$F --bare 200 --bare-start 100 --template $TPL --mode clamp --force $F --kxy 0 --box 40,40,80 --ns 40 --max-ext 1000   # no early stop (straight start 0.97 L); kxy 0: the default transverse spring stiffens the chain
  done
fi
if [[ $STAGE == B || $STAGE == all ]]; then
  run mono_fdcheck $NUC --mode free --box 30,30,40 --fd-check 5
  run mono_free $NUC --mode free --box 40,40,40 --ns 20
fi
if [[ $STAGE == C || $STAGE == all ]]; then
  for F in 2 4 6 8 10 12; do
    run mono_clamp_F$F $NUC --mode clamp --force $F --kxy 0 --box 40,40,80 --ns 100 --seed 1
  done
fi
if [[ $STAGE == D || $STAGE == all ]]; then
  for S in 1 2; do
    run mono_vel0.5_s$S $NUC --mode velocity --v 0.5 --kv 10 --kxy 0 --box 40,40,80 --ns 120 --seed $S
    run mono_ramp0.3_s$S $NUC --mode ramp --force 0 --rate 0.3 --kxy 0 --box 40,40,80 --ns 100 --seed $S
  done
fi
echo "stage $STAGE done $(date)"
