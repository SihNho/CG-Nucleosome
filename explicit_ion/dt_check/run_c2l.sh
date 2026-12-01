#!/bin/bash
# C2L (#12 add-on, office review 2026-12-01): flex mononucleosome at 0 pN with Langevin middle 0.1/ps, the thermostat
# of every flex pull so far (ladder, pilots), at 10 and 5 fs, 20 ns each, from the same C2 start (run_c.sh output).
# Then the summaries of C1, C2, C2f10 and C2L again with this commit's dt_summary.py (temperature vs time, pattern).
#   bash run_c2l.sh <gpu> <C output dir>      (needs run_c.sh to have made C2_prep in that dir; resumable)
set -u
GPU=$1; OUT=$2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=/work/repo/explicit_ion; S="python $R/dt_check/dt_check.py"; SUM="python $R/dt_check/dt_summary.py"
COMMON="--array $R/array/n12_l20_tw34.3 --k 5 --nrl 167 --flank 20 \
 --pair-coeff $R/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj \
 --rigid-file $R/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt \
 --dna-rules lammps --base-steps openabc --na 150 --mg 2 --seed 1 --device 0 --precision mixed"
FLEX="--model flex --box 40,40,140 --template $R/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb --template-base-steps openabc"
LOG="$OUT/c.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[ -f "$OUT/C2_prep/start.npz" ] || { say "C2L: no C2_prep/start.npz in $OUT"; exit 1; }
step() {
  local name=$1; shift
  if [ -f "$OUT/$name/run.log" ] && grep -qx finished "$OUT/$name/run.log"; then say "skip $name (finished)"; return 0; fi
  if [ -f "$OUT/$name/blowup.json" ]; then say "skip $name (stopped on a non-finite state earlier)"; return 0; fi
  mkdir -p "$OUT/$name"; say "start $name"
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $S /work/out/$name "$@" >> "$OUT/$name/run.log" 2>&1
  say "exit $? $name"
}
for DT in 10 5; do
  step C2L_dt${DT} --stage run --start /work/out/C2_prep $FLEX $COMMON --dt $DT --ns 20 --thermostat langevin --friction 0.1
done
summ() {   # name, --runs ..., [--nve ...]
  local name=$1; shift
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $SUM "$@" --out /work/out/${name}_summary2.json \
    > "$OUT/${name}_summary2.txt" 2>&1
}
for M in C1 C2; do
  summ $M --runs 10=/work/out/${M}_dt10,5=/work/out/${M}_dt5,2.5=/work/out/${M}_dt2.5 \
    --nve 10=/work/out/${M}_nve10,5=/work/out/${M}_nve5,2.5=/work/out/${M}_nve2.5
done
summ C2f10 --runs 10=/work/out/C2f10_dt10,5=/work/out/C2f10_dt5,2.5=/work/out/C2f10_dt2.5
summ C2L --runs 10=/work/out/C2L_dt10,5=/work/out/C2L_dt5
say "C2L done"
