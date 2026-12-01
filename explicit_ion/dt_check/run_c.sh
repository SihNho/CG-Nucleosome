#!/bin/bash
# C (#12) on one GPU, in order: C1 authors 0 pN, C2 flex 0 pN and 10 pN, each at 10 / 5 / 2.5 fs for 20 ns from one
# prepared start per model; then NVE 1 ns at each dt from the 10 fs end state (0 pN runs). Then the summaries.
#   bash run_c.sh <gpu> <out dir> [commit]     (rerun to resume: finished steps are skipped, runs resume from state.chk)
# Needs X3DNA_HOST (authors model builds its DNA with x3dna). Runs through scripts/cgrun.sh (no --dirty).
set -u
GPU=$1; OUT=$2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=/work/repo/explicit_ion; S="python $R/dt_check/dt_check.py"; SUM="python $R/dt_check/dt_summary.py"
COMMON="--array $R/array/n12_l20_tw34.3 --k 5 --nrl 167 --flank 20 \
 --pair-coeff $R/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj \
 --rigid-file $R/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt \
 --dna-rules lammps --base-steps openabc --na 150 --mg 2 --seed 1 --device 0 --precision mixed"
FLEX="--model flex --box 40,40,140 --template $R/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb --template-base-steps openabc"
AUTH="--model authors --box 60"
mkdir -p "$OUT"; LOG="$OUT/c.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() {   # name, args...
  local name=$1; shift
  if [ -f "$OUT/$name/run.log" ] && grep -qx finished "$OUT/$name/run.log"; then say "skip $name (finished)"; return 0; fi
  if [ -f "$OUT/$name/blowup.json" ]; then say "skip $name (stopped on a non-finite state earlier)"; return 0; fi
  mkdir -p "$OUT/$name"; say "start $name"
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $S /work/out/$name "$@" >> "$OUT/$name/run.log" 2>&1
  local rc=$?; say "exit $rc $name"
}
step C1_prep --stage prep $AUTH $COMMON
step C2_prep --stage prep $FLEX $COMMON
for DT in 10 5 2.5; do
  step C1_dt${DT} --stage run --start /work/out/C1_prep $AUTH $COMMON --dt $DT --ns 20
  step C2_dt${DT} --stage run --start /work/out/C2_prep $FLEX $COMMON --dt $DT --ns 20
  step C2f10_dt${DT} --stage run --start /work/out/C2_prep $FLEX $COMMON --dt $DT --ns 20 --force 10
done
for DT in 10 5 2.5; do
  step C1_nve${DT} --stage nve --from /work/out/C1_dt10 $AUTH $COMMON --dt $DT --ns 1 --obs-ps 1
  step C2_nve${DT} --stage nve --from /work/out/C2_dt10 $FLEX $COMMON --dt $DT --ns 1 --obs-ps 1
done
for M in C1 C2; do
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $SUM \
    --runs 10=/work/out/${M}_dt10,5=/work/out/${M}_dt5,2.5=/work/out/${M}_dt2.5 \
    --nve 10=/work/out/${M}_nve10,5=/work/out/${M}_nve5,2.5=/work/out/${M}_nve2.5 --out /work/out/${M}_summary.json \
    > "$OUT/${M}_summary.txt" 2>&1
done
bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $SUM \
  --runs 10=/work/out/C2f10_dt10,5=/work/out/C2f10_dt5,2.5=/work/out/C2f10_dt2.5 --out /work/out/C2f10_summary.json \
  > "$OUT/C2f10_summary.txt" 2>&1
say "all done"
