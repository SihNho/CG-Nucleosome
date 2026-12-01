#!/bin/bash
# C (#12 dt check) under the project standard from 2026-12-01 (user: everything on the authors' model; the flex core
# is a variant that changes only the core): --dna-rules lammps, --base-steps authors, DNA template built by x3dna with
# the authors' base-step table for BOTH models (no OpenABC-table template), Na 150 + Mg 2 mM, k 5 of n12_l20_tw34.3.
#   C1a     authors' model (rigid core + inner 73 bp), 60 nm cube, 0 pN
#   C2a     flex core, 40 x 40 x 140 nm, 0 pN
#   C2af10  flex core, same box, symmetric 10 pN
#   C2aL    flex core, 0 pN, Langevin middle 0.1/ps (the thermostat of the earlier flex pulls), 10 and 5 fs only
# Nose-Hoover chain 1/ps (as run_array2) unless stated; 10 / 5 / 2.5 fs x 20 ns from one prepared start per model;
# NVE 1 ns per dt from the 10 fs end state (C1a, C2a); summaries (temperature vs time and dt pattern included).
#   bash run_c_authors.sh <gpu> <out dir> [sets]   sets: any of C1a,C2a,C2af10,C2aL (default all); rerun to resume.
# Needs X3DNA_HOST.
set -u
GPU=$1; OUT=$2; SETS=${3:-C1a,C2a,C2af10,C2aL}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=/work/repo/explicit_ion; S="python $R/dt_check/dt_check.py"; SUM="python $R/dt_check/dt_summary.py"
BASE="--array $R/array/n12_l20_tw34.3 --k 5 --nrl 167 --flank 20 \
 --pair-coeff $R/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj \
 --rigid-file $R/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt \
 --dna-rules lammps --base-steps authors --na 150 --mg 2 --seed 1 --device 0 --precision mixed"
AUTH="--model authors --box 60 $BASE"
FLEX="--model flex --box 40,40,140 $BASE"
mkdir -p "$OUT"; LOG="$OUT/c.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
has() { [[ ",$SETS," == *",$1,"* ]]; }
step() {
  local name=$1; shift
  if [ -f "$OUT/$name/run.log" ] && grep -qx finished "$OUT/$name/run.log"; then say "skip $name (finished)"; return 0; fi
  if [ -f "$OUT/$name/blowup.json" ]; then say "skip $name (stopped on a non-finite state earlier)"; return 0; fi
  mkdir -p "$OUT/$name"; say "start $name"
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $S /work/out/$name "$@" >> "$OUT/$name/run.log" 2>&1
  say "exit $? $name"
}
summ() {
  local name=$1; shift
  bash "$REPO/scripts/cgrun.sh" --gpu "$GPU" --out "$OUT" -- $SUM "$@" --out /work/out/${name}_summary.json \
    > "$OUT/${name}_summary.txt" 2>&1
}
has C1a && step C1a_prep --stage prep $AUTH
{ has C2a || has C2af10 || has C2aL; } && step C2a_prep --stage prep $FLEX
for DT in 10 5 2.5; do
  has C1a && step C1a_dt${DT} --stage run --start /work/out/C1a_prep $AUTH --dt $DT --ns 20
  has C2a && step C2a_dt${DT} --stage run --start /work/out/C2a_prep $FLEX --dt $DT --ns 20
  has C2af10 && step C2af10_dt${DT} --stage run --start /work/out/C2a_prep $FLEX --dt $DT --ns 20 --force 10
done
if has C2aL; then
  for DT in 10 5; do
    step C2aL_dt${DT} --stage run --start /work/out/C2a_prep $FLEX --dt $DT --ns 20 --thermostat langevin --friction 0.1
  done
fi
for DT in 10 5 2.5; do
  has C1a && step C1a_nve${DT} --stage nve --from /work/out/C1a_dt10 $AUTH --dt $DT --ns 1 --obs-ps 1
  has C2a && step C2a_nve${DT} --stage nve --from /work/out/C2a_dt10 $FLEX --dt $DT --ns 1 --obs-ps 1
done
for M in C1a C2a; do
  has $M && summ $M --runs 10=/work/out/${M}_dt10,5=/work/out/${M}_dt5,2.5=/work/out/${M}_dt2.5 \
    --nve 10=/work/out/${M}_nve10,5=/work/out/${M}_nve5,2.5=/work/out/${M}_nve2.5
done
has C2af10 && summ C2af10 --runs 10=/work/out/C2af10_dt10,5=/work/out/C2af10_dt5,2.5=/work/out/C2af10_dt2.5
has C2aL && summ C2aL --runs 10=/work/out/C2aL_dt10,5=/work/out/C2aL_dt5
say "done: $SETS"
