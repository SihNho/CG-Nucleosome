#!/bin/bash
# dt check (#14) under the run standard (2026-12-01): authors' table and template, lammps rules, container, commit.
# Both models build their DNA template with x3dna from the authors' table. Salt: 150 mM NaCl + 2 mM MgCl2.
# Mononucleosome k 5 of n12_l20_tw34.3 with 20 bp flanks, seed 1.
#   rigid_0pN           authors' model (rigid core + inner 73 bp), 60 nm cube, 0 pN, Nose-Hoover
#   flex_0pN            flex core, 40 x 40 x 140 nm, 0 pN, Nose-Hoover
#   flex_10pN           flex core, same box, symmetric 10 pN, Nose-Hoover
#   flex_0pN_langevin   flex core, 0 pN, Langevin middle 0.1/ps (the thermostat of the earlier flex pulls), 10 and 5 fs
#   rigid_0pN_nh2       authors' model, 0 pN, two Nose-Hoover thermostats (histone core / rest, #14 2026-12-02), 10 and 5 fs
#   flex_0pN_nh2        flex core, 0 pN, the same two thermostats, 10 and 5 fs
# The two nh2 sets are not in the default list; name them to run them. They use the prepared starts of the other sets.
# Nose-Hoover chain 1/ps (as run_array2). 10 / 5 / 2.5 fs x 20 ns from one prepared start per model; 1 ns without
# thermostat per time step from the 10 fs end state (rigid_0pN, flex_0pN); then the summaries.
#   bash run_dt_check.sh <gpu> <out dir> [sets]   sets: comma list of the names above (default all); rerun to resume.
# Needs X3DNA_HOST.
set -u
GPU=$1; OUT=$2; SETS=${3:-rigid_0pN,flex_0pN,flex_10pN,flex_0pN_langevin}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=/work/repo/explicit_ion; S="python $R/dt_check/dt_check.py"; SUM="python $R/dt_check/dt_summary.py"
BASE="--array $R/array/n12_l20_tw34.3 --k 5 --nrl 167 --flank 20 \
 --pair-coeff $R/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj \
 --rigid-file $R/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt \
 --dna-rules lammps --base-steps authors --na 150 --mg 2 --seed 1 --device 0 --precision mixed"
RIGID="--model authors --box 60 $BASE"
FLEX="--model flex --box 40,40,140 $BASE"
mkdir -p "$OUT"; LOG="$OUT/dt_check.log"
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
has rigid_0pN && step rigid_prep --stage prep $RIGID
has rigid_0pN_nh2 && step rigid_prep --stage prep $RIGID
{ has flex_0pN || has flex_10pN || has flex_0pN_langevin || has flex_0pN_nh2; } && step flex_prep --stage prep $FLEX
for DT in 10 5 2.5; do
  has rigid_0pN && step rigid_0pN_dt${DT} --stage run --start /work/out/rigid_prep $RIGID --dt $DT --ns 20
  has flex_0pN && step flex_0pN_dt${DT} --stage run --start /work/out/flex_prep $FLEX --dt $DT --ns 20
  has flex_10pN && step flex_10pN_dt${DT} --stage run --start /work/out/flex_prep $FLEX --dt $DT --ns 20 --force 10
done
if has flex_0pN_langevin; then
  for DT in 10 5; do
    step flex_0pN_langevin_dt${DT} --stage run --start /work/out/flex_prep $FLEX --dt $DT --ns 20 \
      --thermostat langevin --friction 0.1
  done
fi
for DT in 10 5; do
  has rigid_0pN_nh2 && step rigid_0pN_nh2_dt${DT} --stage run --start /work/out/rigid_prep $RIGID --dt $DT --ns 20     --thermostat nh2
  has flex_0pN_nh2 && step flex_0pN_nh2_dt${DT} --stage run --start /work/out/flex_prep $FLEX --dt $DT --ns 20     --thermostat nh2
done
for DT in 10 5 2.5; do
  has rigid_0pN && step rigid_0pN_nve${DT} --stage nve --from /work/out/rigid_0pN_dt10 $RIGID --dt $DT --ns 1 --obs-ps 1
  has flex_0pN && step flex_0pN_nve${DT} --stage nve --from /work/out/flex_0pN_dt10 $FLEX --dt $DT --ns 1 --obs-ps 1
done
for M in rigid_0pN flex_0pN; do
  has $M && summ $M --runs 10=/work/out/${M}_dt10,5=/work/out/${M}_dt5,2.5=/work/out/${M}_dt2.5 \
    --nve 10=/work/out/${M}_nve10,5=/work/out/${M}_nve5,2.5=/work/out/${M}_nve2.5
done
has flex_10pN && summ flex_10pN --runs 10=/work/out/flex_10pN_dt10,5=/work/out/flex_10pN_dt5,2.5=/work/out/flex_10pN_dt2.5
has flex_0pN_langevin && summ flex_0pN_langevin \
  --runs 10=/work/out/flex_0pN_langevin_dt10,5=/work/out/flex_0pN_langevin_dt5
for M in rigid_0pN_nh2 flex_0pN_nh2; do
  has $M && summ $M --runs 10=/work/out/${M}_dt10,5=/work/out/${M}_dt5
done
say "done: $SETS"
