#!/bin/bash
# AUTHORS' (LAMMPS) DNA RULES variant (user order 2026-11-19). Run (r, theta) umbrella windows one after another on one GPU, with a stall watchdog and resume.
#   s2_queue2d.sh <condition> <Na> <Mg> <Cl> <box nm> <steps per window> <device> <r:theta ...>
# Rerunning the same command continues: finished windows are skipped, an interrupted one resumes from its checkpoint.
export PATH=~/miniconda3/envs/nucmd/bin:/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export X3DNA=${X3DNA:-${CG_ROOT:-$HOME/md_nucleosome_WT}/tools/x3dna-v2.4}
W=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion
COND=$1; NA=$2; MG=$3; CL=$4; BOX=$5; STEPS=$6; DEV=$7; shift 7
mkdir -p $W/stage2/$COND
QL=$W/stage2/$COND/queue_gpu$DEV.log
for RT in "$@"; do
  R=${RT%%:*}; T=${RT##*:}
  D=$W/stage2/$COND/r${R}_t${T}
  mkdir -p $D
  HAVE=$(grep -o '[0-9]\+' $D/progress.json 2>/dev/null | head -1)
  if [ -n "$HAVE" ] && [ "$HAVE" -ge "$STEPS" ]; then continue; fi
  for TRY in 1 2 3 4 5 6; do
    echo "=== $(date '+%F %T') $COND r$R theta$T on GPU $DEV (attempt $TRY) ===" >> $QL
    DNA_RULES=lammps python $W/model/run_pair2d_rules.py $D $R $T $NA $MG $CL $BOX $STEPS $DEV nh >> $D/run.log 2>&1 &
    PID=$!
    STALL=0
    while kill -0 $PID 2>/dev/null; do
      sleep 60
      NEW=$(find $D -maxdepth 1 -type f -newermt '-300 seconds' | head -1)
      if [ -z "$NEW" ] && kill -0 $PID 2>/dev/null; then
        echo "    STALLED $(date '+%F %T') (no output for 5 min), killing $PID; last: $(tail -1 $D/cv.csv)" >> $QL
        kill -9 $PID; STALL=1
      fi
    done
    wait $PID; RC=$?
    echo "    exit $RC $(date '+%F %T') $(tail -1 $D/run.log)" >> $QL
    if [ $STALL -eq 0 ] && [ $RC -eq 0 ]; then break; fi
    sleep 20
  done
done
echo "queue done: $COND GPU $DEV"
tail -4 $QL
