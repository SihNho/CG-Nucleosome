#!/bin/bash
# 12 x 167 array in 150 mM NaCl + 2 mM MgCl2 (run_array2.py), with stall watchdog and resume.
#   s4_run.sh <condition dir name> <run name> <nNa> <nMg> <nCl> <box nm> <total steps> <device>
#   env PME (required), START, RG_MAX are passed on to run_array2.py.
# Rerunning the same command continues from the last checkpoint. Exit code 3 (array opened beyond RG_MAX) is not retried.
export PATH=~/miniconda3/envs/nucmd/bin:/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export X3DNA=${X3DNA:-${CG_ROOT:-$HOME/md_nucleosome_WT}/tools/x3dna-v2.4}
export EQ_STEPS=${EQ_STEPS:-300000}
W=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion
COND=$1; RUN=$2; NA=$3; MG=$4; CL=$5; BOX=$6; STEPS=$7; DEV=$8
D=$W/array/$COND/$RUN; mkdir -p $D
QL=$D/queue.log
for TRY in 1 2 3 4 5 6 7 8; do
  HAVE=$(grep -o '[0-9]\+' $D/progress.json 2>/dev/null | head -1)
  if [ -n "$HAVE" ] && [ "$HAVE" -ge "$STEPS" ]; then break; fi
  echo "=== $(date '+%F %T') $COND/$RUN on GPU $DEV (attempt $TRY, at ${HAVE:-0} steps) PME=$PME START=$START RG_MAX=$RG_MAX ===" >> $QL
  python $W/model/run_array2.py $D $W/array/${ARR:-n12_l20_tw34.3} 12 167 $NA $MG $CL $BOX $STEPS $DEV >> $D/run.log 2>&1 &
  PID=$!; STALL=0
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    LIM=1200; [ -s $D/obs.csv ] || LIM=5400          # the system build writes nothing for a long time
    NEW=$(find $D -maxdepth 1 -type f -newermt "-$LIM seconds" | head -1)
    if [ -z "$NEW" ] && kill -0 $PID 2>/dev/null; then
      echo "    STALLED $(date '+%F %T') (no output for $LIM s), killing $PID; last: $(tail -1 $D/obs.csv 2>/dev/null)" >> $QL
      kill -9 $PID; STALL=1
    fi
  done
  wait $PID; RC=$?
  echo "    exit $RC $(date '+%F %T') $(tail -1 $D/run.log)" >> $QL
  if [ $STALL -eq 0 ] && { [ $RC -eq 0 ] || [ $RC -eq 3 ]; }; then break; fi
  sleep 20
done
echo "array run done: $COND/$RUN"; tail -3 $QL
