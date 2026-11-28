#!/bin/bash
# Unrestrained 12 x 167 array, 1 mM MgCl2 (paper's numbers: 150 nm box, Mg 3127, Cl 4064), with stall watchdog and resume.
#   s3_run.sh <run name> <total steps> <device>
# Rerunning the same command continues from the last checkpoint (the system is rebuilt, about 8 min).
export PATH=~/miniconda3/envs/nucmd/bin:/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export X3DNA=${X3DNA:-${CG_ROOT:-$HOME/md_nucleosome_WT}/tools/x3dna-v2.4}
export PME="7.0,0.438742,160"
export EQ_STEPS=300000
W=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion
RUN=$1; STEPS=$2; DEV=$3
D=$W/array/n12_l20_Mg1mM/$RUN; mkdir -p $D
QL=$D/queue.log
for TRY in 1 2 3 4 5 6 7 8; do
  HAVE=$(grep -o '[0-9]\+' $D/progress.json 2>/dev/null | head -1)
  if [ -n "$HAVE" ] && [ "$HAVE" -ge "$STEPS" ]; then break; fi
  echo "=== $(date '+%F %T') $RUN on GPU $DEV (attempt $TRY, at ${HAVE:-0} steps) ===" >> $QL
  python $W/model/run_array.py $D $W/array/n12_l20_tw34.3 12 167 0 3127 4064 150 $STEPS $DEV >> $D/run.log 2>&1 &
  PID=$!; STALL=0
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    NEW=$(find $D -maxdepth 1 -type f -newermt '-1200 seconds' | head -1)
    if [ -z "$NEW" ] && kill -0 $PID 2>/dev/null; then
      echo "    STALLED $(date '+%F %T') (no output for 20 min), killing $PID; last: $(tail -1 $D/obs.csv 2>/dev/null)" >> $QL
      kill -9 $PID; STALL=1
    fi
  done
  wait $PID; RC=$?
  echo "    exit $RC $(date '+%F %T') $(tail -1 $D/run.log)" >> $QL
  if [ $STALL -eq 0 ] && [ $RC -eq 0 ]; then break; fi
  sleep 20
done
echo "array run done: $RUN"; tail -3 $QL
