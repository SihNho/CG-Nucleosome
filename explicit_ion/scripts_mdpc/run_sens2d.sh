#!/bin/bash
export PATH=~/miniconda3/envs/nucmd/bin:$PATH
SC=/mnt/c/Users/Analysis/AppData/Local/Temp/claude/d4835779c3fb7526/81769d6e-a54c-47a9-a1b6-c8ead0cd56ed/scratchpad
S=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion/stage2
cp $SC/sens2d.py $S/
python $S/sens2d.py $S 5 40 3 2>&1 | tee $S/sens2d_40ns.txt
exit 0