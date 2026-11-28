#!/bin/bash
E=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion
echo "--- model files (mtime, sha12)"
for f in $E/model/explicit_ion_model.py $E/model/run_pair2d_rules.py $E/model/run_pair2d.py $E/model/run_array2.py; do
  echo "$(date -r $f '+%F %T')  $(sha256sum $f | cut -c1-12)  $(basename $f)"
done
ls -la --time-style='+%F %T' $E/model | grep -v -E '^total' | awk '{print $6, $7, $8}' | sort | tail -25
echo "--- window setup.json creation range per condition"
for c in p601_150Na_2Mg p601_150Na_2Mg_lammpsrules p601_150Na_2Mg_lammpsrules_redo p601_150Na_2Mg_redo; do
  d=$E/stage2/$c
  first=$(ls -tr --time-style='+%F %T' $d/r*_t*/setup.json 2>/dev/null | head -1); last=$(ls -t $d/r*_t*/setup.json 2>/dev/null | head -1)
  echo "$c: n=$(ls $d/r*_t*/setup.json 2>/dev/null | wc -l) first $(date -r $first '+%F %T') last $(date -r $last '+%F %T')"
  python3 -c "import json,sys; s=json.load(open('$last')); print('   keys:', {k:s[k] for k in ('dna_rules','n_rule_excl','pme','thermostat','dt_fs','particles') if k in s})"
done
echo "--- explicit_ion_model.py build_system signature and defaults"
grep -n "def build_system" -A4 $E/model/explicit_ion_model.py
grep -n -i -E "p_dna_wca|dna_rules ==|def .*rules|neutral|tail" $E/model/explicit_ion_model.py | head -30
