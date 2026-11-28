#!/bin/bash
# CPU-only build fingerprint asked by the office-PC session (Reference platform, no MD, no GPU)
export PATH=~/miniconda3/envs/nucmd/bin:$PATH
export X3DNA=${X3DNA:-${CG_ROOT:-$HOME/md_nucleosome_WT}/tools/x3dna-v2.4}
export OMP_NUM_THREADS=2 OPENMM_CPU_THREADS=2
E=${CG_ROOT:-$HOME/md_nucleosome_WT}/explicit_ion
echo "build_check.py $(sha256sum $E/model_flex/tests/build_check.py | cut -c1-12 | tr a-f A-F)"
nice -n 15 python $E/model_flex/tests/build_check.py --template $E/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb \
  --array $E/array/n12_l20_tw34.3 --pair-coeff $E/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj \
  --out $E/model_flex/tests/build_check_mdpc.json > $E/model_flex/tests/build_check_mdpc.log 2>&1
echo "exit $?"; tail -5 $E/model_flex/tests/build_check_mdpc.log
python - <<'EOF'
import json, os
p = os.path.join(os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT")), "explicit_ion/model_flex/tests/build_check_mdpc.json")
if os.path.exists(p):
    r = json.load(open(p))
    for k in ("bare150", "mono187"):
        d = r[k]; print(k, {x: d[x] for x in ("particles", "Na", "Mg", "Cl", "n_excl", "n_native", "system_xml_sha", "positions_sha", "E_total_kcal", "mass_sum", "charge_sum")})
        print("   groups", d["E_group_kcal"])
EOF
