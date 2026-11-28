#!/bin/bash
# read-only: versions, file hashes, queue state
export PATH=~/miniconda3/envs/nucmd/bin:/usr/lib/wsl/lib:$PATH
W=${CG_ROOT:-$HOME/md_nucleosome_WT}
python - <<'EOF'
import sys, importlib, importlib.metadata as md
print("python", sys.version.split()[0])
import openmm; print("openmm", openmm.__version__, openmm.version.git_revision)
for p in ("openabc", "numpy", "pandas", "scipy", "mdtraj", "parmed"):
    try: print(p, md.version(p))
    except Exception as e: print(p, "not found")
import openabc, os; print("openabc path", os.path.dirname(openabc.__file__))
try:
    d = md.distribution("openabc"); print("direct_url", d.read_text("direct_url.json"))
except Exception as e: print("direct_url none")
print("CUDA platform props:", [openmm.Platform.getPlatformByName("CUDA").getPropertyNames()][0][:0] or "ok")
EOF
conda list -n nucmd 2>/dev/null | grep -i -E "^(openmm|cudatoolkit|cuda-|openabc|pandas|numpy) "
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
echo "--- openabc file check vs pip RECORD (changed files)"
python - <<'EOF'
import importlib.metadata as md, hashlib, base64, os
d = md.distribution("openabc"); bad = []
for f in d.files or []:
    p = f.locate()
    if f.hash and os.path.exists(p):
        h = base64.urlsafe_b64encode(hashlib.new(f.hash.mode, open(p, "rb").read()).digest()).rstrip(b"=").decode()
        if h != f.hash.value: bad.append(str(f))
print("modified vs RECORD:", bad if bad else "none")
EOF
echo "--- hashes"
cd $W
for f in explicit_ion/model/explicit_ion_model.py explicit_ion/model/run_pair2d_rules.py explicit_ion/model/run_pair2d.py explicit_ion/model/run_array2.py \
  explicit_ion/model_flex/flex_model.py explicit_ion/model_flex/pull_mono.py explicit_ion/model_flex/inputs.py explicit_ion/model_flex/dna_stiffness.py \
  explicit_ion/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj explicit_ion/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt \
  explicit_ion/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb explicit_ion/array/n12_l20_tw34.3/dna.pdb explicit_ion/array/n12_l20_tw34.3/prot_5.pdb \
  explicit_ion/stage2/inputs/nucleosome_dna_601.pdb ref/Explicit_Ion_Chromatin/Examples/single_nucleosome/setup/sbm_scripts/single_nucl/smog2/nucleosome_prot.pdb; do
  if [ -f $f ]; then echo "$(sha256sum $f | cut -c1-12 | tr a-f A-F) $(stat -c %s $f) $f"; else echo "MISSING $f"; fi
done
echo "CR in explicit_ion_model.py: $(grep -c $'\r' explicit_ion/model/explicit_ion_model.py)"
ls explicit_ion | head -30
echo "--- authors repo rev"; (cd ref/Explicit_Ion_Chromatin && git rev-parse --short HEAD 2>/dev/null)
echo "--- queue"
tail -n 2 explicit_ion/stage2/p601_150Na_2Mg_lammpsrules/queue_gpu0.log
D=$(ls -td explicit_ion/stage2/p601_150Na_2Mg_lammpsrules/r*_t* | head -1); echo $D; cat $D/progress.json; echo; tail -1 $D/run.log
pgrep -af "run_pair2d|run_array|pull_mono|s2r_" | cut -c1-160
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
