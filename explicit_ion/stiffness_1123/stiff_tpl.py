"""Build two CG templates for a free 150 bp bare-DNA stiffness test, identical except for the base-step table:
  openabc : OpenABC 3SPN2.conf (what our runs use; CG twist 35.30, TT roll 0.76)
  authors : the authors' 3SPN.2C tool table BaseSteps.py (CG twist 34.38, TT roll 0.91)
Same sequence as the office PC run bare150_free (array template, strand-1 bp 100-249).
Usage: python stiff_tpl.py <outdir>
"""
import os, sys, re, json, shutil
import numpy as np, pandas as pd
W = os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))
sys.path.insert(0, f"{W}/explicit_ion/model_flex_v1123"); sys.path.insert(0, f"{W}/explicit_ion/model")
import inputs, cg_platform
from openabc.forcefields.parsers import DNA3SPN2Parser
from openabc.utils.helper_functions import parse_pdb

out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); os.chdir(out)
TPL = f"{W}/explicit_ion/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb"
seq = inputs.bare_dna_cg(TPL, 150, "bare150_src_cg.pdb", start=100)
print("sequence", len(seq), seq)

# authors' table
BS = f"{W}/ref/Explicit_Ion_Chromatin/Code/example_lammps_src/USER-3SPN2/utils/BaseSteps.py"
ns = {}
exec(compile(re.sub(r"^\s*print .*$", "", open(BS).read(), flags=re.M), BS, "exec"), ns)
auth = {}
for v in ns.values():
    if isinstance(v, list):
        for o in v:
            if hasattr(o, "twist"):
                auth[o.stea + o.steb] = dict(twist=o.twist, roll=o.roll, tilt=o.tilt, shift=o.shift, slide=o.slide, rise=o.rise)
assert len(auth) == 16, len(auth)

rec = dict(sequence=seq, source_template=TPL, bare_start=100,
           **cg_platform.force_template_platform())   # build_x3dna_template -> fix_pdb: CUDA single, explicit
for variant in ("openabc", "authors"):
    d = DNA3SPN2Parser(dna_type="B_curved")
    d.atoms = parse_pdb("bare150_src_cg.pdb")
    d.parse_config_file()
    st = d.base_step_geometry
    changed = []
    if variant == "authors":
        for i, r in st.iterrows():
            k = r["stea"] + r["steb"]
            for c in ("twist", "roll", "tilt", "shift", "slide", "rise"):
                if abs(float(r[c]) - auth[k][c]) > 1e-6:
                    changed.append((k, c, float(r[c]), auth[k][c]))
                    st.loc[i, c] = auth[k][c]
        d.base_step_geometry = st
    print(variant, "changed cells:", changed)
    rec[variant] = dict(changed=changed)
    d.build_x3dna_template(temp_name=f"tpl_{variant}")
    f = f"cg_tpl_{variant}_template.pdb"
    t = parse_pdb(f)
    rec[variant]["template"] = os.path.abspath(f); rec[variant]["n_atoms"] = len(t)
    print(variant, f, len(t), "CG atoms")

# sanity: the openabc rebuild must reproduce the array template's internal geometry (rigid-body RMSD ~0)
def coords(pdb):
    t = parse_pdb(pdb); return t[["x", "y", "z"]].to_numpy(float), t
def kabsch_rmsd(A, B):
    A = A - A.mean(0); B = B - B.mean(0); U, S, Vt = np.linalg.svd(A.T @ B)
    dd = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, dd]); R = U @ D @ Vt
    return float(np.sqrt(((A @ R - B) ** 2).sum(1).mean()))
inputs.bare_dna_cg("cg_tpl_openabc_template.pdb", 150, "chk_openabc.pdb", start=0)
inputs.bare_dna_cg("cg_tpl_authors_template.pdb", 150, "chk_authors.pdb", start=0)
a, ta = coords("bare150_src_cg.pdb"); b, tb = coords("chk_openabc.pdb"); c, tc = coords("chk_authors.pdb")
assert list(ta["name"]) == list(tb["name"]) == list(tc["name"])
rec["rmsd_openabc_vs_array_A"] = kabsch_rmsd(a, b) * (10 if a.std() < 20 else 1)
rec["rmsd_authors_vs_openabc_A"] = kabsch_rmsd(b, c) * (10 if a.std() < 20 else 1)
e = lambda X, t: np.linalg.norm(X[t.index[t["chainID"] == "I"][0]] - X[t.index[t["chainID"] == "I"][-1]])
rec["end_to_end_openabc"] = float(e(b, tb)); rec["end_to_end_authors"] = float(e(c, tc))
print(json.dumps({k: v for k, v in rec.items() if k not in ("openabc", "authors")}, indent=1))
json.dump(rec, open("templates.json", "w"), indent=1)
