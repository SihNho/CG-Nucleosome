"""Check of the dna_rules option of explicit_ion_model.build_system (CPU only, Reference platform).

  python rules_check.py --new DIR_WITH_NEW_MODEL --old DIR_WITH_OLD_MODEL --prot P --dna D --pc PC --npz stage1_terms/terms.npz

1. default (dna_rules="openabc") of the new file gives a System identical (serialized XML) to the old file
2. base-pair and cross-stacking forces of both rule sets vs the LAMMPS per-term forces of the L1 frame
"""
import os, sys, argparse, importlib.util
import numpy as np, openmm as mm, openmm.unit as unit

ap = argparse.ArgumentParser()
for k in ("new", "old", "prot", "dna", "pc", "npz"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
for k in ("new", "old", "prot", "dna", "pc", "npz"):
    setattr(a, k, os.path.abspath(getattr(a, k)))

def load(d, name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(d, "explicit_ion_model.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
new, old = load(a.new, "eim_new"), load(a.old, "eim_old")
z = np.load(a.npz)
print("npz keys:", sorted(z.keys()))
types = z["types"]; xyz = z["xyz_nm"]; NM = 1854
os.makedirs("rules_check_tmp", exist_ok=True); os.chdir("rules_check_tmp")
PME = (2.0, 1.30411, 240)
b = lambda m, **kw: m.build_system([a.prot], a.dna, a.pc, types[NM:], 60.0, rigid_groups=(), p_dna_wca=True, pme=PME, **kw)
m_old, s_old, i_old = b(old)
m_def, s_def, i_def = b(new)
m_lmp, s_lmp, i_lmp = b(new, dna_rules="lammps")
x_old, x_def, x_lmp = (mm.XmlSerializer.serialize(s) for s in (s_old, s_def, s_lmp))
print("\n1. default of the new file == old file (serialized System):", x_old == x_def, " length", len(x_old))
print("   lammps rules differ from default:", x_lmp != x_def, " exclusions added per group:", i_lmp["n_rule_excl"])

def sub(system, groups):
    s = mm.System()
    for i in range(system.getNumParticles()):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    for f in system.getForces():
        if f.getForceGroup() in groups:
            s.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(f)))
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(xyz); return c
U = unit.kilocalorie_per_mole / unit.angstrom; UE = unit.kilocalorie_per_mole
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean()))
dna = np.arange(974, NM)
print("\n2. forces on the 880 DNA sites vs LAMMPS (kcal/mol/A)")
for label, s in (("openabc", s_def), ("lammps", s_lmp)):
    c = sub(s, {9, 10})
    for g, key, name in ((9, "lmp_pair0_bp", "base pairs"), (10, "lmp_pair0_cstk", "cross stacking")):
        st = c.getState(getForces=True, getEnergy=True, groups={g})
        F = st.getForces(asNumpy=True).value_in_unit(U); FL = z[key]
        d = np.linalg.norm(F[dna] - FL[dna], axis=1)
        print(f"   rules={label:8s} {name:15s} E {st.getPotentialEnergy().value_in_unit(UE):12.4f}  rms dF {rms(F[dna] - FL[dna]):.3e}"
              f"  max {d.max():.3e}  n(>1e-3) {(d > 1e-3).sum()}  rel {rms(F[dna] - FL[dna]) / rms(FL[dna]):.2e}")
        if label == "openabc" and f"omm_g{g}" in z:
            print(f"      (this - CUDA group {g} of stage 1b: {rms(F[dna] - z[f'omm_g{g}'][dna]):.2e})")

# ---- structure of the OpenABC tables (for the parameter audit) ----
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name in ("dna_bonds", "dna_angles", "dna_stackings", "dna_dihedrals", "protein_bonds", "protein_angles"):
    df = getattr(m_def, name, None)
    print(f"\n--- model.{name}: {None if df is None else df.shape}")
    if df is not None:
        print(df.head(4).to_string())
for f in s_def.getForces():
    print(f.getForceGroup(), type(f).__name__, (f.getEnergyFunction()[:400] if hasattr(f, "getEnergyFunction") else ""))
print(m_def.atoms.iloc[[0, 1, 973, 974, 975, 976, 1413, 1414, 1415, 1853]].to_string())
