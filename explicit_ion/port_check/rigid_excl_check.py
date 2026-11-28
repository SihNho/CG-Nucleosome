"""What does the authors' production neighbour exclusion (neigh_modify exclude group nucl1 nucl1) remove from the
base-pair / cross-stacking terms, and does dna_rules="lammps" with rigid groups reproduce it?  CPU only.

  python rigid_excl_check.py --prot P --dna D --pc PC
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
if os.environ.get("EIM_DIR"):          # test a model file before it replaces model/explicit_ion_model.py
    import importlib.util
    sp = importlib.util.spec_from_file_location("explicit_ion_model", os.path.join(os.environ["EIM_DIR"], "explicit_ion_model.py"))
    m_ = importlib.util.module_from_spec(sp); sys.modules["explicit_ion_model"] = m_; sp.loader.exec_module(m_)
import pc_common as pc
import explicit_ion_model as eim

ap = argparse.ArgumentParser()
for k in ("prot", "dna", "pc"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
for k in ("prot", "dna", "pc"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
def lf(d, name):
    step, lo, hi, D = next(pc.read_dump(f"{d}/f_{name}.dump"))
    return np.stack([D["fx"], D["fy"], D["fz"]], 1), D, lo
F0, D0, lo = lf("lmp_terms", "all"); F1, D1, _ = lf("lmp_terms_rigidexcl", "all")
x0 = np.stack([D0["x"], D0["y"], D0["z"]], 1); x1 = np.stack([D1["x"], D1["y"], D1["z"]], 1)
print("same frame: max |dx| (A)", float(np.abs(x0 - x1).max()))
types = D0["type"].astype(int); xyz = (x0 - lo) / 10.0; NM = pc.NM
for ln in open("lmp_terms/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rig = np.array([int(v) - 1 for v in s[3:]])
isr = np.zeros(len(types), bool); isr[rig] = True
rd = rig[rig >= 974]
print("rigid group: %d particles, DNA part %d (index %d..%d and %d..%d)" % (len(rig), len(rd), rd[rd < 1414].min(), rd[rd < 1414].max(), rd[rd >= 1414].min(), rd[rd >= 1414].max()))
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean()))
L = {}
for n in ("pair0_bp", "pair0_cstk", "pair0_excl"):
    A, B = lf("lmp_terms", n)[0], lf("lmp_terms_rigidexcl", n)[0]; L[n] = B
    d = np.linalg.norm(A - B, axis=1); k = np.where(d > 1e-9)[0]
    print(f"\nLAMMPS {n}: with exclusion - without: particles changed {len(k)}, of which outside the rigid group {int((~isr[k]).sum())}")
    for i in k[~isr[k]]:
        print(f"    index {i} type {types[i]} |dF| {d[i]:.4f}  |F without| {np.linalg.norm(A[i]):.4f}  |F with| {np.linalg.norm(B[i]):.4f}")

os.makedirs("rigid_excl_tmp", exist_ok=True); os.chdir("rigid_excl_tmp")
U = unit.kilocalorie_per_mole / unit.angstrom; UE = unit.kilocalorie_per_mole
out = {}
for label, rg in (("lammps rules, no rigid group", ()), ("lammps rules + rigid group", [rig])):
    model, system, info = eim.build_system([a.prot], a.dna, a.pc, types[NM:], pc.BOX, rigid_groups=rg, p_dna_wca=True,
                                           pme=pc.PME_FINE, dna_rules="lammps")
    s = mm.System()
    for i in range(system.getNumParticles()):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    for f in system.getForces():
        if f.getForceGroup() in (9, 10):
            s.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(f)))
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")); c.setPositions(xyz)
    print(f"\nOpenMM, {label}: exclusions added {info['n_rule_excl']}")
    free = np.where(~isr[:NM] & (np.arange(NM) >= 974))[0]
    for g, n in ((9, "pair0_bp"), (10, "pair0_cstk")):
        st = c.getState(getForces=True, getEnergy=True, groups={g}); F = st.getForces(asNumpy=True).value_in_unit(U)
        d = np.linalg.norm(F[free] - L[n][free], axis=1)
        print(f"   group {g:2d} E {st.getPotentialEnergy().value_in_unit(UE):10.4f}; vs LAMMPS-with-exclusion on the {len(free)} non-rigid DNA sites: "
              f"rms dF {rms(F[free] - L[n][free]):.3e}  max {d.max():.3e}  n(>1e-3) {(d > 1e-3).sum()}")
