"""Two-nucleosome frame `m2` (two nucleosomes + Na/Mg/Cl): per-term forces, LAMMPS (authors' code) vs the OpenMM port.

  python m2_compare.py --dir lmp_m2 --prot P --dna D --pc PC [--platform Reference]
OpenMM: double precision, fine Ewald (2.0 nm, alpha 1.30411, 240^3). Units kcal/mol/A.
"""
import os, sys, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import pc_common as pc
import explicit_ion_model as eim

ap = argparse.ArgumentParser()
for k in ("dir", "prot", "dna", "pc"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--platform", default="Reference"); ap.add_argument("--device", default="0")
a = ap.parse_args()
for k in ("dir", "prot", "dna", "pc"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
z = np.load(f"{a.dir}/m2.npz"); xyz = z["xyz_nm"]; types = z["types"].astype(int)
NM = int((types <= 34).sum())

def lf(name):
    step, lo, hi, D = next(pc.read_dump(f"{a.dir}/f_{name}.dump"))
    return np.stack([D["fx"], D["fy"], D["fz"]], 1), D, lo
Fall, D, lo = lf("all")
assert (D["type"].astype(int) == types).all()
print("max |x_lammps - x_npz| (A):", float(np.abs((np.stack([D["x"], D["y"], D["z"]], 1) - lo) - xyz * 10).max()))
names = ["bond0", "bond1", "angle0", "angle1", "angle2", "dihedral0", "dihedral1", "pair0", "pair0_bp", "pair0_cstk",
         "pair0_excl", "pair0_coul", "pair1", "pair2", "pair3", "pair4", "pair5", "pair6", "kspace", "all2"]
L = {n: lf(n)[0] for n in names}
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean())) if len(v) else 0.0
tot = sum(L[n] for n in ("bond0", "bond1", "angle0", "angle1", "angle2", "dihedral0", "dihedral1", "pair0", "pair1",
                         "pair2", "pair3", "pair4", "pair5", "pair6", "kspace"))
print(f"LAMMPS self-checks (rms): sum of terms - all {rms(tot - Fall):.2e};  bp+cstk+excl+coul - 3spn2 "
      f"{rms(L['pair0_bp'] + L['pair0_cstk'] + L['pair0_excl'] + L['pair0_coul'] - L['pair0']):.2e};  "
      f"|F| of dihedral1 / pair1 / pair0_coul {rms(L['dihedral1']):.1e} / {rms(L['pair1']):.1e} / {rms(L['pair0_coul']):.1e}")

os.makedirs("m2_tmp", exist_ok=True); os.chdir("m2_tmp")
U = unit.kilocalorie_per_mole / unit.angstrom
def build(rules):
    return eim.build_system([a.prot, a.prot], [a.dna, a.dna], a.pc, types[NM:], pc.BOX, rigid_groups=(), p_dna_wca=True,
                            pme=pc.PME_FINE, dna_rules=rules)
def ctx(system):
    if a.platform == "Reference":
        c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    else:
        c = pc.context(system, mm.VerletIntegrator(0.001), a.platform, "double", a.device)
    c.setPositions(xyz); return c
model, system, info = build("openabc"); assert info["n_macro"] == NM
c = ctx(system)
O = {g: c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(U) for g in eim.GROUPS}
del c
m2, s2, i2 = build("lammps")
s3 = mm.System()
for i in range(s2.getNumParticles()):
    s3.addParticle(1.0)
s3.setDefaultPeriodicBoxVectors(*s2.getDefaultPeriodicBoxVectors())
for f in s2.getForces():
    if f.getForceGroup() in (9, 10):
        s3.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(f)))
c = ctx(s3)
OL = {g: c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(U) for g in (9, 10)}
print("exclusions added by dna_rules=lammps:", i2["n_rule_excl"])

cl = pc.particle_classes(types)
half = NM // 2
MAP = [("DNA bonds", ["bond0"], O[5]), ("protein bonds", ["bond1"], O[1]), ("DNA stacking (angle)", ["angle0"], O[7]),
       ("DNA angles", ["angle1"], O[6]), ("protein angles", ["angle2"], O[2]), ("DNA dihedrals", ["dihedral0"], O[8]),
       ("base pairs [openabc rules]", ["pair0_bp"], O[9]), ("base pairs [lammps rules]", ["pair0_bp"], OL[9]),
       ("cross stacking [openabc rules]", ["pair0_cstk"], O[10]), ("cross stacking [lammps rules]", ["pair0_cstk"], OL[10]),
       ("excl. vol + contacts + ion LJ", ["pair0_excl", "pair1", "pair6"], O[11] + O[12]),
       ("coul/diel", ["pair3"], O[13]), ("gauss 1", ["pair4"], O[14]), ("gauss 2", ["pair5"], O[15]),
       ("Coulomb (real + reciprocal)", ["pair2", "kspace", "pair0_coul"], O[16])]
res = {}
print(f"\n{'term':34s} {'class':5s} {'n':>6s} {'rms F':>10s} {'rms dF':>10s} {'max dF':>10s} {'rel':>9s}")
for label, ln, FO in MAP:
    FL = sum(L[n] for n in ln); res[label] = {}
    for k in ("all", "CA", "P", "S", "base", "Na", "Mg", "Cl"):
        idx = np.arange(len(types)) if k == "all" else cl[k]
        if len(idx) == 0 or rms(FO[idx]) + rms(FL[idx]) < 1e-12:
            continue
        d = FO[idx] - FL[idx]; r = dict(n=int(len(idx)), rmsF=rms(FO[idx]), rmsd=rms(d), maxd=float(np.linalg.norm(d, axis=1).max()))
        r["rel"] = r["rmsd"] / max(r["rmsF"], 1e-300); res[label][k] = r
        print(f"{label:34s} {k:5s} {r['n']:6d} {r['rmsF']:10.4g} {r['rmsd']:10.3e} {r['maxd']:10.3e} {r['rel']:9.2e}")
# total with each rule set
for rules, F9, F10 in (("openabc", O[9], O[10]), ("lammps", OL[9], OL[10])):
    T = sum(O[g] for g in eim.GROUPS if g not in (9, 10)) + F9 + F10
    print(f"\ntotal force, dna_rules={rules}: " + "  ".join(
        f"{k} rms dF {rms(T[cl[k]] - Fall[cl[k]]):.2e} (rel {rms(T[cl[k]] - Fall[cl[k]]) / rms(Fall[cl[k]]):.1e})"
        for k in ("CA", "P", "S", "base", "Na", "Mg", "Cl") if len(cl[k])))
# inter-nucleosome part of the contact term: forces on copy 1 from pairs that involve copy 2 cannot be separated here,
# so report the contact term separately for sites within 1.2 nm of the other copy
from scipy.spatial import cKDTree
NP, ND = 974, 880
i1 = np.r_[np.arange(0, NP), np.arange(2 * NP, 2 * NP + ND)]; i2_ = np.r_[np.arange(NP, 2 * NP), np.arange(2 * NP + ND, NM)]
near = np.r_[i1[cKDTree(xyz[i2_]).query(xyz[i1])[0] < 1.2], i2_[cKDTree(xyz[i1]).query(xyz[i2_])[0] < 1.2]]
print(f"\nsites within 1.2 nm of the other nucleosome: {len(near)}")
for label, ln, FO in MAP:
    FL = sum(L[n] for n in ln); d = FO[near] - FL[near]
    if rms(FO[near]) + rms(FL[near]) > 1e-12:
        print(f"   {label:34s} rms F {rms(FO[near]):10.4g}  rms dF {rms(d):.3e}  max {np.linalg.norm(d, axis=1).max():.3e}")
json.dump(res, open("../m2_terms.json", "w"), indent=1)
np.savez_compressed("../m2_terms.npz", types=types, xyz_nm=xyz, lammps_all=Fall, **{f"lmp_{n}": L[n] for n in names},
                    **{f"omm_g{g}": O[g] for g in O}, omm_g9_lammps_rules=OL[9], omm_g10_lammps_rules=OL[10])
