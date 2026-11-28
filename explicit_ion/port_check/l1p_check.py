"""Perturbed single-nucleosome frame (L1 + Gaussian noise on the DNA sites): base-pair and cross-stacking forces,
LAMMPS with / without the production rigid-group neighbour exclusion vs OpenMM with dna_rules="lammps".

  python l1p_check.py make                      -> lmp_l1p/{data.l1p, LP_on.in, LP_off.in, l1p.npz}
  python l1p_check.py cmp --prot P --dna D --pc PC
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
NM, BOX = 1854, 60.0
SIG = 0.04            # nm
if sys.argv[1] == "make":
    z = np.load("stage1_terms/terms.npz"); xyz = z["xyz_nm"].astype(float).copy()
    rng = np.random.default_rng(7); xyz[974:NM] += rng.normal(0, SIG, (NM - 974, 3))
    xyz[NM:] %= BOX
    os.makedirs("lmp_l1p", exist_ok=True)
    out, cur = [], None
    for ln in open("lmp_terms/data.prot_dna_ions"):
        s = ln.split()
        if s and s[0] in ("Masses", "Atoms", "Bonds", "Angles", "Dihedrals", "Velocities"):
            cur = s[0]
        elif cur == "Atoms" and s:
            p = xyz[int(s[0]) - 1] * 10 - BOX * 5
            ln = " ".join(s[:5]) + f" {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n"
        out.append(ln)
    open("lmp_l1p/data.l1p", "w").writelines(out)
    np.savez_compressed("lmp_l1p/l1p.npz", xyz_nm=xyz, types=z["types"])
    for tag, excl in (("on", "neigh_modify exclude group nucl1 nucl1\n"), ("off", "")):
        s = f"""units               real
atom_style          awsemmd
boundary            p p p
newton              on
variable            T   equal  300
variable            salt        equal   150.0
variable            cut_lj_pair equal   20.0
variable            dielec      equal   78.0
read_data           data.l1p
bond_style          hybrid list ../lmp_terms/dna_list_files/in00_bond.list list/ca ../lmp_terms/prot_list_files/ca_bond_list.txt
angle_style         hybrid stacking/3spn2   list    ../lmp_terms/dna_list_files/in00_angl.list list/ca ../lmp_terms/prot_list_files/ca_angle_list.txt
dihedral_style      hybrid list ../lmp_terms/dna_list_files/in00_dihe.list list/ca ../lmp_terms/prot_list_files/ca_dihed_list_zero.txt
pair_style          hybrid/overlay 3spn2 bdna/curv ${{T}} ${{salt}} 18.0 20.0 list ../lmp_terms/prot_list_files/ca_pair_list_zero.txt ${{cut_lj_pair}} nocheck coul/long 20.0 coul/diel 12.0 gauss/cut 12.0 gauss/cut 12.0 lj/cut 12.0
pair_coeff          * * list
dielectric          ${{dielec}}
include             ../lmp_terms/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
pair_modify         shift yes
include             ../lmp_terms/forcefield/bonded_ff.txt
include             ../lmp_terms/groupsDefinition/group_rigid_innerlayer.txt
neighbor            5      bin
{excl}neigh_modify        check  yes     one 5000
atom_modify         sort 0 0.0
special_bonds       lj 0.0 0.0 0.0
comm_modify mode single cutoff 30.0
timestep            10.0
thermo 1
"""
        for name, sw in (("bp", "bp"), ("cstk", "cstk")):
            s += f"""shell putenv PC_TERM=pair:0
shell putenv PC_3SPN2={sw}
dump f all custom 1 f_{tag}_{name}.dump id type fx fy fz
dump_modify f sort id format float %.12g
run 0
undump f
"""
        open(f"lmp_l1p/LP_{tag}.in", "w").write(s)
    sys.exit()

import openmm as mm, openmm.unit as unit
import pc_common as pc
import explicit_ion_model as eim
ap = argparse.ArgumentParser(); ap.add_argument("mode")
for k in ("prot", "dna", "pc"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
for k in ("prot", "dna", "pc"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
z = np.load("lmp_l1p/l1p.npz"); xyz = z["xyz_nm"]; types = z["types"].astype(int)
def lf(name):
    step, lo, hi, D = next(pc.read_dump(f"lmp_l1p/f_{name}.dump")); return np.stack([D["fx"], D["fy"], D["fz"]], 1)
L = {n: lf(n) for n in ("on_bp", "on_cstk", "off_bp", "off_cstk")}
for ln in open("lmp_terms/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rig = np.array([int(v) - 1 for v in s[3:]])
isr = np.zeros(len(types), bool); isr[rig] = True
dna = np.arange(974, NM); free = dna[~isr[dna]]
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean()))
for n in ("bp", "cstk"):
    d = np.linalg.norm(L[f"on_{n}"] - L[f"off_{n}"], axis=1); k = np.where(d > 1e-9)[0]
    print(f"LAMMPS {n}: exclusion on - off: particles changed {len(k)}, outside the rigid group {int((~isr[k]).sum())}:",
          [(int(i), int(types[i]), round(float(d[i]), 4)) for i in k[~isr[k]]])
os.makedirs("l1p_tmp", exist_ok=True); os.chdir("l1p_tmp")
U = unit.kilocalorie_per_mole / unit.angstrom
for label, rules, rg, ref in (("openabc rules              ", "openabc", (), "off"), ("lammps rules, no rigid group", "lammps", (), "off"),
                              ("lammps rules, no rigid group", "lammps", (), "on"), ("lammps rules + rigid group  ", "lammps", [rig], "on")):
    model, system, info = eim.build_system([a.prot], a.dna, a.pc, types[NM:], pc.BOX, rigid_groups=rg, p_dna_wca=True,
                                           pme=pc.PME_FINE, dna_rules=rules)
    s = mm.System()
    for i in range(system.getNumParticles()):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    for f in system.getForces():
        if f.getForceGroup() in (9, 10):
            s.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(f)))
    PL = os.environ.get("PLAT", "Reference"); c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(PL), {"Precision": "double", "DeviceIndex": "0"} if PL == "CUDA" else {}); c.setPositions(xyz)
    for g, n in ((9, "bp"), (10, "cstk")):
        F = c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(U); FL = L[f"{ref}_{n}"]
        for nm_, idx in (("all 880 DNA sites", dna), ("442 non-rigid", free)):
            d = np.linalg.norm(F[idx] - FL[idx], axis=1)
            print(f"OpenMM {label} vs LAMMPS exclusion {ref:3s} | {n:4s} | {nm_:17s}: rms F {rms(FL[idx]):8.3f}  rms dF {rms(F[idx] - FL[idx]):.3e}  max {d.max():.3e}  n(>1e-3) {(d > 1e-3).sum()}")
