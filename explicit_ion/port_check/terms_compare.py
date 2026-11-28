"""Stage 1b: per-term forces, LAMMPS (diagnostic build, one term per 'run 0') vs OpenMM force groups, same frame.

  python terms_compare.py --dir lmp_terms --prot P --dna D --data DATA --pc PC [--device 0] [--out stage1_terms]

LAMMPS dumps f_<term>.dump come from pc_terms_run.sh (PC_TERM / PC_3SPN2 switches). OpenMM: CUDA double, fine Ewald.
Units kcal/mol/A. For each matched term and particle class: rms|F| (OpenMM), rms and max |dF|, rms|dF|/rms|F|.
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import pc_common as pc
import explicit_ion_model as eim

ap = argparse.ArgumentParser()
for k in ("dir", "prot", "dna", "data", "pc"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--device", default="0"); ap.add_argument("--out", default="stage1_terms")
a = ap.parse_args()
for k in ("dir", "prot", "dna", "data", "pc"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); os.chdir(out)

def lf(name):
    step, lo, hi, D = next(pc.read_dump(f"{a.dir}/f_{name}.dump"))
    return np.stack([D["fx"], D["fy"], D["fz"]], 1), D, lo

Fall, D, lo = lf("all")
types = D["type"].astype(int)
xyz = (np.stack([D["x"], D["y"], D["z"]], 1) - lo) / 10.0
names = ["bond0", "bond1", "angle0", "angle1", "angle2", "dihedral0", "dihedral1", "pair0", "pair0_bp", "pair0_cstk",
         "pair0_excl", "pair0_coul", "pair1", "pair2", "pair3", "pair4", "pair5", "pair6", "kspace", "all2"]
L = {n: lf(n)[0] for n in names}
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean()))
print("LAMMPS consistency (rms, kcal/mol/A):")
print(f"  all (2nd evaluation) - all            {rms(L['all2'] - Fall):.3e}")
tot = sum(L[n] for n in ("bond0", "bond1", "angle0", "angle1", "angle2", "dihedral0", "dihedral1", "pair0", "pair1",
                         "pair2", "pair3", "pair4", "pair5", "pair6", "kspace"))
print(f"  sum of terms - all                    {rms(tot - Fall):.3e}")
print(f"  3spn2 bp+cstk+excl+coul - 3spn2       {rms(L['pair0_bp'] + L['pair0_cstk'] + L['pair0_excl'] + L['pair0_coul'] - L['pair0']):.3e}")
for n in ("dihedral1", "pair1", "pair0_coul"):
    print(f"  rms |F| of {n:12s} (expected 0)   {rms(L[n]):.3e}")

model, system, info, _ = pc.build(a.prot, a.dna, a.pc, types[pc.NM:])
fc = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
pme = pc.PME_FINE
fc.setCutoffDistance(pme[0]); fc.setPMEParameters(pme[1], pme[2], pme[2], pme[2])
c = pc.context(system, mm.VerletIntegrator(0.001), "CUDA", "double", a.device)
c.setPositions(xyz)
U = unit.kilocalorie_per_mole / unit.angstrom
O = {g: c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(U) for g in eim.GROUPS}
Oall = c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(U)
print(f"\nOpenMM (CUDA double, fine Ewald) total - LAMMPS total: rms {rms(Oall - Fall):.4e}")

# (label, LAMMPS terms, OpenMM groups)
MAP = [("DNA bonds", ["bond0"], [5]), ("protein bonds", ["bond1"], [1]), ("DNA stacking (angle)", ["angle0"], [7]),
       ("DNA angles", ["angle1"], [6]), ("protein angles", ["angle2"], [2]), ("DNA dihedrals", ["dihedral0"], [8]),
       ("base pairs", ["pair0_bp"], [9]), ("cross stacking", ["pair0_cstk"], [10]),
       ("excl. vol + contacts + ion LJ", ["pair0_excl", "pair1", "pair6"], [11, 12]),
       ("coul/diel", ["pair3"], [13]), ("gauss 1", ["pair4"], [14]), ("gauss 2", ["pair5"], [15]),
       ("Coulomb (real + reciprocal)", ["pair2", "kspace", "pair0_coul"], [16])]
cls = pc.particle_classes(types); cls["all"] = np.arange(len(types))
endm = (types >= 7) & (types <= 14)
res = []
print(f"\n{'term':32s} {'class':5s} {'n':>6s} {'rms|F|':>10s} {'rms dF':>10s} {'max dF':>10s} {'rel':>9s}")
DF = {}
for label, lt, og in MAP:
    FL = sum(L[n] for n in lt); FO = sum(O[g] for g in og); d = FL - FO; DF[label] = d
    dn = np.linalg.norm(d, axis=1)
    for cn, idx in cls.items():
        if len(idx) == 0:
            continue
        rf = rms(FO[idx]); rl = rms(FL[idx])
        if rf == 0 and rl == 0:
            continue
        r_ = dict(term=label, cls=cn, n=len(idx), rmsF_omm=rf, rmsF_lmp=rl, rms_dF=rms(d[idx]), max_dF=float(dn[idx].max()),
                  rel=rms(d[idx]) / rf if rf > 0 else float("inf"))
        res.append(r_)
        if cn == "all" or r_["rms_dF"] > 1e-4:
            print(f"{label:32s} {cn:5s} {len(idx):6d} {rf:10.4f} {r_['rms_dF']:10.2e} {r_['max_dF']:10.2e} {r_['rel']:9.1e}")
dtot = np.linalg.norm(Fall - Oall, axis=1)
worst = np.argsort(dtot)[::-1][:20]
print("\n20 largest |F_lammps - F_openmm| (total), per-term |dF| on that particle (terms > 1e-3 shown); E = end type 7-14:")
wl = []
for i in worst:
    per = {k: float(np.linalg.norm(v[i])) for k, v in DF.items()}
    top = sorted(per.items(), key=lambda kv: -kv[1])
    print(f"  {i:6d} type {types[i]:2d}{' E' if endm[i] else '  '} |dF| {dtot[i]:7.4f}  " + ", ".join(f"{k} {v:.4f}" for k, v in top if v > 1e-3))
    wl.append(dict(i=int(i), type=int(types[i]), end=bool(endm[i]), dF=float(dtot[i]), terms=per))
# where in the DNA do the differing terms sit: by nucleotide position along each strand
dna = np.arange(974, pc.NM)
for label in ("base pairs", "cross stacking", "DNA stacking (angle)", "excl. vol + contacts + ion LJ"):
    dn = np.linalg.norm(DF[label][dna], axis=1); k = np.argsort(dn)[::-1][:8]
    print(f"\n{label}: n(|dF| > 1e-3) = {(dn > 1e-3).sum()} of {len(dna)} DNA sites; largest:")
    print("   " + ", ".join(f"{dna[j]}(t{types[dna[j]]}{'E' if endm[dna[j]] else ''}) {dn[j]:.3f}" for j in k))
np.savez_compressed("terms.npz", types=types, xyz_nm=xyz, lammps_all=Fall, openmm_all=Oall,
                    **{"lmp_" + n: v for n, v in L.items()}, **{f"omm_g{g}": v for g, v in O.items()})
json.dump(dict(rows=res, worst=wl, groups={str(k): v for k, v in eim.GROUPS.items()},
               mapping=[dict(term=l, lammps=lt, openmm=og) for l, lt, og in MAP]), open("stage1_terms.json", "w"), indent=1)
print("\nwritten", os.path.abspath("stage1_terms.json"))
