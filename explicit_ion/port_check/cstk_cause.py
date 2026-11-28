"""Test: is the cross-stacking difference the donor/acceptor symmetrisation?

OpenABC: every base is donor (with its 3' neighbour) and acceptor (with its 5' neighbour); each W-C pair is visited
twice (X donor / Y acceptor and Y donor / X acceptor) with energy/2.
LAMMPS pair_3spn2: each W-C pair once; b = lower atom id, d = higher; b-e (e = base before d) and d-f (f = base after b).
Variant "one-sided" = OpenABC force with energy * 2*step(index(a1) - index(d1)), i.e. donor = lower index only.

  python cstk_cause.py --prot P --dna D --pc PC --npz stage1_terms/terms.npz
CPU only (Reference platform, system that contains only the cross-stacking forces).
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import pc_common as pc

ap = argparse.ArgumentParser()
for k in ("prot", "dna", "pc", "npz"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
for k in ("prot", "dna", "pc", "npz"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
z = np.load(a.npz)
types = z["types"]; xyz = z["xyz_nm"]; FL = z["lmp_pair0_cstk"]; FO_gpu = z["omm_g10"]
os.makedirs("cstk_cause_tmp", exist_ok=True); os.chdir("cstk_cause_tmp")
model, system, info, _ = pc.build(a.prot, a.dna, a.pc, types[pc.NM:])
N = system.getNumParticles()
orig = [f for f in system.getForces() if isinstance(f, mm.CustomHbondForce) and f.getForceGroup() == 10]
print("cross-stacking forces in the model:", len(orig), " donors/acceptors/exclusions:",
      [(f.getNumDonors(), f.getNumAcceptors(), f.getNumExclusions()) for f in orig])

def clone(f, one_sided, group, excl10=False):
    e = f.getEnergyFunction()
    if one_sided:
        assert "energy=fdt3*" in e
        e = e.replace("energy=fdt3*", "energy=2*step(idxa-idxd)*fdt3*")
    g = mm.CustomHbondForce(e)
    for i in range(f.getNumPerDonorParameters()):
        g.addPerDonorParameter(f.getPerDonorParameterName(i))
    for i in range(f.getNumPerAcceptorParameters()):
        g.addPerAcceptorParameter(f.getPerAcceptorParameterName(i))
    if one_sided:
        g.addPerDonorParameter("idxd"); g.addPerAcceptorParameter("idxa")
    for i in range(f.getNumDonors()):
        d1, d2, d3, p = f.getDonorParameters(i)
        g.addDonor(d1, d2, d3, list(p) + ([float(d1)] if one_sided else []))
    for i in range(f.getNumAcceptors()):
        a1, a2, a3, p = f.getAcceptorParameters(i)
        g.addAcceptor(a1, a2, a3, list(p) + ([float(a1)] if one_sided else []))
    for i in range(f.getNumExclusions()):
        g.addExclusion(*f.getExclusionParticles(i))
    if excl10:      # LAMMPS: same molecule needs |id difference| > 10 (OpenABC excludes only |residue difference| <= 2)
        have = {tuple(f.getExclusionParticles(i)) for i in range(f.getNumExclusions())}
        strand = lambda i: (i - 974) // 440
        n = 0
        for i in range(f.getNumDonors()):
            d1 = f.getDonorParameters(i)[0]
            for j in range(f.getNumAcceptors()):
                a1 = f.getAcceptorParameters(j)[0]
                if strand(d1) == strand(a1) and abs(d1 - a1) <= 10 and (i, j) not in have:
                    g.addExclusion(i, j); n += 1
        print("   added exclusions (same strand, 3 residues apart):", n)
    g.setNonbondedMethod(f.getNonbondedMethod()); g.setCutoffDistance(f.getCutoffDistance()); g.setForceGroup(group)
    return g

s2 = mm.System()
for i in range(N):
    s2.addParticle(1.0)
s2.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
for f in orig:
    s2.addForce(clone(f, False, 1)); s2.addForce(clone(f, True, 2)); s2.addForce(clone(f, True, 3, True)); s2.addForce(clone(f, False, 4, True))
c = mm.Context(s2, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
c.setPositions(xyz)
U = unit.kilocalorie_per_mole / unit.angstrom; UE = unit.kilocalorie_per_mole
get = lambda g: (c.getState(getForces=True, getEnergy=True, groups={g}))
S1, S2 = get(1), get(2)
F1 = S1.getForces(asNumpy=True).value_in_unit(U); F2 = S2.getForces(asNumpy=True).value_in_unit(U)
print("energy kcal/mol: OpenABC (symmetric) %.4f   one-sided %.4f" % (S1.getPotentialEnergy().value_in_unit(UE),
                                                                    S2.getPotentialEnergy().value_in_unit(UE)))
rms = lambda v: float(np.sqrt((v ** 2).sum(1).mean()))
dna = np.arange(974, pc.NM)
def rep(name, A, B):
    d = np.linalg.norm(A[dna] - B[dna], axis=1)
    print(f"{name:46s} rms dF {rms(A[dna] - B[dna]):.3e}  max {d.max():.3e}  n(>1e-3) {(d > 1e-3).sum()} of {len(dna)}"
          f"   rel {rms(A[dna] - B[dna]) / rms(B[dna]):.2e}")
    return d
rep("Reference symmetric - CUDA group 10", F1, FO_gpu)
rep("OpenABC symmetric - LAMMPS", F1, FL)
rep("one-sided (donor = lower index) - LAMMPS", F2, FL)
F3 = get(3).getForces(asNumpy=True).value_in_unit(U); F4 = get(4).getForces(asNumpy=True).value_in_unit(U)
print("energy one-sided + excl %.4f ; symmetric + excl %.4f" % (get(3).getPotentialEnergy().value_in_unit(UE), get(4).getPotentialEnergy().value_in_unit(UE)))
rep("symmetric + 3-residue exclusion - LAMMPS", F4, FL)
d = rep("one-sided + 3-residue exclusion - LAMMPS", F3, FL)
k = np.argsort(d)[::-1][:12]
print("largest residuals of the one-sided variant (index, type, |dF|, |F_lmp|):")
for j in k:
    i = dna[j]; print(f"   {i} t{types[i]:2d} {d[j]:.4e} {np.linalg.norm(FL[i]):.4f}")
np.savez_compressed("../stage1_terms/cstk_cause.npz", omm_sym=F1, omm_onesided=F2, omm_onesided_excl=F3, omm_sym_excl=F4)
