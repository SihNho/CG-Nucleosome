"""Compare Coulomb (PME) forces of the 12 x 167 array system for different Ewald splits at one configuration.
   python pme_check.py <array dir> <device>     (150 nm box, Mg 3127, Cl 4064; no rigid bodies: only group 16 is compared)"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
from scipy.spatial import cKDTree
import explicit_ion_model as eim
arr = os.path.abspath(sys.argv[1]); dev = sys.argv[2]; N = 12; box = 150.0
W = os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))
PC = f"{W}/explicit_ion/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
os.makedirs(f"{arr}/../pme_check", exist_ok=True); os.chdir(f"{arr}/../pme_check")
ion_types = np.array([36] * 3127 + [37] * 4064)
SETS = [("3.5 nm / 320 (used so far)", 3.5, 0.877483, 320), ("reference 3.5 nm / 480", 3.5, 0.877483, 480),
        ("5.0 nm / 224", 5.0, 0.614238, 224), ("7.0 nm / 160", 7.0, 0.438742, 160), ("7.0 nm / 192", 7.0, 0.438742, 192)]
model, system, info = eim.build_system([f"{arr}/prot_{k}.pdb" for k in range(N)], f"{arr}/dna.pdb", PC, ion_types, box,
                                       pme=SETS[0][1:])
nm = info["n_macro"]
macro = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open("cg_macro.pdb") if l.startswith("ATOM")]) / 10
macro += box / 2 - macro.mean(0)
rng = np.random.default_rng(1)
ions = rng.random((len(ion_types) * 3, 3)) * box
ions = ions[cKDTree(macro % box, boxsize=box).query(ions, distance_upper_bound=1.2)[0] > 1.2][:len(ion_types)]
# put a third of the Mg close to phosphates so that the test includes ion-DNA close pairs
p = macro[info["atoms"]["name"].values[:nm] == "P"]
ions[:1000] = p[rng.choice(len(p), 1000, replace=False)] + rng.normal(size=(1000, 3)) * 0.1 + np.array([0.55, 0, 0])
xyz = np.vstack([macro, ions])
fc = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
res = {}
for name, rc, al, gr in SETS:
    fc.setCutoffDistance(rc); fc.setPMEParameters(al, gr, gr, gr)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeviceIndex": dev})
    ctx.setPositions(xyz)
    st = ctx.getState(getForces=True, getEnergy=True, groups={16})
    res[name] = (st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom),
                 st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
    del ctx
ref = res["reference 3.5 nm / 480"]
print(f"reference Coulomb energy {ref[1]:.2f} kcal/mol, rms force {np.sqrt((ref[0] ** 2).sum(1).mean()):.4f} kcal/mol/A")
for name, (f, e) in res.items():
    d = np.linalg.norm(f - ref[0], axis=1)
    print(f"{name:28s} dE {e - ref[1]:+8.3f} kcal/mol   force error rms {np.sqrt((d ** 2).mean()):.2e}  max {d.max():.2e} kcal/mol/A")
