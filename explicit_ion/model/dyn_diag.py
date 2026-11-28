"""Stage 1 dynamics test of the full explicit-ion model (single nucleosome, 150 mM NaCl, rigid core + inner 73 bp)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, openmm as mm, openmm.unit as unit
from openabc.forcefields.rigid import createRigidBodies
import explicit_ion_model as eim

PROT, DNA, DATA, PC, FRAME = sys.argv[1:6]
DEV = sys.argv[6]; WCA = sys.argv[7] == "wca"; NSTEP = int(sys.argv[8]); TAG = sys.argv[9]
types, xyz = [], []
with open(FRAME) as f:
    it = iter(f)
    for ln in it:
        if ln.startswith("ITEM: ATOMS"):
            break
    for ln in it:
        s = ln.split(); types.append(int(s[1])); xyz.append([float(v) for v in s[3:6]])
types = np.array(types); xyz = np.array(xyz) / 10.0 + 30.0
NM = 1854
W = os.path.dirname(DATA)
for ln in open(f"{W}/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rigid = [int(v) - 1 for v in s[3:]]
t0 = time.time()
model, system, info = eim.build_system([PROT], DNA, PC, types[NM:], 60.0, rigid_groups=[rigid], p_dna_wca=WCA,
                                       pme=(3.5, 0.877483, 128))
print(f"[{TAG}] build {time.time() - t0:.0f} s, particles {info['n']}, exclusions {len(info['excl'])}, P-DNA WCA {WCA}")
plat = mm.Platform.getPlatformByName("CUDA")
fc = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]

if TAG == "A":   # force accuracy of the fast Ewald setting against a converged one (Coulomb group only)
    F = {}
    for name, (rc, al, g) in (("fast", (3.5, 0.877483, 128)), ("fast96", (3.5, 0.877483, 96)), ("ref", (2.0, 1.30411, 240))):
        fc.setCutoffDistance(rc); fc.setPMEParameters(al, g, g, g)
        c = mm.Context(system, mm.VerletIntegrator(0.001), plat, {"Precision": "double", "DeviceIndex": DEV})
        c.setPositions(xyz)
        st = c.getState(getForces=True, getEnergy=True, groups={16})
        F[name] = (st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom),
                   st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
        del c
    ch = np.abs(info["q"]) > 0
    rms = np.sqrt((F["ref"][0][ch] ** 2).sum(1).mean())
    for k in ("fast", "fast96"):
        d = np.sqrt(((F[k][0][ch] - F["ref"][0][ch]) ** 2).sum(1))
        print(f"  Coulomb {k}: energy {F[k][1]:.2f} (ref {F['ref'][1]:.2f}), force error rms {np.sqrt((d ** 2).mean()):.5f} "
              f"max {d.max():.4f} kcal/mol/A; rms force {rms:.3f}")
    fc.setCutoffDistance(3.5); fc.setPMEParameters(0.877483, 128, 128, 128)

createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, [rigid])
integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.1 / unit.picosecond, 10 * unit.femtosecond)
ctx = mm.Context(system, integ, plat, {"Precision": "mixed", "DeviceIndex": DEV})
ctx.setPositions(xyz); ctx.computeVirtualSites()
ctx.setVelocitiesToTemperature(300 * unit.kelvin, 7)
atoms = info["atoms"]
pidx = np.array(atoms.index[atoms["name"] == "P"])
strand = atoms.loc[pidx, "chainID"].values
from scipy.spatial import cKDTree
T = info["ltype"]
def contacts(x):
    xb = np.mod(x, 60.0)
    out = []
    for (a, b, rc) in ((35, 37, 0.35), (35, 1, 0.45), (37, 1, 0.6), (35, 35, 0.35), (37, 37, 0.45)):
        ta = cKDTree(xb[T == a], boxsize=60.0); tb = cKDTree(xb[T == b], boxsize=60.0)
        n = ta.count_neighbors(tb, rc)
        if a == b:
            n = (n - (T == a).sum()) // 2
        out.append(int(n))
    ch = np.isin(T, (16, 26)); an = np.isin(T, (18, 20))
    out.append(int(cKDTree(xb[T == 37], boxsize=60.0).count_neighbors(cKDTree(xb[ch], boxsize=60.0), 0.5)))
    out.append(int(cKDTree(xb[T == 35], boxsize=60.0).count_neighbors(cKDTree(xb[an], boxsize=60.0), 0.45)))
    return out
def report(tag):
    st = ctx.getState(getEnergy=True, getPositions=True)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    E = eim.energies(ctx)
    ke = st.getKineticEnergy().value_in_unit(unit.kilocalorie_per_mole)
    # DNA end-to-end distance (first and last P of strand I) and distance of each DNA end from the histone centre
    core = x[:974].mean(0); pI = x[pidx[strand == strand[0]]]
    print(f"[{TAG}] {tag}: Epot {st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole):.0f}, Ekin {ke:.0f} kcal/mol | "
          f"DNA bonded {E[5] + E[6] + E[7] + E[8]:.0f}, bp+cstk {E[9] + E[10]:.0f}, contacts {E[11]:.0f}, ionLJ {E[12]:.0f}, "
          f"diel {E[13]:.0f}, gauss {E[14] + E[15]:.0f}, coul {E[16]:.0f} | DNA end-end {np.linalg.norm(pI[0] - pI[-1]):.2f} nm, "
          f"ends from core {np.linalg.norm(pI[0] - core):.2f} / {np.linalg.norm(pI[-1] - core):.2f} nm | contacts Na-Cl<3.5A, Na-P<4.5A, Cl-P<6A, Na-Na<3.5A, Cl-Cl<4.5A, Cl-K/R<5A, Na-D/E<4.5A: {contacts(x)}", flush=True)
report("start")
t0 = time.time(); done = 0
while done < NSTEP:
    n = min(NSTEP // 10, NSTEP - done); integ.step(n); done += n
    report(f"{done * 0.01:.0f} ps")
dt = time.time() - t0
print(f"[{TAG}] device {DEV}: {NSTEP} steps in {dt:.1f} s = {NSTEP * 1e-5 / dt * 86400:.0f} ns/day")
