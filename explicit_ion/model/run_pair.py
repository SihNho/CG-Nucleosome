"""Pair PMF: two nucleosomes (147 bp each, no linker) with explicit ions; one umbrella window on the centre distance.

  python run_pair.py <outdir> <r0 A> <n Na> <n Mg> <n Cl> <box nm> <total steps> <device> [k kcal/mol/A^2]

Setup follows Lin & Zhang 2024 (Appendix 1): harmonic restraint on the distance between the two histone-core
centres, k = 0.01 kcal/mol/A^2; each nucleosome = rigid histone core + central 73 bp; 10 fs; 300 K.
Differences: Langevin thermostat (0.1/ps) instead of Nose-Hoover; 1D windows in r only (no angle restraint).
The run is resumable: rerun the same command and it continues from the checkpoint.
Outputs in <outdir>: cv.csv (time ps, r nm, angle between nucleosome planes deg, Epot kcal/mol),
macro.npy (macromolecule coordinates every 100 ps), state.chk, setup.json.
"""
import sys, os, json, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
from scipy.spatial import cKDTree
from openabc.forcefields.rigid import createRigidBodies
import explicit_ion_model as eim

out = os.path.abspath(sys.argv[1]); r0 = float(sys.argv[2]); nNa, nMg, nCl = (int(v) for v in sys.argv[3:6])
box = float(sys.argv[6]); total = int(sys.argv[7]); dev = sys.argv[8]
kumb = float(sys.argv[9]) if len(sys.argv) > 9 else 0.01
REF = os.path.join(os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT")), "ref/Explicit_Ion_Chromatin/Examples/single_nucleosome")
PROT = f"{REF}/setup/sbm_scripts/single_nucl/smog2/nucleosome_prot.pdb"
DNA = f"{REF}/setup/post_processing/dnaCoord_from_xtal/nucleosome_dna.pdb"
LREF = os.path.join(os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT")), "explicit_ion/lmp_ref")
PC = f"{LREF}/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
os.makedirs(out, exist_ok=True); os.chdir(out)
NP, ND = 974, 880

for ln in open(f"{LREF}/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rig1 = np.array([int(v) - 1 for v in s[3:]])
def nuc_index(k):       # single-nucleosome index -> index in the two-nucleosome system (proteins first, then DNAs)
    return np.where(rig1 < NP, k * NP + rig1, 2 * NP + k * ND + (rig1 - NP))
rigid = [nuc_index(0), nuc_index(1)]

def pdb_xyz(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith("ATOM")])
def shifted(path, new, vec):
    with open(new, "w") as f:
        for l in open(path):
            if l.startswith("ATOM"):
                x, y, z = float(l[30:38]) + vec[0], float(l[38:46]) + vec[1], float(l[46:54]) + vec[2]
                l = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
            f.write(l)

# nucleosome axis (normal of the DNA superhelix plane) from the atomistic DNA phosphorus atoms
P = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(DNA) if l.startswith("ATOM") and l[12:16].strip() == "P"])
axis = np.linalg.svd(P - P.mean(0))[2][2]
# START_FROM=<finished window dir>: start from the last saved macromolecule frame of that window (used for
# windows at short distance, where placing the second copy by translation would overlap the first).
START = os.environ.get("START_FROM", "")
shift = 100.0 if START else r0          # the PDB copy only supplies topology/internal geometry when START is set
shifted(PROT, "prot2.pdb", axis * shift); shifted(DNA, "dna2.pdb", axis * shift)

ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
t0 = time.time()
model, system, info = eim.build_system([PROT, "prot2.pdb"], [DNA, "dna2.pdb"], PC, ion_types, box,
                                       rigid_groups=rigid, p_dna_wca=True, pme=(3.5, 0.877483, int(round(128 * box / 60 / 8) * 8)))
nm = info["n_macro"]; assert nm == 2 * (NP + ND), nm
net = info["q"].sum(); assert abs(net) < 1e-6, f"system not neutral: {net}"
# restraint on the distance between histone-core centres (rigid protein atoms, equal weights)
cores = [[int(i) for i in g if i < 2 * NP] for g in rigid]
fr = mm.CustomCentroidBondForce(2, "0.5*ku*(distance(g1,g2)-r0)^2")
fr.addGlobalParameter("ku", kumb * 4.184 * 100.0); fr.addGlobalParameter("r0", r0 / 10.0)
for c in cores:
    fr.addGroup(c, [1.0] * len(c))
fr.addBond([0, 1], []); fr.setUsesPeriodicBoundaryConditions(True); fr.setForceGroup(20)
system.addForce(fr)

macro = pdb_xyz("cg_macro.pdb") / 10.0
if START:
    macro = np.load(os.path.join(START, "macro.npy"))[-1].astype(float)
    assert macro.shape == (nm, 3), macro.shape
macro += box / 2 - macro.mean(0)
rng = np.random.default_rng(int(r0 * 10) + nMg)
nside = int(math.ceil((2.0 * len(ion_types)) ** (1 / 3)))
g = (np.indices((nside,) * 3).reshape(3, -1).T + 0.5) * (box / nside)
g = g[cKDTree(macro % box, boxsize=box).query(g, distance_upper_bound=1.2)[0] > 1.2]
assert len(g) >= len(ion_types), "not enough free lattice sites for the ions"
ions = g[rng.choice(len(g), len(ion_types), replace=False)]
rng.shuffle(ions)
xyz = np.vstack([macro, ions])

createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, [list(map(int, g_)) for g_ in rigid])
integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.1 / unit.picosecond, 10 * unit.femtosecond)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeviceIndex": dev})
done = 0
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); done = json.load(open("progress.json"))["steps"]
    rows = open("cv.csv").read().splitlines()          # drop lines written after the checkpoint
    keep = [rows[0]] + [l for l in rows[1:] if l.count(",") == 3 and float(l.split(",")[0]) <= done * 0.01 + 1e-6]
    open("cv.csv", "w").write("\n".join(keep) + "\n")
    print(f"resumed at step {done}", flush=True)
else:
    ctx.setPositions(xyz); ctx.computeVirtualSites()
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 500)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, int(r0))
    json.dump(dict(r0_A=r0, k=kumb, start_from=START, Na=nNa, Mg=nMg, Cl=nCl, box_nm=box, particles=info["n"], n_macro=nm,
                   pme=list(fc_ := [3.5, 0.877483, int(round(128 * box / 60 / 8) * 8)]), friction_per_ps=0.1, dt_fs=10,
                   E_before_min=e0, E_after_min=e1, build_s=time.time() - t0), open("setup.json", "w"), indent=1)
    open("cv.csv", "w").write("time_ps,r_nm,plane_angle_deg,epot_kcal\n")
    print(f"built in {time.time() - t0:.0f} s; particles {info['n']}; E {e0:.0f} -> {e1:.0f} kcal/mol after minimisation", flush=True)

pidx = [np.array([i for i in g_ if i >= 2 * NP and info["ltype"][i] == 1]) for g_ in rigid]   # rigid-DNA phosphates
def cvs():
    st = ctx.getState(getPositions=True, getEnergy=True)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    c = [x[cc].mean(0) for cc in cores]
    d = c[1] - c[0]; d -= box * np.round(d / box)
    n = [np.linalg.svd(x[p] - x[p].mean(0))[2][2] for p in pidx]
    ang = math.degrees(math.acos(min(1.0, abs(float(n[0] @ n[1])))))
    return np.linalg.norm(d), ang, st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole), x[:nm]

CH, SAVE = 500, 10000
frames = list(np.load("macro.npy"))[:done // 10000] if os.path.exists("macro.npy") and done else []
t0 = time.time(); start = done
while done < total:
    integ.step(CH); done += CH
    r, ang, ep, xm = cvs()
    with open("cv.csv", "a") as f:
        f.write(f"{done * 0.01:.1f},{r:.4f},{ang:.2f},{ep:.1f}\n")
    if done % SAVE == 0:
        frames.append(xm.astype(np.float32))
    if done % 50000 == 0 or done >= total:             # checkpoint every 0.5 ns; write-then-rename so a kill cannot corrupt
        np.save("macro_tmp.npy", np.array(frames[:done // SAVE])); os.replace("macro_tmp.npy", "macro.npy")
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done), open("progress_tmp.json", "w")); os.replace("progress_tmp.json", "progress.json")
    if done % 200000 == 0 or done >= total:
        rate = (done - start) * 1e-5 / (time.time() - t0) * 86400
        print(f"step {done} ({done * 1e-5:.1f} ns) r {r:.2f} nm angle {ang:.0f} deg  {rate:.0f} ns/day", flush=True)
print("finished", flush=True)
