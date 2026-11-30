"""Stage 2, paper conditions: two 147-bp 601 nucleosomes with explicit ions, umbrella window in (r, theta).

  python run_pair2d.py <outdir> <r0 A> <theta0 deg> <n Na> <n Mg> <n Cl> <box nm> <total steps> <device> [thermostat nh|langevin]

Follows Lin & Zhang 2024 (Appendix, 'nucleosome pair'): harmonic restraints 0.5*k*(x-x0)^2 on
  r     = distance between nucleosome centres,           k = 0.01  kcal/mol/A^2
  theta = angle between the nucleosome plane normals w,  k = 0.001 kcal/mol/deg^2
with the paper's residue-based frame (1KX5 chains A-H numbered consecutively, 1-based):
  centre  = centroid of residues 63-120, 165-217, 263-324, 398-462, 550-607, 652-704, 750-811, 885-949
  v       = centre -> centroid of 81-131, 568-618 (dyad);  u = centre -> centroid of 63-120, 165-217, 750-811, 885-949
  w       = u x v
Rigid body per nucleosome = histone core + central 73 bp (authors' group file); 10 fs; 300 K; Nose-Hoover chain
thermostat with 1 ps coupling (paper) unless 'langevin' is given.
Start: nucleosome 2 is a copy of nucleosome 1 rotated by theta0 about u1 and moved along w1 to
max(r0, 60 + 55*|sin theta0|) A, so the two copies never overlap (the paper does not describe its starting placement).
Resumable. Outputs: cv.csv (time ps, r nm, theta deg, Epot kcal/mol, T K), macro.npy (every 500 ps), state.chk, setup.json.
"""
import sys, os, json, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
from scipy.spatial import cKDTree
from openabc.forcefields.rigid import createRigidBodies
import explicit_ion_model as eim

out = os.path.abspath(sys.argv[1]); r0 = float(sys.argv[2]); th0 = float(sys.argv[3])
nNa, nMg, nCl = (int(v) for v in sys.argv[4:7]); box = float(sys.argv[7]); total = int(sys.argv[8]); dev = sys.argv[9]
thermo = sys.argv[10] if len(sys.argv) > 10 else "nh"
os.environ.setdefault("CG_TPL_DEVICE", dev)   # DNA template build on the same visible device as the run (cg_platform.py)
RULES = os.environ.get("DNA_RULES", "openabc")     # run_pair2d_rules.py: the only change from run_pair2d.py
BASE_STEPS = os.environ.get("BASE_STEPS", "openabc")  # DNA template base-step table (base_steps.py)
KR, KTH = 0.01, 0.001
W = os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))
PROT = f"{W}/ref/Explicit_Ion_Chromatin/Examples/single_nucleosome/setup/sbm_scripts/single_nucl/smog2/nucleosome_prot.pdb"
DNA = f"{W}/explicit_ion/stage2/inputs/nucleosome_dna_601.pdb"
LREF = f"{W}/explicit_ion/lmp_ref"
PC = f"{LREF}/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
os.makedirs(out, exist_ok=True); os.chdir(out)
NP, ND = 974, 880

def rng_idx(spans):                       # 1-based inclusive residue spans -> 0-based indices
    return np.concatenate([np.arange(a - 1, b) for a, b in spans])
G_C = rng_idx([(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)])
G_D = rng_idx([(81, 131), (568, 618)])
G_U = rng_idx([(63, 120), (165, 217), (750, 811), (885, 949)])

def frame(ca):                            # ca: (974, 3) -> centre, u, v, w (unit vectors)
    c = ca[G_C].mean(0); v = ca[G_D].mean(0) - c; u = ca[G_U].mean(0) - c
    w = np.cross(u, v)
    return c, u / np.linalg.norm(u), v / np.linalg.norm(v), w / np.linalg.norm(w)

for ln in open(f"{LREF}/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rig1 = np.array([int(v) - 1 for v in s[3:]])
rigid = [np.where(rig1 < NP, k * NP + rig1, 2 * NP + k * ND + (rig1 - NP)) for k in range(2)]

def atoms(path, sel=None):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path)
                     if l.startswith("ATOM") and (sel is None or l[12:16].strip() == sel)])
def transformed(path, new, R, t):
    with open(new, "w") as f:
        for l in open(path):
            if l.startswith("ATOM"):
                p = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) @ R.T + t
                l = f"{l[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{l[54:]}"
            f.write(l)
def rot(n, deg):
    a = math.radians(deg); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

ca = atoms(PROT, "CA"); assert len(ca) == NP, len(ca)
c1, u1, v1, w1 = frame(ca)
rstart = max(r0, 60.0 + 55.0 * abs(math.sin(math.radians(th0))), float(os.environ.get("RSTART_MIN_A", "0")))  # RSTART_MIN_A: clean restart of r60 windows (2026-11-20); unset = unchanged
R = rot(u1, th0); t = c1 - c1 @ R.T + w1 * rstart       # rotate about u1 through the centre, then move along w1
transformed(PROT, "prot2.pdb", R, t); transformed(DNA, "dna2.pdb", R, t)

ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
t0 = time.time(); pme = (3.5, 0.877483, int(round(128 * box / 60 / 8) * 8))
model, system, info = eim.build_system([PROT, "prot2.pdb"], [DNA, "dna2.pdb"], PC, ion_types, box,
                                       rigid_groups=rigid, p_dna_wca=True, pme=pme, dna_rules=RULES,
                                       base_steps=BASE_STEPS)
nm = info["n_macro"]; assert nm == 2 * (NP + ND), nm
assert abs(info["q"].sum()) < 1e-6, f"system not neutral: {info['q'].sum()}"

grp = [[(k * NP + g).tolist() for g in (G_C, G_D, G_U)] for k in range(2)]
fr = mm.CustomCentroidBondForce(2, "0.5*kr*(distance(g1,g2)-r0)^2")
fr.addGlobalParameter("kr", KR * 4.184 * 100.0); fr.addGlobalParameter("r0", r0 / 10.0)
for k in range(2):
    fr.addGroup(grp[k][0], [1.0] * len(grp[k][0]))
fr.addBond([0, 1], []); fr.setUsesPeriodicBoundaryConditions(True); fr.setForceGroup(20); system.addForce(fr)
# theta: groups 1-3 = centre, dyad, u of nucleosome 1; 4-6 = the same of nucleosome 2
ex = ("0.5*kth*(theta-th0)^2; theta=acos(min(0.9999999,max(-0.9999999,cw)));"
      "cw=(wax*wbx+way*wby+waz*wbz)/sqrt((wax^2+way^2+waz^2)*(wbx^2+wby^2+wbz^2));"
      "wax=uay*vaz-uaz*vay; way=uaz*vax-uax*vaz; waz=uax*vay-uay*vax;"
      "wbx=uby*vbz-ubz*vby; wby=ubz*vbx-ubx*vbz; wbz=ubx*vby-uby*vbx;"
      "uax=x3-x1; uay=y3-y1; uaz=z3-z1; vax=x2-x1; vay=y2-y1; vaz=z2-z1;"
      "ubx=x6-x4; uby=y6-y4; ubz=z6-z4; vbx=x5-x4; vby=y5-y4; vbz=z5-z4")
ft = mm.CustomCentroidBondForce(6, ex)
ft.addGlobalParameter("kth", KTH * 4.184 * (180.0 / math.pi) ** 2); ft.addGlobalParameter("th0", math.radians(th0))
for k in range(2):
    for g in grp[k]:
        ft.addGroup(g, [1.0] * len(g))
ft.addBond([0, 1, 2, 3, 4, 5], []); ft.setUsesPeriodicBoundaryConditions(False); ft.setForceGroup(21); system.addForce(ft)

def pdb_xyz(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith("ATOM")])
macro = pdb_xyz("cg_macro.pdb") / 10.0
macro += box / 2 - macro.mean(0)
seed = int(r0 * 10) * 1000 + int(th0)
rng = np.random.default_rng(seed)
nside = int(math.ceil((2.0 * len(ion_types)) ** (1 / 3)))
g = (np.indices((nside,) * 3).reshape(3, -1).T + 0.5) * (box / nside)
g = g[cKDTree(macro % box, boxsize=box).query(g, distance_upper_bound=1.2)[0] > 1.2]
assert len(g) >= len(ion_types), "not enough free lattice sites for the ions"
ions = g[rng.choice(len(g), len(ion_types), replace=False)]
xyz = np.vstack([macro, ions])

createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, [list(map(int, g_)) for g_ in rigid])
if thermo == "nh":
    integ = mm.NoseHooverIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 10 * unit.femtosecond)
else:
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.1 / unit.picosecond, 10 * unit.femtosecond)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeviceIndex": dev})
ndof = sum(3 for i in range(system.getNumParticles()) if system.getParticleMass(i).value_in_unit(unit.dalton) > 0) \
    - system.getNumConstraints() - 3
done = 0
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); done = json.load(open("progress.json"))["steps"]
    rows = open("cv.csv").read().splitlines()
    keep = [rows[0]] + [l for l in rows[1:] if l.count(",") == 4 and float(l.split(",")[0]) <= done * 0.01 + 1e-6]
    open("cv.csv", "w").write("\n".join(keep) + "\n")
    print(f"resumed at step {done}", flush=True)
else:
    ctx.setPositions(xyz); ctx.computeVirtualSites()
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 500)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, seed)
    json.dump(dict(r0_A=r0, theta0_deg=th0, k_r=KR, k_theta=KTH, rstart_A=rstart, Na=nNa, Mg=nMg, Cl=nCl, box_nm=box,
                   particles=info["n"], n_macro=nm, pme=list(pme), thermostat=thermo, dt_fs=10, seed=seed, ndof=ndof,
                   dna="601 147 bp threaded on 1KX5 path", dna_rules=RULES, base_steps=BASE_STEPS, n_rule_excl=info["n_rule_excl"], E_before_min=e0, E_after_min=e1, build_s=time.time() - t0,
                   **(eim.cg_platform.template_platform_info() or {})),   # DNA template state, see cg_platform.py
              open("setup.json", "w"), indent=1)
    open("cv.csv", "w").write("time_ps,r_nm,theta_deg,epot_kcal,T_K\n")
    print(f"built in {time.time() - t0:.0f} s; particles {info['n']}; r_start {rstart:.0f} A; "
          f"E {e0:.0f} -> {e1:.0f} kcal/mol after minimisation", flush=True)

KB = 0.0083144626
def cvs():
    st = ctx.getState(getPositions=True, getEnergy=True)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    f = [frame(x[k * NP:(k + 1) * NP]) for k in range(2)]
    d = f[1][0] - f[0][0]; d -= box * np.round(d / box)
    th = math.degrees(math.acos(max(-1.0, min(1.0, float(f[0][3] @ f[1][3])))))
    T = 2 * st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole) / (ndof * KB)
    return np.linalg.norm(d), th, st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole), T, x[:nm]

CH, SAVE, CHK = 500, 50000, 100000
frames = list(np.load("macro.npy"))[:done // SAVE] if os.path.exists("macro.npy") and done else []
t0 = time.time(); start = done
while done < total:
    integ.step(CH); done += CH
    r, th, ep, T, xm = cvs()
    if not (math.isfinite(ep) and math.isfinite(r)):
        sys.exit(f"non-finite state at step {done}")
    with open("cv.csv", "a") as f:
        f.write(f"{done * 0.01:.1f},{r:.4f},{th:.2f},{ep:.1f},{T:.1f}\n")
    if done % SAVE == 0:
        frames.append(xm.astype(np.float32))
    if done % CHK == 0 or done >= total:
        np.save("macro_tmp.npy", np.array(frames[:done // SAVE])); os.replace("macro_tmp.npy", "macro.npy")
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done), open("progress_tmp.json", "w")); os.replace("progress_tmp.json", "progress.json")
    if done % 500000 == 0 or done >= total:
        rate = (done - start) * 1e-5 / (time.time() - t0) * 86400
        print(f"step {done} ({done * 1e-5:.1f} ns) r {r:.2f} nm theta {th:.0f} deg T {T:.0f} K  {rate:.0f} ns/day", flush=True)
print("finished", flush=True)
