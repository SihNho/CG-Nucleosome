"""Unrestrained run of a nucleosome array (one continuous DNA, N histone octamers) with explicit ions.

  python run_array.py <outdir> <array dir from build_array.py> <N> <NRL> <n Na> <n Mg> <n Cl> <box nm> <total steps> <device>
  env PME="cutoff_nm,alpha_per_nm,grid" overrides the Ewald settings (default: 3.5, 0.877483, 128 per 60 nm).

Model and settings as in run_pair2d.py (Lin & Zhang 2024 explicit-ion model, unchanged parameters): rigid body per
nucleosome = histone core + central 73 bp (authors' group file), 10 fs, 300 K, Nose-Hoover chain (1 ps). No restraints.
Outputs: obs.csv (every 10 ps: time, Epot, T, Rg of nucleosome centres, number of nucleosome pairs closer than 8 nm,
of which i,i+2), centres.f32 (every 10 ps, N x 3 nm, unwrapped), macro.f32 (every 500 ps, all DNA + histone beads),
state.chk / progress.json every 1 ns, setup.json. Resumable.

run_array2.py adds (run_array.py is otherwise unchanged):
  env START="<macro.f32>:<frame>"  start the macromolecule from that frame of an earlier run instead of the built structure
  env RG_MAX=<nm>                  stop (exit code 3, checkpoint kept) when the Rg of the nucleosome centres exceeds this
  all.f32 (every 500 ps, all particles, float32 nm: macromolecule unwrapped with its centroid at the origin, ions by
  minimum image around that centroid), system.xml, particles.csv (index, species, charge, mass).
"""
import sys, os, json, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
from scipy.spatial import cKDTree
from openabc.forcefields.rigid import createRigidBodies
import explicit_ion_model as eim

out = os.path.abspath(sys.argv[1]); arr = os.path.abspath(sys.argv[2]); N = int(sys.argv[3]); NRL = int(sys.argv[4])
nNa, nMg, nCl = (int(v) for v in sys.argv[5:8]); box = float(sys.argv[8]); total = int(sys.argv[9]); dev = sys.argv[10]
W = os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))
LREF = f"{W}/explicit_ion/lmp_ref"
PC = f"{LREF}/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
os.makedirs(out, exist_ok=True); os.chdir(out)
NP = 974; NBP = N * 147 + (N - 1) * (NRL - 147); NI = 3 * NBP - 1
G_C = np.concatenate([np.arange(a - 1, b) for a, b in
                      [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]])

for ln in open(f"{LREF}/groupsDefinition/group_rigid_innerlayer.txt"):
    s = ln.split()
    if s[:2] == ["group", "nucl1"]:
        rig1 = np.array([int(v) - 1 for v in s[3:]])
def bead(n, kind):                        # nucleotide n (1-based within its strand), kind 0 P / 1 S / 2 base -> bead index in strand
    return kind - 1 if n == 1 else 3 * n - 4 + kind
def nt_kind(b):                           # bead index in a 147-nt strand -> (nucleotide, kind)
    return (1, b + 1) if b < 2 else ((b + 4) // 3, (b + 4) % 3)
rigid, kinds = [], []
for k in range(N):
    g = []
    for r in rig1:
        if r < NP:
            g.append(k * NP + r); continue
        b = r - NP; strand = b // 440; n, kind = nt_kind(b % 440)
        off = k * NRL if strand == 0 else (N - 1 - k) * NRL
        g.append(N * NP + strand * NI + bead(off + n, kind)); kinds.append((g[-1], kind))
    rigid.append(np.array(g))

t0 = time.time()
pme = tuple(float(v) for v in os.environ["PME"].split(",")) if "PME" in os.environ else (3.5, 0.877483, round(128 * box / 60 / 8) * 8)
pme = (pme[0], pme[1], int(pme[2]))
ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
model, system, info = eim.build_system([f"{arr}/prot_{k}.pdb" for k in range(N)], f"{arr}/dna.pdb", PC, ion_types, box,
                                       rigid_groups=rigid, p_dna_wca=True, pme=pme)
nm = info["n_macro"]; assert nm == N * NP + 2 * NI, (nm, N * NP + 2 * NI)
qm = info["q"][:nm].sum()
assert abs(info["q"].sum()) < 1e-6, f"system not neutral: macromolecule {qm}, total {info['q'].sum()}"
names = info["atoms"]["name"].values
import gc, resource                       # memory only: the exclusion set (13 M pairs, ~2 GB) is not needed after the build
info.pop("excl", None); gc.collect()
print(f"build_system done, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
for i, kind in kinds:                     # the mapped DNA beads must be P / S / base as in the single-nucleosome group
    assert (names[i] == "P") == (kind == 0) and (names[i] == "S") == (kind == 1), (i, names[i], kind)

def pdb_xyz(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith("ATOM")])
macro = pdb_xyz("cg_macro.pdb") / 10.0
START = os.environ.get("START", "")
if START:
    sp, sf = START.rsplit(":", 1)
    fr = np.memmap(sp, "<f4", "r"); assert fr.size % (nm * 3) == 0 or True
    macro = np.array(fr[int(sf) * nm * 3:(int(sf) + 1) * nm * 3], dtype=np.float64).reshape(nm, 3)
    assert macro.shape == (nm, 3) and np.isfinite(macro).all()
macro += box / 2 - macro.mean(0)
ext = macro.max(0) - macro.min(0)
assert ext.max() < box - 10.0, f"macromolecule extent {ext} nm leaves less than 10 nm to its periodic image in a {box} nm box"
RG_MAX = float(os.environ.get("RG_MAX", 0))
for k in range(N):                        # every rigid DNA bead must sit on its own nucleosome
    c = macro[k * NP:(k + 1) * NP][G_C].mean(0)
    d = np.linalg.norm(macro[rigid[k][rigid[k] >= N * NP]] - c, axis=1)
    assert d.max() < 6.0, (k, d.max())
seed = 1000 * N + NRL
rng = np.random.default_rng(seed)
nside = int(math.ceil((2.0 * len(ion_types)) ** (1 / 3)))
g = (np.indices((nside,) * 3).reshape(3, -1).T + 0.5) * (box / nside)
g = g[cKDTree(macro % box, boxsize=box).query(g, distance_upper_bound=1.2)[0] > 1.2]
assert len(g) >= len(ion_types), "not enough free lattice sites for the ions"
ions = g[rng.choice(len(g), len(ion_types), replace=False)]
xyz = np.vstack([macro, ions])

# Ion equilibration: the ions start on a uniform lattice, far from the DNA. Until they have gathered around it the
# bare DNA charge is unscreened and would blow the array apart, so the macromolecule is held in place (harmonic
# position restraints, switched off afterwards) while the ions equilibrate for EQ_STEPS steps.
EQ = int(os.environ.get("EQ_STEPS", 200000))
hold = mm.CustomExternalForce("0.5*khold*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
hold.addGlobalParameter("khold", 0.0)
for p in ("x0", "y0", "z0"): hold.addPerParticleParameter(p)
for i in range(nm): hold.addParticle(i, [float(v) for v in macro[i]])
hold.setForceGroup(22); system.addForce(hold)
p_idx = np.where(names[:nm] == "P")[0]
def mg_near(xall):                        # Mg2+ within 1 nm of any phosphate
    mg = xall[nm + nNa:nm + nNa + nMg]
    return int((cKDTree(xall[p_idx] % box, boxsize=box).query(mg % box, distance_upper_bound=1.0)[0] < 1.0).sum()) if nMg else 0

createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, [list(map(int, g_)) for g_ in rigid])
integ = mm.NoseHooverIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 10 * unit.femtosecond)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeviceIndex": dev})
print(f"context created, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
ndof = sum(3 for i in range(system.getNumParticles()) if system.getParticleMass(i).value_in_unit(unit.dalton) > 0) \
    - system.getNumConstraints() - 3
CH, SAVE, CHK = 1000, 50000, 100000
done = 0
def trunc(path, nbytes):
    if os.path.exists(path):
        with open(path, "ab") as f: f.truncate(nbytes)
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); done = json.load(open("progress.json"))["steps"]
    rows = open("obs.csv").read().splitlines()
    open("obs.csv", "w").write("\n".join([rows[0]] + [l for l in rows[1:] if l.count(",") == 6 and float(l.split(",")[0]) <= done * 0.01 + 1e-6]) + "\n")
    trunc("centres.f32", (done // CH) * N * 12); trunc("macro.f32", (done // SAVE) * nm * 12)
    trunc("all.f32", (done // SAVE) * info["n"] * 12)
    print(f"resumed at step {done}", flush=True)
else:
    ctx.setPositions(xyz); ctx.computeVirtualSites()
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 500)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, seed)
    if EQ:
        ctx.setParameter("khold", 1000.0)                  # kJ/mol/nm^2
        # Optional start-up relaxation for start structures with slight overlaps (DT_RAMP="fs:steps,fs:steps,..."):
        # the same system and thermostat, only a smaller time step for the first steps; production is unchanged.
        for item in filter(None, os.environ.get("DT_RAMP", "").split(",")):
            dt_fs, nst = item.split(":")
            integ.setStepSize(float(dt_fs) * unit.femtosecond); integ.step(int(nst))
            st = ctx.getState(getEnergy=True, groups={g_ for g_ in range(32) if g_ != 22})
            print(f"relaxation {nst} steps at {dt_fs} fs: Epot {st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole):.1f} "
                  f"kcal/mol, Ekin {st.getKineticEnergy().value_in_unit(unit.kilocalorie_per_mole):.1f}", flush=True)
        integ.setStepSize(10 * unit.femtosecond)
        print(f"minimisation: Epot {e0:.1f} -> {e1:.1f} kcal/mol", flush=True)
        with open("eq.csv", "w") as f:
            f.write("time_ps,mg_within_1nm_of_P,epot_kcal\n")
            for s in range(0, EQ, 10000):
                integ.step(10000)
                st = ctx.getState(getPositions=True, getEnergy=True, groups={g_ for g_ in range(32) if g_ != 22})
                xa = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                f.write(f"{(s + 10000) * 0.01:.0f},{mg_near(xa)},{st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole):.1f}\n"); f.flush()
        ctx.setParameter("khold", 0.0)
        print(f"ion equilibration {EQ * 1e-5:.1f} ns with the macromolecule held: Mg within 1 nm of P {mg_near(xa)} of {nMg}", flush=True)
    json.dump(dict(N=N, NRL=NRL, eq_steps=EQ, bp=NBP, Na=nNa, Mg=nMg, Cl=nCl, box_nm=box, particles=info["n"], n_macro=nm, q_macro=float(qm),
                   pme=list(pme), thermostat="nh", dt_fs=10, seed=seed, ndof=ndof, array=arr, restraints="none",
                   E_before_min=e0, E_after_min=e1, build_s=time.time() - t0, start=START or "built structure",
                   start_extent_nm=[float(v) for v in ext], rg_max_nm=RG_MAX), open("setup.json", "w"), indent=1)
    if os.environ.get("SAVE_XML"):                        # very large (2.5 GB for 100k particles), so only on request
        open("system.xml", "w").write(mm.XmlSerializer.serialize(system))
    with open("particles.csv", "w") as f:
        f.write("index,species,charge_e,mass_Da\n")
        sp_ = list(names[:nm]) + ["Na"] * nNa + ["Mg"] * nMg + ["Cl"] * nCl
        for i in range(info["n"]):
            f.write(f"{i},{sp_[i]},{info['q'][i]:.4f},{system.getParticleMass(i).value_in_unit(unit.dalton):.3f}\n")
    open("obs.csv", "w").write("time_ps,epot_kcal,T_K,rg_centres_nm,pairs_lt8nm,pairs_i_i2_lt8nm,mg_within_1nm_of_P\n")
    for p in ("centres.f32", "macro.f32", "all.f32"):
        open(p, "wb").close()
    print(f"built in {time.time() - t0:.0f} s; particles {info['n']} (macromolecule {nm}, charge {qm:.0f}); "
          f"E {e0:.0f} -> {e1:.0f} kcal/mol after minimisation", flush=True)

KB = 0.0083144626
iu = np.triu_indices(N, 1)
t0 = time.time(); start = done
while done < total:
    integ.step(CH); done += CH
    st = ctx.getState(getPositions=True, getEnergy=True)
    xall = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer); x = xall[:nm]
    ep = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    T = 2 * st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole) / (ndof * KB)
    cen = np.array([x[k * NP:(k + 1) * NP][G_C].mean(0) for k in range(N)])
    if not (math.isfinite(ep) and np.isfinite(cen).all()):
        sys.exit(f"non-finite state at step {done}")
    dm = np.linalg.norm(cen[:, None] - cen[None], axis=2)
    close = dm[iu] < 8.0
    with open("obs.csv", "a") as f:
        f.write(f"{done * 0.01:.1f},{ep:.1f},{T:.1f},{np.sqrt(((cen - cen.mean(0)) ** 2).sum(1).mean()):.3f},"
                f"{int(close.sum())},{int((close & (iu[1] - iu[0] == 2)).sum())},{mg_near(xall)}\n")
    with open("centres.f32", "ab") as f: f.write(cen.astype(np.float32).tobytes())
    if done % SAVE == 0:
        with open("macro.f32", "ab") as f: f.write(x.astype(np.float32).tobytes())
        c0 = x.mean(0); xc = xall - c0; xc[nm:] -= np.round(xc[nm:] / box) * box
        with open("all.f32", "ab") as f: f.write(xc.astype(np.float32).tobytes())
    rg_now = np.sqrt(((cen - cen.mean(0)) ** 2).sum(1).mean())
    too_open = RG_MAX > 0 and rg_now > RG_MAX
    if done % CHK == 0 or done >= total or too_open:
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done), open("progress_tmp.json", "w")); os.replace("progress_tmp.json", "progress.json")
    if too_open:
        print(f"STOPPED at step {done}: Rg {rg_now:.1f} nm exceeds {RG_MAX} nm (box {box} nm)", flush=True); sys.exit(3)
    if done % 10000 == 0 and (done - start <= 50000 or done % 500000 == 0) or done >= total:
        rate = (done - start) * 1e-5 / (time.time() - t0) * 86400
        print(f"step {done} ({done * 1e-5:.2f} ns) Rg {np.sqrt(((cen - cen.mean(0)) ** 2).sum(1).mean()):.1f} nm "
              f"pairs<8nm {int(close.sum())} T {T:.0f} K  {rate:.0f} ns/day", flush=True)
print("finished", flush=True)
