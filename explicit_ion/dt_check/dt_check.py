"""dt check (#14): does the 10 fs time step change the model? The same mononucleosome at several time steps.

  python dt_check.py <out> --stage prep|run|nve --model authors|flex [options]

  prep  build, place the ions (--seed), minimise once; writes start.npz and setup.json. Every run of one model
        starts from this file, so the time step is the only difference between runs.
  run   Nose-Hoover chain (300 K, --nh-coll 1/ps, as run_array2) at --dt from <--start>/start.npz, velocities from
        --seed, no ramp and no hold unless --dt-ramp is given. Optional symmetric pull --force F (pN): -F on the
        first 2 bp, +F on the last 2 bp along z (as pull_mono --ka 0 --kxy 0). Stops with exit code 4 on a
        non-finite state (start-up failure, readout 1). Writes final.xml (positions and velocities) at the end.
  nve   no thermostat (velocity Verlet with constraints, see below) at --dt
        from <--from>/final.xml for --ns; total-energy drift per ns and per degree of freedom (readout 2).

Models (the force field is the published one in both; nothing here changes a term):
  authors  explicit_ion_model.build_system, rigid body = histone core + central 73 bp (authors' group file), cubic box
  flex     flex_model.build_flex_system (no rigid bodies, SMOG core), orthorhombic box allowed

Outputs: obs.csv every --obs-ps (time, energies, temperature per class, wrapped bp, D-T distances, z extension),
rdf.npy (P-ion pair counts per 1 ns block, Na/Mg/Cl x bins of 0.02 nm to 2 nm) with rdf_frames.npy, macro.f32 every
--frame-ps, state.chk / progress.json (resumable), setup.json, final.xml; nve: nve.csv, nve.json.
Temperature per class uses full-step velocities (velocity-Verlet type integrator) and degrees of freedom
3 x (massive particles) - constraints; a rigid body here is 4 massive particles + 6 constraints = 6 degrees of freedom
(OpenABC createRigidBodies; the rest of the body are massless virtual sites).
--thermostat langevin: LangevinMiddleIntegrator at --friction 1/ps instead of Nose-Hoover, as in every flex pull
so far (pull_mono). Per-class T then uses the velocities OpenMM reports for that integrator (a small O(dt^2) offset).
--thermostat nh2: two Nose-Hoover thermostats as in the authors' LAMMPS input (model/thermostats.py, #14 2026-12-02):
one on the histone core (authors: the rigid body; flex: the histone core residues of the group file), one on the
rest. The flex model then also writes T_core_K and T_tail_K (the two parts of T_prot_K); in the authors' model
T_rigid_K is the core + inner 73 bp, T_prot_K the tails and T_dna_K the DNA outside the rigid body.
NVE: velocity Verlet written as a CustomIntegrator (NoseHooverIntegrator without thermostats segfaults here on CUDA).
"""
import os, sys, json, time, argparse, hashlib, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_flex_v1123")); sys.path.insert(0, os.path.join(HERE, "..", "model"))
import numpy as np, openmm as mm, openmm.unit as unit
from scipy.spatial import cKDTree
import flex_model as fm, inputs, nucl_geom as ng
import explicit_ion_model as eim
import thermostats

PN = 0.60221                     # kJ/mol/nm per pN
KB = 0.0083144626                # kJ/mol/K
NPH = 974
G_C = np.concatenate([np.arange(a - 1, b) for a, b in            # histone fold cores (as run_array2)
                      [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]])
RDF_BINS = np.linspace(0.0, 2.0, 101)

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--stage", required=True, choices=["prep", "run", "nve"])
ap.add_argument("--model", required=True, choices=["authors", "flex"])
ap.add_argument("--start", default="", help="prep directory (run stage)")
ap.add_argument("--from", dest="src", default="", help="run directory with final.xml (nve stage)")
ap.add_argument("--array", required=True, help="atomistic array dir (dna.pdb, prot_<k>.pdb)")
ap.add_argument("--k", type=int, default=5); ap.add_argument("--nrl", type=int, default=167)
ap.add_argument("--flank", type=int, default=20)
ap.add_argument("--template", default="", help="flex: superset CG template; empty = x3dna. authors: always x3dna")
ap.add_argument("--template-base-steps", default="openabc", choices=("openabc", "authors"))
ap.add_argument("--pair-coeff", required=True)
ap.add_argument("--rigid-file", required=True, help="authors' group_rigid_innerlayer.txt (rigid body; tails)")
ap.add_argument("--scales", default="1,1,1", help="flex: native contact scales")
ap.add_argument("--dna-rules", default="lammps", choices=("openabc", "lammps"))
ap.add_argument("--base-steps", default="openabc", choices=("openabc", "authors"))
ap.add_argument("--na", type=float, default=150.0); ap.add_argument("--mg", type=float, default=2.0)
ap.add_argument("--box", default="60", help="nm; one value = cube (authors needs a cube), or x,y,z (flex)")
ap.add_argument("--dt", type=float, default=10.0, help="fs")
ap.add_argument("--ns", type=float, default=20.0)
ap.add_argument("--force", type=float, default=0.0, help="symmetric pull (pN), run stage")
ap.add_argument("--nh-coll", type=float, default=1.0, help="Nose-Hoover collision frequency (1/ps)")
ap.add_argument("--thermostat", default="nh", choices=("nh", "nh2", "langevin"),
                help="run stage: nh one Nose-Hoover over all, nh2 histone core + rest, langevin")
ap.add_argument("--friction", type=float, default=0.1, help="Langevin friction (1/ps), --thermostat langevin")
ap.add_argument("--dt-ramp", default="", help='optional start-up "fs:steps,fs:steps" (as run_array2 DT_RAMP)')
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--platform", default="CUDA"); ap.add_argument("--device", default="0")
ap.add_argument("--precision", default="mixed")
ap.add_argument("--obs-ps", type=float, default=10.0); ap.add_argument("--frame-ps", type=float, default=100.0)
ap.add_argument("--chk-ps", type=float, default=1000.0)
a = ap.parse_args()

out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
array_dir = os.path.abspath(a.array); tmpl = os.path.abspath(a.template) if a.template else ""
pc = os.path.abspath(a.pair_coeff); rf = os.path.abspath(a.rigid_file)
start_dir = os.path.abspath(a.start) if a.start else ""; src_dir = os.path.abspath(a.src) if a.src else ""
os.chdir(out)
box = np.array([float(v) for v in a.box.split(",")]); box = np.repeat(box, 3) if box.size == 1 else box
assert box.size == 3
if a.model == "authors":
    assert np.all(box == box[0]), "authors model: explicit_ion_model.build_system takes a cubic box only"
    assert not a.template, "authors model: DNA from x3dna (explicit_ion_model.build_system)"


def rigid_group(nbp):
    """Authors' nucl1 group (core + central 73 bp) mapped onto this mononucleosome (flank bp on both sides)."""
    for ln in open(rf):
        s = ln.split()
        if s[:2] == ["group", "nucl1"]:
            rig1 = np.array([int(v) - 1 for v in s[3:]])
    ni = 3 * nbp - 1                                         # beads per strand (5' end without P)
    bead = lambda n, kind: kind - 1 if n == 1 else 3 * n - 4 + kind
    nt_kind = lambda b: (1, b + 1) if b < 2 else ((b + 4) // 3, (b + 4) % 3)
    g = []
    for r in rig1:
        if r < NPH:
            g.append(int(r)); continue
        b = r - NPH; strand = b // 440; n, kind = nt_kind(b % 440)
        g.append(NPH + strand * ni + bead(a.flank + n, kind))
    return np.array(g)


def build():
    prot, nbp = inputs.mono_from_array(array_dir, a.k, a.flank, a.nrl, "mono_dna.pdb")
    qm = fm.macro_charge([prot], ["mono_dna.pdb"])
    nNa, nMg, nCl = fm.ion_numbers(box, a.na, a.mg, qm)
    ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
    if a.model == "flex":
        spec = (dict(aa="mono_dna.pdb", template=tmpl, template_base_steps=a.template_base_steps) if tmpl
                else "mono_dna.pdb")
        model, system, info = fm.build_flex_system([prot], [spec], pc, ion_types, box, rigid_group_file=rf,
                                                   native_scales=tuple(float(v) for v in a.scales.split(",")),
                                                   prefix="cg", dna_rules=a.dna_rules, base_steps=a.base_steps)
        rigid = []
    else:
        rigid = [rigid_group(nbp)]
        grid = int(round(128 * box[0] / 60 / 8) * 8)
        model, system, info = eim.build_system([prot], "mono_dna.pdb", pc, ion_types, float(box[0]),
                                               rigid_groups=rigid, p_dna_wca=True, pme=(3.5, 0.877483, grid),
                                               workdir_prefix="cg", dna_rules=a.dna_rules, base_steps=a.base_steps)
        info["pme_grid"] = [grid] * 3; info["tail"] = fm.tail_mask(rf)
        names = info["atoms"]["name"].values
        for i in rigid[0][rigid[0] >= NPH]:
            assert names[i] in ("P", "S", "A", "T", "G", "C"), (i, names[i])
    info.pop("excl", None)
    assert abs(info["q"].sum()) < 1e-6
    info.update(nbp=nbp, prot=prot, Na=nNa, Mg=nMg, Cl=nCl, q_macro=float(qm))
    return model, system, info, rigid


def platform_props():
    p = {"Precision": a.precision} if a.platform in ("CUDA", "OpenCL") else {}
    if a.platform in ("CUDA", "OpenCL"):
        p["DeviceIndex"] = a.device
    return mm.Platform.getPlatformByName(a.platform), p


def classes(system, info, rigid):
    """Massive particles per class and their degrees of freedom (3 per massive particle minus constraints)."""
    n = system.getNumParticles(); lt = info["ltype"]
    mass = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)])
    in_rigid = np.zeros(n, bool)
    for g in rigid:
        in_rigid[g] = True
    sel = {"ion": lt >= 35, "rigid": in_rigid, "prot": (lt >= 15) & (lt <= 34) & ~in_rigid,
           "dna": (lt >= 1) & (lt <= 14) & ~in_rigid}
    cls_of = np.full(n, "", object)
    for c, m in sel.items():
        cls_of[m] = c
    ncon = {c: 0 for c in sel}
    for i in range(system.getNumConstraints()):
        p1, p2, _ = system.getConstraintParameters(i)
        assert cls_of[p1] == cls_of[p2], (p1, p2)
        ncon[cls_of[p1]] += 1
    out = {}
    for c, m in sel.items():
        idx = np.where(m & (mass > 0))[0]
        if len(idx):
            out[c] = dict(idx=idx, dof=3 * len(idx) - ncon[c], mass=mass[idx])
    cmm = any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())
    dof_all = sum(v["dof"] for v in out.values()) - (3 if cmm else 0)
    sub = {}
    if not rigid:                                    # flex: protein split into histone core and tails (reported only)
        tail = np.zeros(n, bool); tail[:NPH] = info["tail"]
        assert ncon["prot"] == 0, "flex: constraints inside the protein would have to be split between core and tail"
        for c, m in (("core", sel["prot"] & ~tail), ("tail", sel["prot"] & tail)):
            i = np.where(m & (mass > 0))[0]
            sub[c] = dict(idx=i, dof=3 * len(i), mass=mass[i])
    return out, dof_all, cmm, sub


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


t0 = time.time()
model, system, info, rigid = build()
nm, n = info["n_macro"], info["n"]
idx = ng.NuclIndex(info["atoms"], info["tail"])
common = dict(vars(a), particles=n, n_macro=nm, nbp=info["nbp"], Na=info["Na"], Mg=info["Mg"], Cl=info["Cl"],
              q_macro=info["q_macro"], box_nm=box.tolist(), pme_grid=info["pme_grid"], n_rigid_bodies=len(rigid),
              n_rigid_particles=int(sum(len(g) for g in rigid)), dna_rules_applied=info.get("dna_rules"),
              n_native=int(len(info.get("native_pairs", []))), commit=os.environ.get("CG_COMMIT", ""),
              image=os.environ.get("CG_IMAGE", ""), host=os.environ.get("CG_HOST", ""),
              **{k: v for k, v in info.items() if k.startswith("base_steps_")})
plat, props = platform_props()

# ---------------------------------------------------------------- prep
if a.stage == "prep":
    macro = model.atoms[["x", "y", "z"]].to_numpy(float) / 10.0
    macro = inputs.orient_along_z(macro, idx.end1, idx.end2, box / 2)
    ext = macro.max(0) - macro.min(0)
    assert np.all(ext < box - 10.0), f"macromolecule extent {ext} nm leaves < 10 nm to its image in box {box}"
    if rigid:
        c = macro[:NPH][G_C].mean(0); d = np.linalg.norm(macro[rigid[0][rigid[0] >= NPH]] - c, axis=1)
        assert d.max() < 6.0, d.max()
    ions = inputs.place_ions(macro, info["ltype"][nm:], box, a.seed)
    xyz = np.vstack([macro, ions])
    if rigid:
        from openabc.forcefields.rigid import createRigidBodies
        createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, [list(map(int, g)) for g in rigid])
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, props)
    ctx.setPositions(xyz)
    if rigid:
        ctx.computeVirtualSites()
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 1000)
    st = ctx.getState(getEnergy=True, getPositions=True)
    e1 = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert np.isfinite(x).all() and math.isfinite(e1)
    np.savez("start.npz", x=x, box=box)
    json.dump(dict(common, E_before_min=e0, E_after_min=e1, start_sha=sha("start.npz"), build_s=time.time() - t0),
              open("setup.json", "w"), indent=1)
    print(f"prep: particles {n} (macro {nm}; Na {info['Na']}, Mg {info['Mg']}, Cl {info['Cl']}); rigid bodies "
          f"{len(rigid)}; E {e0:.0f} -> {e1:.0f} kcal/mol", flush=True)
    print("finished", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- run / nve: same system, then the integrator
if a.stage == "run":
    S = np.load(os.path.join(start_dir, "start.npz")); x_start = S["x"]
    prep = json.load(open(os.path.join(start_dir, "setup.json")))
    for key in ("model", "particles", "n_macro", "Na", "Mg", "Cl", "box_nm", "dna_rules", "base_steps", "k", "flank"):
        assert prep[key] == common[key], (key, prep[key], common[key])
    assert x_start.shape == (n, 3)
    pos0 = x_start
else:
    prev = json.load(open(os.path.join(src_dir, "setup.json")))
    for key in ("model", "particles", "n_macro", "box_nm", "dna_rules", "base_steps"):
        assert prev[key] == common[key], (key, prev[key], common[key])
    common["force"] = float(prev.get("force", 0.0))                 # the pull (if any) stays as in the source run
    state0 = mm.XmlSerializer.deserialize(open(os.path.join(src_dir, "final.xml")).read())
    pos0 = state0.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
if rigid:
    from openabc.forcefields.rigid import createRigidBodies
    createRigidBodies(system, [mm.Vec3(*p) for p in pos0] * unit.nanometer, [list(map(int, g)) for g in rigid])
pull = mm.CustomCentroidBondForce(2, "-fz*(z2-z1)")
pull.addGlobalParameter("fz", 0.0)
pull.addGroup([int(i) for i in idx.end1]); pull.addGroup([int(i) for i in idx.end2]); pull.addBond([0, 1], [])
pull.setUsesPeriodicBoundaryConditions(False); pull.setForceGroup(20); system.addForce(pull)
CL, DOF, CMM, SUB = classes(system, info, rigid)
TCL = dict(CL, **SUB)                               # every temperature column: classes, then flex core / tail

if a.stage == "run" and a.thermostat == "langevin":
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, a.friction / unit.picosecond, a.dt * unit.femtosecond)
    integ.setRandomNumberSeed(a.seed)
elif a.stage == "run" and a.thermostat == "nh2":
    core = rigid[0] if rigid else np.where(~np.asarray(info["tail"], bool))[0]
    integ, core_idx, rest_idx = thermostats.two_nose_hoover(system, core, a.dt, 300.0, a.nh_coll)
elif a.stage == "run":
    integ = mm.NoseHooverIntegrator(300 * unit.kelvin, a.nh_coll / unit.picosecond, a.dt * unit.femtosecond)
else:
    # NVE: velocity Verlet with RATTLE-type constraint corrections (OpenMM CustomIntegrator documentation pattern).
    # mm.NoseHooverIntegrator(dt) without thermostats segfaults at Context creation for this system on CUDA (OpenMM
    # 8.x, 2026-12-01), so it is written out. Massless (virtual-site) particles get no kick (invm = 0).
    integ = mm.CustomIntegrator(a.dt * 1e-3)
    integ.addPerDofVariable("x1", 0.0); integ.addPerDofVariable("invm", 0.0)
    integ.addUpdateContextState()
    integ.addComputePerDof("v", "v + 0.5*dt*f*invm")
    integ.addComputePerDof("x", "x + dt*v")
    integ.addComputePerDof("x1", "x")
    integ.addConstrainPositions()
    integ.addComputePerDof("v", "v + 0.5*dt*f*invm + (x - x1)/dt")
    integ.addConstrainVelocities()
ctx = mm.Context(system, integ, plat, props)
ctx.setParameter("fz", common["force"] * PN)
NH_DOF = thermostats.thermostat_dof(integ) if a.stage == "run" and a.thermostat != "langevin" else []
if a.stage == "run" and a.thermostat == "nh2":       # OpenMM's count per thermostat against the count used for T here
    want = CL["rigid"]["dof"] if rigid else SUB["core"]["dof"]
    assert CMM or (NH_DOF[0] == want and sum(NH_DOF) == DOF), (NH_DOF, want, DOF)   # no CM remover in these models
if a.stage == "nve":                       # 1/m set from the host (1/m inside the kernel fails to compile on CUDA mixed)
    _m = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    integ.setPerDofVariableByName("invm", [mm.Vec3(*([1.0 / v] * 3)) if v > 0 else mm.Vec3(0, 0, 0) for v in _m])

dt_ps = a.dt * 1e-3
obs_n = int(round(a.obs_ps / dt_ps)); frame_n = int(round(a.frame_ps / dt_ps)); chk_n = int(round(a.chk_ps / dt_ps))
assert abs(obs_n * dt_ps - a.obs_ps) < 1e-9 and frame_n % obs_n == 0 and chk_n % obs_n == 0
total = int(round(a.ns * 1000 / dt_ps))
lt = info["ltype"]
p_idx = np.where(lt[:nm] == 1)[0]
ion_sets = [np.where(lt == t)[0] for t in (35, 36, 37)]


def observe(st, x, v):
    ep = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    ek = st.getKineticEnergy().value_in_unit(unit.kilocalorie_per_mole)
    T = {c: float((d["mass"][:, None] * v[d["idx"]] ** 2).sum() / (d["dof"] * KB)) for c, d in TCL.items()}
    T_all = 2 * ek * 4.184 / (DOF * KB)
    xm = x[:nm]
    b = idx.bound_bp(xm); nb, nw, fb, lb = ng.wrapped_summary(b)
    d1, d2 = idx.dimer_distances(xm)
    ez = float(xm[idx.end2, 2].mean() - xm[idx.end1, 2].mean())
    return ep, ek, T_all, T, nb, nw, fb, lb, d1, d2, ez


def rdf_counts(x):
    tree = cKDTree(x[p_idx] % box, boxsize=box)
    out = np.zeros((3, len(RDF_BINS) - 1))
    for k, s in enumerate(ion_sets):
        if len(s):
            d, _ = tree.query(x[s] % box, k=8, distance_upper_bound=RDF_BINS[-1])
            out[k] = np.histogram(d[np.isfinite(d)], RDF_BINS)[0]
    return out


def finite(st, x):
    return math.isfinite(st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)) and np.isfinite(x).all()


# ---------------------------------------------------------------- nve
if a.stage == "nve":
    ctx.setPositions(pos0)
    ctx.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors())
    ctx.setVelocities(state0.getVelocities())
    if rigid:
        ctx.computeVirtualSites()
    ctx.applyVelocityConstraints(1e-5)
    rows = []
    with open("nve.csv", "w") as g:
        g.write("time_ps,epot_kcal,ekin_kcal,etot_kcal,T_all_K\n")
        done = 0
        while True:
            st = ctx.getState(getEnergy=True, getPositions=True)
            x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            if not finite(st, x):
                print(f"NON-FINITE state at {done * dt_ps:.1f} ps", flush=True); sys.exit(4)
            ep = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            ek = st.getKineticEnergy().value_in_unit(unit.kilocalorie_per_mole)
            rows.append((done * dt_ps, ep, ek, ep + ek))
            g.write(f"{done * dt_ps:.2f},{ep:.3f},{ek:.3f},{ep + ek:.3f},{2 * ek * 4.184 / (DOF * KB):.2f}\n")
            if done >= total:
                break
            integ.step(obs_n); done += obs_n
    R = np.array(rows); t_ns = R[:, 0] * 1e-3
    slope = float(np.polyfit(t_ns, R[:, 3], 1)[0])
    kT = KB * 300 / 4.184
    res = dict(common, source=src_dir, source_sha=sha(os.path.join(src_dir, "final.xml")), dof=DOF, cm_remover=CMM,
               constraint_tol=integ.getConstraintTolerance(), drift_kcal_per_ns=slope,
               drift_kT_per_ns_per_dof=slope / kT / DOF, etot_sd_kcal=float(R[:, 3].std()),
               etot_range_kcal=float(R[:, 3].max() - R[:, 3].min()), T_mean_K=float(2 * R[:, 2].mean() * 4.184 / (DOF * KB)),
               wall_s=time.time() - t0)
    json.dump(res, open("nve.json", "w"), indent=1); json.dump(res, open("setup.json", "w"), indent=1)
    print(f"NVE dt {a.dt} fs, {a.ns} ns: drift {slope:+.3f} kcal/mol/ns = {slope / kT / DOF:+.2e} kT/ns/dof "
          f"(dof {DOF}); Etot sd {R[:, 3].std():.2f} kcal/mol", flush=True)
    print("finished", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- run
done = 0
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); prog = json.load(open("progress.json"))
    done = prog["steps"]
    lines = open("obs.csv").read().splitlines()[:prog["rows"] + 1]; open("obs.csv", "w").write("\n".join(lines) + "\n")
    with open("macro.f32", "r+b") as g: g.truncate(prog["frames"] * nm * 12)
    rdf = np.load("rdf.npy"); rdf_frames = np.load("rdf_frames.npy")
    print(f"resumed at step {done}", flush=True)
else:
    ctx.setPositions(pos0)
    if rigid:
        ctx.computeVirtualSites()
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, a.seed)
    ramp = []
    for item in filter(None, a.dt_ramp.split(",")):
        dfs, nst = item.split(":"); integ.setStepSize(float(dfs) * unit.femtosecond); integ.step(int(nst))
        ramp.append([float(dfs), int(nst)])
    integ.setStepSize(a.dt * unit.femtosecond)
    json.dump(dict(common, start_dir=start_dir, start_sha=sha(os.path.join(start_dir, "start.npz")),
                   integrator={"langevin": "LangevinMiddleIntegrator", "nh": "NoseHooverIntegrator (chain)",
                               "nh2": "NoseHooverIntegrator (two chains: histone core, rest)"}[a.thermostat],
                   nh_dof=NH_DOF, dof_by_subclass={c: d["dof"] for c, d in SUB.items()},
                   nh_coll_per_ps=a.nh_coll, ramp=ramp,
                   constraint_tol=integ.getConstraintTolerance(), dof_all=DOF, cm_remover=CMM,
                   dof_by_class={c: d["dof"] for c, d in CL.items()},
                   n_by_class={c: int(len(d["idx"])) for c, d in CL.items()}, build_s=time.time() - t0),
              open("setup.json", "w"), indent=1)
    open("obs.csv", "w").write("time_ps,epot_kcal,ekin_kcal,T_all_K," + ",".join(f"T_{c}_K" for c in TCL)
                               + ",n_bound,n_wrapped,first_wrapped,last_wrapped,d_D1_T_nm,d_D2_T_nm,ext_z_nm\n")
    open("macro.f32", "wb").close()
    rdf = np.zeros((0, 3, len(RDF_BINS) - 1)); rdf_frames = np.zeros(0, int)
    print(f"run: model {a.model}, dt {a.dt} fs, force {a.force} pN, particles {n}, dof {DOF} "
          + " ".join(f"{c} {d['dof']}" for c, d in CL.items()), flush=True)

rows = sum(1 for _ in open("obs.csv")) - 1
frames = os.path.getsize("macro.f32") // (nm * 12)
blk_n = int(round(1000 / dt_ps))                                     # rdf block = 1 ns
tstart, sstart = time.time(), done
while done < total:
    integ.step(obs_n); done += obs_n
    st = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True)
    xa = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if not finite(st, xa):
        print(f"NON-FINITE state at {done * dt_ps:.1f} ps (dt {a.dt} fs)", flush=True)
        json.dump(dict(steps=done, nonfinite_ps=done * dt_ps), open("blowup.json", "w")); sys.exit(4)
    va = st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    ep, ek, T_all, T, nb, nw, fb, lb, d1, d2, ez = observe(st, xa, va)
    with open("obs.csv", "a") as g:
        g.write(f"{done * dt_ps:.2f},{ep:.2f},{ek:.2f},{T_all:.2f}," + ",".join(f"{T[c]:.2f}" for c in TCL)
                + f",{nb},{nw},{fb},{lb},{d1:.3f},{d2:.3f},{ez:.3f}\n")
    rows += 1
    b = (done - 1) // blk_n
    while rdf.shape[0] <= b:
        rdf = np.concatenate([rdf, np.zeros((1,) + rdf.shape[1:])]); rdf_frames = np.append(rdf_frames, 0)
    rdf[b] += rdf_counts(xa); rdf_frames[b] += 1
    if done % frame_n == 0:
        with open("macro.f32", "ab") as g: g.write(xa[:nm].astype(np.float32).tobytes())
        frames += 1
    if done % chk_n == 0 or done >= total:
        np.save("rdf.npy", rdf); np.save("rdf_frames.npy", rdf_frames)
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done, rows=rows, frames=frames), open("progress_tmp.json", "w"))
        os.replace("progress_tmp.json", "progress.json")
        rate = (done - sstart) * a.dt * 1e-6 / (time.time() - tstart) * 86400
        print(f"{done * dt_ps / 1000:.2f} ns  T {T_all:.1f} K (" + " ".join(f"{c} {T[c]:.1f}" for c in TCL)
              + f")  wrapped {nw} bp [{fb},{lb}]  ext_z {ez:.1f} nm  {rate:.0f} ns/day", flush=True)
st = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True, getParameters=True)
open("final.xml", "w").write(mm.XmlSerializer.serialize(st))
print("finished", flush=True)
