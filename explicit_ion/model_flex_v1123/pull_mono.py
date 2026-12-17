"""Pull a flexible-core mononucleosome (explicit ions, no rigid bodies, no added histone-DNA attraction).

  python pull_mono.py <outdir> --mode clamp|ramp|velocity|free [options]

DNA end 1 (first 2 bp) is held by a stiff 3D spring at a fixed anchor; end 2 (last 2 bp) feels a weak transverse
spring to the anchor's z-axis and, along z:
  clamp    : constant force F                      (E = -F (z2 - z1))
  ramp     : F(t) = F0 + rate * t                  (like the MT force ramp, but much faster)
  velocity : spring k_v to a point moving at v     (E = k_v/2 ((z2 - z1) - L(t))^2, L(t) = L0 + v t)
  free     : no force (zero-force stability test)
The molecule is first rotated so that end1 -> end2 points along +z, in an elongated box.
Resumable: rerun the same command and it continues from state.chk.

Outputs in <outdir>:
  obs.csv   time_ps, F_set_pN, F_meas_pN (velocity mode: spring force), ext_z_nm, d_ee_nm,
            n_bound (bp with a site within 1 nm of a core CA), n_wrapped / first_wrapped / last_wrapped (span between
            outermost supported contacts, nucl_geom.wrapped_summary; analyze_pull recomputes it from bound.u8), d_D1_T_nm, d_D2_T_nm (H2A-H2B dimer to H3-H4 tetramer centroid), epot_kcal
  bound.u8  per-bp raw 1 nm contact flags (n_bp bytes per obs row)
  macro.f32 macromolecule coordinates every --frame-every steps (float32, n_macro x 3 per frame, nm)
  setup.json, state.chk, progress.json, cg_macro.pdb

Array runs (flex core, several nucleosomes): --k K --k-last K2 (> K) builds nucleosomes K..K2 of the --array model on one duplex with
--flank bp outside the end nucleosomes (each octamer with its own SMOG terms and native pairs, tail mask per octamer).
Then obs.csv has per-nucleosome columns instead of the mono ones:
  time_ps, seg, F_set_pN, ext_z_nm, span_z_nm (macromolecule z extent), d_ee_nm,
  per nucleosome j: nb_j, nw_j, fw_j, lw_j (as n_bound / n_wrapped / first / last, contacts with octamer j only),
  dT1_j, dT2_j; centre distances d<i>_<i+1> and d<i>_<i+2> (core CA centroids); epot_kcal
  bound.u8 holds n_oct x n_bp bytes per row (octamer-major); native_pairs.csv lists the native contacts.
--segments "F1:ns1,F2:ns2,..." runs a clamp force schedule in one trajectory (total length = sum, --ns ignored);
rows carry the force and segment that produced them. --lz-margin M stops when span_z > box_z - M.
--halt-ns T (run control) checkpoints and exits at T ns; rerun with a larger T or 0 to continue the same trajectory.
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import flex_model as fm, inputs, nucl_geom as ng

PN = 0.60221                     # kJ/mol/nm per pN

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--mode", default="free", choices=["clamp", "ramp", "velocity", "free"])
ap.add_argument("--force", type=float, default=0.0, help="clamp force or ramp start F0 (pN)")
ap.add_argument("--rate", type=float, default=0.0, help="ramp rate (pN/ns)")
ap.add_argument("--v", type=float, default=0.5, help="pulling speed (nm/ns), velocity mode")
ap.add_argument("--kv", type=float, default=10.0, help="pulling spring (pN/nm), velocity mode")
ap.add_argument("--kxy", type=float, default=0.5, help="transverse spring on end 2 (pN/nm)")
ap.add_argument("--ka", type=float, default=200.0, help="anchor spring on end 1 (pN/nm)")
ap.add_argument("--ns", type=float, default=10.0, help="total length (ns)")
ap.add_argument("--max-ext", type=float, default=0.0, help="stop when ext_z exceeds this (nm); 0 = 0.95 x contour")
ap.add_argument("--array", default="", help="atomistic array dir from build_array.py (dna.pdb, prot_<k>.pdb)")
ap.add_argument("--bare", type=int, default=0, help="bare DNA of this many bp (from --template) instead of a nucleosome")
ap.add_argument("--bare-start", type=int, default=0, help="first template bp of the bare DNA")
ap.add_argument("--springs-free", action="store_true", help="keep anchor/transverse springs in free mode")
ap.add_argument("--k", type=int, default=5, help="nucleosome index in the array")
ap.add_argument("--k-last", type=int, default=None, help="array run: last nucleosome index (inclusive); default = --k")
ap.add_argument("--segments", default="", help='clamp force schedule "F1:ns1,F2:ns2,..." (pN:ns); length = sum')
ap.add_argument("--lz-margin", type=float, default=0.0, help="stop when the macromolecule z extent > box_z - this (nm)")
ap.add_argument("--note", default="", help="free text stored in setup.json (e.g. exploratory / provisional)")
ap.add_argument("--halt-ns", type=float, default=0.0,
                help="run control: checkpoint and exit once t >= this (ns), e.g. for a health check between segments; "
                     "rerun with a larger value (or 0) to continue; not part of the resume check")
ap.add_argument("--nrl", type=int, default=167)
ap.add_argument("--flank", type=int, default=20)
ap.add_argument("--template", default="", help="superset CG template (cg_dna_template.pdb); empty = x3dna")
ap.add_argument("--pair-coeff", required=True)
ap.add_argument("--rigid-file", default="", help="authors' group_rigid_innerlayer.txt (defines tails); empty = OpenABC tails")
ap.add_argument("--scales", default="1,1,1", help="native contact scales s_intra,s_dt,s_dd")
ap.add_argument("--na", type=float, default=150.0); ap.add_argument("--mg", type=float, default=2.0)
ap.add_argument("--box", default="30,30,80", help="box edges nm (x,y,z)")
ap.add_argument("--platform", default="CUDA"); ap.add_argument("--device", default="0")
ap.add_argument("--precision", default="mixed")
ap.add_argument("--dt", type=float, default=10.0, help="fs"); ap.add_argument("--friction", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--dna-rules", default="openabc", choices=("openabc", "lammps"),
                help="DNA base-pair / cross-stacking rules (flex_model.build_flex_system)")
ap.add_argument("--base-steps", default="openabc", choices=("openabc", "authors"),
                help="base-step table of the DNA template (model/base_steps.py)")
ap.add_argument("--template-base-steps", default="openabc", choices=("openabc", "authors"),
                help="table that built --template (the array cg_dna_template.pdb: openabc); must equal --base-steps")
ap.add_argument("--dyad-bond-k", type=float, default=0.0,
                help="springs between the DNA around each dyad and H3/H4 core CA (kJ/mol/nm^2); 0 = off, the model as before")
ap.add_argument("--dyad-bond-bp", type=int, default=5, help="with --dyad-bond-k: bp on each side of the dyad")
ap.add_argument("--dyad-bond-cut", type=float, default=1.2, help="with --dyad-bond-k: sugar - CA distance in the built model (nm)")
ap.add_argument("--duty", type=float, default=1.0,
                help="GPU duty cycle (0-1]: after each chunk sleep so that compute time / wall time ~ duty "
                     "(leaves the GPU free for other work on a shared PC)")
ap.add_argument("--obs-every", type=int, default=1000); ap.add_argument("--frame-every", type=int, default=10000)
ap.add_argument("--chk-every", type=int, default=100000)
ap.add_argument("--fd-check", type=int, default=0,
                help="after minimisation: finite-difference force check on this many particles per class "
                     "(Reference platform, double precision, pulling force on at 10 pN), then exit")
a = ap.parse_args()

out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
array_dir = os.path.abspath(a.array) if a.array else ""; tmpl = os.path.abspath(a.template) if a.template else ""
pc = os.path.abspath(a.pair_coeff); rf = os.path.abspath(a.rigid_file) if a.rigid_file else None
os.chdir(out)
box = np.array([float(v) for v in a.box.split(",")])
scales = tuple(float(v) for v in a.scales.split(","))
k_last = a.k if a.k_last is None else a.k_last
assert k_last >= a.k, (a.k, k_last)
n_oct = 0 if a.bare else k_last - a.k + 1
segs = [(float(f), float(t)) for f, t in (s.split(":") for s in a.segments.split(","))] if a.segments else []
if segs:
    assert a.mode == "clamp", "--segments needs --mode clamp"
    a.ns = sum(t for _, t in segs)
seg_end = np.cumsum([t for _, t in segs])
if os.path.exists("setup.json") and os.path.exists("state.chk"):   # resume: the schedule and the system must not change
    s0 = json.load(open("setup.json"))
    for key, off in (("dyad_bond_k", 0.0), ("dyad_bond_bp", 5), ("dyad_bond_cut", 1.2)):   # absent in older runs = off
        assert s0.get(key, off) == getattr(a, key), f"resume with a different {key}: {s0.get(key, off)!r} -> {getattr(a, key)!r}"
    for key in ("segments", "k", "k_last", "box", "seed", "na", "mg", "base_steps", "template", "template_base_steps",
                "dna_rules", "nrl", "flank", "dt", "pair_coeff", "rigid_file", "array"):
        v = getattr(a, key)
        if key in s0:
            assert s0[key] == v, f"resume with a different {key}: {s0[key]!r} -> {v!r}"

t0 = time.time()
if a.bare:
    assert tmpl, "--bare needs --template"
    inputs.bare_dna_cg(tmpl, a.bare, "bare_dna_cg.pdb", start=a.bare_start)
    prots, spec, nbp = [], dict(cg="bare_dna_cg.pdb", template=tmpl, template_base_steps=a.template_base_steps), a.bare
    qm = fm.macro_charge([], ["bare_dna_cg.pdb"])
else:
    dna_pdb = "mono_dna.pdb" if n_oct == 1 else "array_dna.pdb"
    prots, nbp = inputs.array_from_array(array_dir, a.k, k_last, a.flank, a.nrl, dna_pdb)
    spec = dict(aa=dna_pdb, template=tmpl, template_base_steps=a.template_base_steps) if tmpl else dna_pdb
    qm = fm.macro_charge(prots, [dna_pdb])
nNa, nMg, nCl = fm.ion_numbers(box, a.na, a.mg, qm)
ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
model, system, info = fm.build_flex_system(prots, [spec], pc, ion_types, box, rigid_group_file=rf,
                                           native_scales=scales, prefix="cg", dna_rules=a.dna_rules,
                                           base_steps=a.base_steps)
nm = info["n_macro"]
assert abs(info["q"].sum()) < 1e-6
arr = n_oct > 1
idx = ng.ArrayIndex(info["atoms"], info["tail"], n_oct, a.nrl, a.flank) if arr else ng.NuclIndex(info["atoms"], info["tail"])
row_bytes = nbp * (n_oct if arr else 1)
contour = 0.34 * nbp

# ---- pulling force ----
kj = lambda pn_per_nm: pn_per_nm * PN       # pN/nm -> kJ/mol/nm^2
f = mm.CustomCentroidBondForce(2, "0.5*ka*((x1-ax)^2+(y1-ay)^2+(z1-az)^2) + 0.5*kxy*((x2-ax)^2+(y2-ay)^2)"
                                  " - fz*(z2-z1) + 0.5*kv*((z2-z1)-L)^2")
free = a.mode == "free" and not a.springs_free
for p, v in (("ka", 0.0 if free else kj(a.ka)), ("kxy", 0.0 if free else kj(a.kxy)), ("ax", 0.0), ("ay", 0.0), ("az", 0.0), ("fz", 0.0),
             ("kv", 0.0), ("L", 0.0)):
    f.addGlobalParameter(p, v)
f.addGroup([int(i) for i in idx.end1]); f.addGroup([int(i) for i in idx.end2]); f.addBond([0, 1], [])
f.setUsesPeriodicBoundaryConditions(False); f.setForceGroup(20)
system.addForce(f)

bonds = None
if a.dyad_bond_k > 0:
    assert n_oct > 0, "--dyad-bond-k needs a nucleosome"
    fb_, bonds = fm.dyad_bond_force(idx, idx.dyad_bp if arr else [a.flank + 147 // 2],
                                    model.atoms[["x", "y", "z"]].to_numpy(float) / 10.0,
                                    a.dyad_bond_bp, a.dyad_bond_cut, a.dyad_bond_k)
    at = info["atoms"]
    assert set(at.loc[bonds["dna_site"], "name"]) == {"S"} and set(at.loc[bonds["ca"], "name"]) == {"CA"}
    assert sorted(set(bonds["oct"])) == list(range(n_oct)), "an octamer without dyad springs"
    system.addForce(fb_)

macro = inputs.orient_along_z(np.load("start_macro.npy") if os.path.exists("start_macro.npy")
                              else model.atoms[["x", "y", "z"]].to_numpy(float) / 10.0,
                              idx.end1, idx.end2, np.array([box[0] / 2, box[1] / 2, 0.0]))
# put end 1 a few nm above the bottom so the chain can extend along +z inside the box
macro[:, 2] += 3.0 - macro[:, 2].min()
x1 = macro[idx.end1].mean(0)
integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, a.friction / unit.picosecond, a.dt * unit.femtosecond)
integ.setRandomNumberSeed(a.seed)
props = {"Precision": a.precision} if a.platform in ("CUDA", "OpenCL") else {}
if a.platform in ("CUDA", "OpenCL"):
    props["DeviceIndex"] = a.device
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(a.platform), props)
for p, v in (("ax", x1[0]), ("ay", x1[1]), ("az", x1[2])):
    ctx.setParameter(p, float(v))

if arr:
    J = range(n_oct)
    obs_cols = (["time_ps", "seg", "F_set_pN", "ext_z_nm", "span_z_nm", "span_x_nm", "span_y_nm", "d_ee_nm"]
                + [f"{c}_{j}" for j in J for c in ("nb", "nw", "fw", "lw", "dT1", "dT2")]
                + [f"d{i}_{i + s}" for s in (1, 2) for i in range(n_oct - s)] + ["epot_kcal"])

    def arr_setup(x):
        import hashlib
        npr = info["native_pairs"]; o1 = npr["a1"].to_numpy() // ng.ArrayIndex.NPH; o2 = npr["a2"].to_numpy() // ng.ArrayIndex.NPH
        return dict(n_oct=n_oct, k_range=[a.k, k_last], win0_bp=idx.win0, dyad_bp=idx.dyad_bp, segments_parsed=segs,
                    native_inter_octamer=int((o1 != o2).sum()),
                    native_by_class_per_octamer=[np.bincount(npr["cls"].to_numpy(int)[o1 == j], minlength=3).tolist() for j in J],
                    prot_sha256=[hashlib.sha256(open(p, "rb").read()).hexdigest() for p in prots],
                    start_span_nm=[float(v) for v in x[:nm].max(0) - x[:nm].min(0)])

done = 0
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); prog = json.load(open("progress.json"))
    done, L0 = prog["steps"], prog["L0"]
    nrow = prog["rows"]
    rows = open("obs.csv").read().splitlines()[:nrow + 1]; open("obs.csv", "w").write("\n".join(rows) + "\n")
    with open("bound.u8", "r+b") as g: g.truncate(nrow * row_bytes)
    with open("macro.f32", "r+b") as g: g.truncate(prog["frames"] * nm * 12)
    print(f"resumed at step {done}", flush=True)
else:
    ions = inputs.place_ions(macro, ion_types, box, a.seed)
    xyz = np.vstack([macro, ions])
    ctx.setPositions(xyz)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 1000)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, a.seed)
    st = ctx.getState(getPositions=True); x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    L0 = float(x[idx.end2, 2].mean() - x[idx.end1, 2].mean())
    json.dump(dict(vars(a), particles=info["n"], n_macro=nm, nbp=nbp, contour_nm=contour, q_macro=float(qm), Na=nNa,
                   Mg=nMg, Cl=nCl, box_nm=box.tolist(), pme_grid=info["pme_grid"], n_native=len(info["native_pairs"]),
                   native_by_class=(np.bincount(info["native_pairs"]["cls"].astype(int), minlength=3).tolist()
                                    if len(info["native_pairs"]) else [0, 0, 0]),
                   n_tail_res=int(info["tail"].sum()), E_before_min=e0, E_after_min=e1, L0_nm=L0,
                   build_s=time.time() - t0, prot=prots, **{k: v for k, v in info.items() if k.startswith("base_steps_")},
                   **({} if bonds is None else dict(n_dyad_bonds=np.bincount(bonds["oct"], minlength=n_oct).tolist())),
                   **(arr_setup(x) if arr else {})),
              open("setup.json", "w"), indent=1)
    if bonds is not None:
        bonds.to_csv("dyad_bonds.csv", index=False)
    if arr:
        info["native_pairs"].to_csv("native_pairs.csv", index=False)
        open("obs.csv", "w").write(",".join(obs_cols) + "\n")
    else:
        open("obs.csv", "w").write("time_ps,F_set_pN,F_meas_pN,ext_z_nm,d_ee_nm,n_bound,n_wrapped,first_wrapped,last_wrapped,"
                                   "d_D1_T_nm,d_D2_T_nm,epot_kcal\n")
    open("bound.u8", "wb").close(); open("macro.f32", "wb").close()
    print(f"built in {time.time() - t0:.0f} s; particles {info['n']} (Na {nNa}, Mg {nMg}, Cl {nCl}); "
          f"native pairs {len(info['native_pairs'])}; E {e0:.0f} -> {e1:.0f} kcal/mol", flush=True)

if a.fd_check:
    # analytic force vs central difference of the energy, per force group, on sampled particles of each class
    st = ctx.getState(getPositions=True); x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    rctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    rctx.setPositions(x)
    for p in ("ax", "ay", "az", "ka", "kxy"):
        rctx.setParameter(p, ctx.getParameter(p))
    rctx.setParameter("ka", kj(a.ka)); rctx.setParameter("kxy", kj(a.kxy)); rctx.setParameter("fz", 10 * PN)
    rng = np.random.default_rng(0)
    lt = info["ltype"]
    classes = {"core CA": idx.core, "tail CA": np.setdiff1d(idx.prot, idx.core), "DNA P": np.where(lt[:nm] == 1)[0],
               "DNA S": np.where(lt[:nm] == 2)[0], "DNA base": np.where((lt[:nm] >= 3) & (lt[:nm] <= 6))[0],
               "pull end": idx.end2, "Na": np.where(lt == 35)[0], "Mg": np.where(lt == 36)[0], "Cl": np.where(lt == 37)[0]}
    if bonds is not None:
        classes["dyad S"] = bonds["dna_site"].unique(); classes["dyad CA"] = bonds["ca"].unique()
    groups = sorted(set(f.getForceGroup() for f in system.getForces()))
    h = 1e-5   # nm
    worst = {}
    tot_bad = 0
    print(f"finite-difference check, h = {h} nm, kJ/mol/nm; groups {groups}", flush=True)
    for cname, pool in classes.items():
        if len(pool) == 0:
            continue
        for i in rng.choice(pool, min(a.fd_check, len(pool)), replace=False):
            for g in groups:
                F = rctx.getState(getForces=True, groups={g}).getForces(asNumpy=True)[i].value_in_unit(
                    unit.kilojoule_per_mole / unit.nanometer)
                fd = np.zeros(3)
                for d in range(3):
                    for sgn in (1, -1):
                        y = x.copy(); y[i, d] += sgn * h; rctx.setPositions(y)
                        fd[d] -= sgn * rctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(
                            unit.kilojoule_per_mole) / (2 * h)
                rctx.setPositions(x)
                err = np.abs(F - fd).max(); scale = max(1.0, np.abs(F).max())
                if not np.all(np.isfinite(F)):
                    tot_bad += 1; print(f"  NON-FINITE force: {cname} particle {i} group {g}", flush=True)
                key = (cname, g)
                worst[key] = max(worst.get(key, 0.0), err / scale)
                if err / scale > 1e-3:
                    # recheck a large deviation: other step sizes, and the closest particle (FD across a steep
                    # short-range wall is unreliable, a real force error does not depend on h)
                    rec = {}
                    for hh in (1e-4, 1e-6):
                        f2 = np.zeros(3)
                        for d in range(3):
                            for sgn in (1, -1):
                                y = x.copy(); y[i, d] += sgn * hh; rctx.setPositions(y)
                                f2[d] -= sgn * rctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(
                                    unit.kilojoule_per_mole) / (2 * hh)
                        rctx.setPositions(x)
                        rec[hh] = np.abs(F - f2).max() / scale
                    dv = x - x[i]; dv -= box * np.round(dv / box); dd = np.linalg.norm(dv, axis=1); dd[i] = np.inf
                    j = int(np.argmin(dd))
                    print(f"  large FD deviation: {cname} particle {i} group {g}: rel err {err/scale:.2e} (h {h}), "
                          f"{rec[1e-4]:.2e} (h 1e-4), {rec[1e-6]:.2e} (h 1e-6); |F| {np.abs(F).max():.1f}; "
                          f"closest particle {j} (type {lt[j]}) at {dd[j]:.3f} nm", flush=True)
    print("max relative error |F - F_fd| / max(1, |F|) by particle class and force group (only > 1e-6 shown):")
    for (c, g), e in sorted(worst.items()):
        if e > 1e-6:
            print(f"  {c:9s} group {g:2d} ({fm.GROUPS.get(g, 'pulling' if g == 20 else '?')}): {e:.2e}")
    print(f"overall max {max(worst.values()):.2e}; non-finite {tot_bad}")
    E = {g: rctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
         for g in groups}
    print("energies by group (kcal/mol):", {g: round(v, 1) for g, v in E.items()})
    json.dump(dict(h_nm=h, max_rel_err={f"{c}|{g}": e for (c, g), e in worst.items()}, non_finite=tot_bad,
                   energies_kcal=E), open("fd_check.json", "w"), indent=1)
    print("finished", flush=True)
    sys.exit(0)

total = int(round(a.ns * 1e6 / a.dt))
max_ext = a.max_ext or 0.95 * contour
dt_ps = a.dt * 1e-3

def seg_of(step):
    """segment that the chunk starting at this step belongs to"""
    return int(min(np.searchsorted(seg_end, step * dt_ps * 1e-3 + 1e-9, side="right"), len(segs) - 1))

def set_drive(step):
    t_ns = step * dt_ps * 1e-3
    if segs:
        F = segs[seg_of(step)][0]
    elif a.mode == "clamp":
        F = a.force
    elif a.mode == "ramp":
        F = a.force + a.rate * t_ns
    else:
        F = 0.0
    ctx.setParameter("fz", F * PN)
    if a.mode == "velocity":
        ctx.setParameter("kv", kj(a.kv)); ctx.setParameter("L", L0 + a.v * t_ns)
    return F

rows = sum(1 for _ in open("obs.csv")) - 1
frames = os.path.getsize("macro.f32") // (nm * 12)
tstart, sstart = time.time(), done
if a.halt_ns > 0 and done * dt_ps * 1e-3 >= a.halt_ns - 1e-9 and done < total:
    print(f"already at the halt point ({done * dt_ps / 1000:.2f} ns >= --halt-ns {a.halt_ns:g}); nothing run", flush=True)
    sys.exit(0)
F_next = set_drive(done)
while done < total:
    tc = time.time()
    seg_run, F_run = (seg_of(done) if segs else 0), F_next      # force applied during this chunk
    integ.step(a.obs_every); done += a.obs_every
    F = F_next = set_drive(done)
    if segs:
        F = F_run                    # rows of a schedule carry the force that produced them
    st = ctx.getState(getPositions=True, getEnergy=True)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[:nm]
    ext = float(x[idx.end2, 2].mean() - x[idx.end1, 2].mean())
    dee = float(np.linalg.norm(x[idx.end2].mean(0) - x[idx.end1].mean(0)))
    span_z = float(x[:, 2].max() - x[:, 2].min())
    ep = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    if arr:
        B = idx.bound_each(x)
        ws = [ng.wrapped_summary(B[j]) for j in J]; dts = [idx.dimer_distances(x, j) for j in J]
        cen = idx.centres(x)
        sx, sy = (float(v) for v in x[:, :2].max(0) - x[:, :2].min(0))
        vals = [f"{done * dt_ps:.1f}", str(seg_run), f"{F:.3f}", f"{ext:.3f}", f"{span_z:.3f}", f"{sx:.3f}", f"{sy:.3f}",
                f"{dee:.3f}"]
        for j in J:
            vals += [str(v) for v in ws[j]] + [f"{dts[j][0]:.3f}", f"{dts[j][1]:.3f}"]
        vals += [f"{np.linalg.norm(cen[i + s] - cen[i]):.3f}" for s in (1, 2) for i in range(n_oct - s)] + [f"{ep:.1f}"]
        with open("obs.csv", "a") as g:
            g.write(",".join(vals) + "\n")
        with open("bound.u8", "ab") as g:
            g.write(B.astype(np.uint8).tobytes())
        nw = "/".join(str(w[1]) for w in ws); nb = sum(w[0] for w in ws); fb, lb = ws[0][2], ws[-1][3]
        d1, d2 = max(max(d) for d in dts), min(min(d) for d in dts)
    else:
        Fm = a.kv * (L0 + a.v * done * dt_ps * 1e-3 - ext) if a.mode == "velocity" else F
        b = idx.bound_bp(x); nb, nw, fb, lb = ng.wrapped_summary(b)
        d1, d2 = idx.dimer_distances(x)
        with open("obs.csv", "a") as g:
            g.write(f"{done * dt_ps:.1f},{F:.3f},{Fm:.3f},{ext:.3f},{dee:.3f},{nb},{nw},{fb},{lb},{d1:.3f},{d2:.3f},{ep:.1f}\n")
        with open("bound.u8", "ab") as g:
            g.write(b.astype(np.uint8).tobytes())
    rows += 1
    if done % a.frame_every == 0:
        with open("macro.f32", "ab") as g:
            g.write(x.astype(np.float32).tobytes())
        frames += 1
    if a.duty < 1.0:
        time.sleep((time.time() - tc) * (1 - a.duty) / a.duty)
    lz_stop = a.lz_margin > 0 and span_z > box[2] - a.lz_margin
    stop = a.mode != "free" and (ext > max_ext or lz_stop)
    halt = a.halt_ns > 0 and done * dt_ps * 1e-3 >= a.halt_ns - 1e-9 and done < total
    if done % a.chk_every == 0 or done >= total or stop or halt:
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done, L0=L0, rows=rows, frames=frames), open("progress_tmp.json", "w"))
        os.replace("progress_tmp.json", "progress.json")
        rate = (done - sstart) * a.dt * 1e-6 / (time.time() - tstart) * 86400
        print(f"{done * dt_ps / 1000:.2f} ns  F {F:.2f} pN  ext {ext:.1f} nm  bound {nb} / wrapped {nw} bp [{fb},{lb}]  "
              f"D-T {d1:.2f}/{d2:.2f} nm  {rate:.0f} ns/day" + (f"  seg {seg_run}  span_z {span_z:.1f} nm" if arr else ""),
              flush=True)
    if stop:
        print(f"stopped: z extent {span_z:.1f} nm > box_z {box[2]:.0f} - {a.lz_margin:g} nm" if lz_stop else
              f"stopped: extension {ext:.1f} nm > {max_ext:.1f} nm", flush=True)
        break
    if halt:
        print(f"halted at {done * dt_ps / 1000:.2f} ns (--halt-ns {a.halt_ns:g}); rerun to continue", flush=True)
        sys.exit(0)
print("finished", flush=True)
