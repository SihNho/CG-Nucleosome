"""Stage 1: per-particle forces, LAMMPS (authors' code) vs OpenMM port, on one frame.

  python force_compare.py --frame lmp_forces.dump --prot P --dna D --data DATA --pc PC [--device 0] [--out DIR]

lmp_forces.dump: LAMMPS 'run 0' on the authors' example frame, every pair evaluated (no rigid bodies,
'neigh_modify exclude none'), kspace pppm accuracy 1e-6, dump 'id type x y z fx fy fz' (see LAMMPS_SPEC.md, run L1).
OpenMM is evaluated on the same coordinates, all flexible, in three settings:
  ref   Reference platform, double, fine Ewald         (ground truth of the port)
  cudaD CUDA double, fine Ewald                         (GPU vs CPU arithmetic)
  prod  CUDA mixed, production Ewald (3.5 nm, 128^3)    (what the runs actually use)
Reported per particle class: rms |dF|, max |dF| (kcal/mol/A) and rms|dF| / rms|F|, for
  LAMMPS vs ref (porting error) and cudaD/prod vs ref (baselines: what GPU / fast Ewald alone change).
A port is acceptable when LAMMPS-vs-ref is of the order of the PPPM 1e-6 error, i.e. well below prod-vs-ref.
Also lists the 20 particles with the largest LAMMPS-vs-ref error and the per-term OpenMM force magnitude on them.
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import pc_common as pc
import explicit_ion_model as eim

ap = argparse.ArgumentParser()
for k in ("frame", "prot", "dna", "data", "pc"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--device", default="0"); ap.add_argument("--platform", default="CUDA"); ap.add_argument("--out", default="stage1_forces")
ap.add_argument("--skip-reference", action="store_true", help="use CUDA double as ground truth (faster)")
a = ap.parse_args()
for _k in ("frame", "traj", "prot", "dna", "data", "pc", "rigid", "log"):
    if getattr(a, _k, None):
        setattr(a, _k, os.path.abspath(getattr(a, _k)))
os.makedirs(a.out, exist_ok=True)
frame = os.path.abspath(a.frame)
os.chdir(a.out)

step, lo, hi, D = next(pc.read_dump(frame))
types = D["type"].astype(int)
x = np.stack([D["x"], D["y"], D["z"]], 1)
xyz = (x - lo) / 10.0
Flmp = np.stack([D["fx"], D["fy"], D["fz"]], 1)                     # kcal/mol/A
assert np.allclose((hi - lo) / 10.0, pc.BOX), (lo, hi)
model, system, info, _ = pc.build(a.prot, a.dna, a.pc, types[pc.NM:])
lt = types[:pc.NM].copy(); lt[(lt >= 7) & (lt <= 14)] = (lt[(lt >= 7) & (lt <= 14)] - 3) % 4 + 3
assert (lt == info["ltype"][:pc.NM]).all() and (info["ltype"][pc.NM:] == types[pc.NM:]).all(), "type mismatch"
fc = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]

def forces(platform, precision, pme, groups=None):
    fc.setCutoffDistance(pme[0]); fc.setPMEParameters(pme[1], pme[2], pme[2], pme[2])
    c = pc.context(system, mm.VerletIntegrator(0.001), platform, precision, a.device)
    c.setPositions(xyz)
    kw = {} if groups is None else {"groups": groups}
    st = c.getState(getForces=True, getEnergy=True, **kw)
    F = st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom)
    E = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    per = None
    if groups is None:
        per = {g: c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(
            unit.kilocalorie_per_mole / unit.angstrom) for g in eim.GROUPS}
    del c
    return F, E, per

res = {}
truth = "cudaD" if a.skip_reference else "ref"
runs = [("cudaD", a.platform, "double", pc.PME_FINE), ("prod", a.platform, "mixed", pc.PME_PROD)]
if not a.skip_reference:
    runs.insert(0, ("ref", "Reference", "double", pc.PME_FINE))
F, E, PER = {}, {}, {}
for name, plat, prec, pme in runs:
    F[name], E[name], PER[name] = forces(plat, prec, pme)
    print(f"{name}: E = {E[name]:.3f} kcal/mol", flush=True)
F["lammps"] = Flmp
cls = pc.particle_classes(types)
cls["all"] = np.arange(len(types))
rows = []
print(f"\n{'class':6s} {'n':>6s} {'rms|F|':>9s} | " + " | ".join(f"{k + ' vs ' + truth:>27s}" for k in F if k != truth))
print(f"{'':6s} {'':>6s} {'':>9s} | " + " | ".join(f"{'rms':>8s} {'max':>8s} {'rel':>9s}" for k in F if k != truth))
for c, idx in cls.items():
    if len(idx) == 0:
        continue
    ref = F[truth][idx]; rmsF = np.sqrt((ref ** 2).sum(1).mean())
    line = f"{c:6s} {len(idx):6d} {rmsF:9.3f} | "
    r = dict(cls=c, n=len(idx), rmsF=rmsF)
    parts = []
    for k in F:
        if k == truth:
            continue
        d = np.linalg.norm(F[k][idx] - ref, axis=1)
        rms, mx = np.sqrt((d ** 2).mean()), d.max()
        r[f"{k}_rms"], r[f"{k}_max"], r[f"{k}_rel"] = rms, mx, rms / rmsF
        parts.append(f"{rms:8.4f} {mx:8.4f} {rms / rmsF:9.2e}")
    print(line + " | ".join(parts))
    rows.append(r)
d = np.linalg.norm(F["lammps"] - F[truth], axis=1)
worst = np.argsort(d)[::-1][:20]
print(f"\n20 largest |F_lammps - F_{truth}| (kcal/mol/A), with the OpenMM per-term force magnitudes on that particle:")
for i in worst:
    terms = {eim.GROUPS[g]: np.linalg.norm(PER[truth][g][i]) for g in eim.GROUPS}
    top = sorted(terms.items(), key=lambda kv: -kv[1])[:3]
    print(f"  {i:6d} type {types[i]:2d}  |dF| {d[i]:8.4f}  |F| {np.linalg.norm(F[truth][i]):8.3f}  "
          + ", ".join(f"{k} {v:.2f}" for k, v in top))
np.savez_compressed("forces.npz", types=types, xyz_nm=xyz, **{k: v for k, v in F.items()})
json.dump(dict(frame=frame, step=int(step), truth=truth, energies_kcal=E, classes=rows,
               worst=[dict(i=int(i), type=int(types[i]), dF=float(d[i])) for i in worst]),
          open("stage1_forces.json", "w"), indent=1, default=float)
print("\nwritten", os.path.abspath("stage1_forces.json"))
