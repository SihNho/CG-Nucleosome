"""Stage 2: deterministic short trajectories from identical positions AND velocities, no thermostat (NVE).

  python nve_compare.py --traj lmp_nve.dump [--log log.lammps] --prot P --dna D --data DATA --pc PC
                        [--dt 5] [--steps 2000] [--every 10] [--device 0] [--out DIR]

lmp_nve.dump: LAMMPS run L2 (LAMMPS_SPEC.md): authors' frame, all flexible, every pair evaluated, pppm 1e-6,
'velocity all create 300 <seed>', fix nve, dump 'id type xu yu zu vx vy vz' every --every steps from step 0.
OpenMM starts from the step-0 positions and velocities of that dump, with the LAMMPS masses, and integrates with
exact velocity Verlet (same scheme as fix nve) in:
  D     CUDA double, fine Ewald              (reference)
  D2    CUDA double, fine Ewald, again       (run-to-run determinism of the GPU code)
  Dp    CUDA double, production Ewald        (effect of the Ewald setting alone)
  M     CUDA mixed, fine Ewald               (effect of mixed precision alone)
  prod  CUDA mixed, production Ewald         (what the production runs use)
Divergence: rms displacement between two trajectories per particle class vs time. A correct port shows
LAMMPS-vs-D starting at the size set by the force difference (Stage 1) and growing like the baselines
(exponential, chaotic); a wrong term shows up as a much larger and immediately linear/quadratic separation.
Energy: total-energy drift of each run (NVE conservation), LAMMPS from --log (thermo Step PotEng KinEng TotEng).
Outputs: stage2_nve.json, divergence.png, energy.png, traj_<run>.npy
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pc_common as pc

ap = argparse.ArgumentParser()
for k in ("traj", "prot", "dna", "data", "pc"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--log", default=""); ap.add_argument("--dt", type=float, default=5.0)
ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--device", default="0"); ap.add_argument("--platform", default="CUDA"); ap.add_argument("--out", default="stage2_nve")
ap.add_argument("--runs", default="D,D2,Dp,M,prod")
a = ap.parse_args()
for _k in ("frame", "traj", "prot", "dna", "data", "pc", "rigid", "log"):
    if getattr(a, _k, None):
        setattr(a, _k, os.path.abspath(getattr(a, _k)))
traj, log = os.path.abspath(a.traj), (os.path.abspath(a.log) if a.log else "")
os.makedirs(a.out, exist_ok=True); os.chdir(a.out)

# ---- LAMMPS trajectory ----
L, Lsteps = [], []
for step, lo, hi, D in pc.read_dump(traj):
    if step > a.steps:
        break
    if not L:
        types = D["type"].astype(int)
        v0 = np.stack([D["vx"], D["vy"], D["vz"]], 1) * pc.V_LMP2OMM
        lo0 = lo
    L.append((np.stack([D["xu"], D["yu"], D["zu"]], 1) - lo0) / 10.0); Lsteps.append(step)
L = np.array(L); Lsteps = np.array(Lsteps)
assert Lsteps[0] == 0 and np.all(np.diff(Lsteps) == a.every), "dump must start at step 0 with constant interval"
x0 = L[0]

model, system, info, _ = pc.build(a.prot, a.dna, a.pc, types[pc.NM:])
dm = pc.set_lammps_masses(system, types, a.data)
print(f"masses set to LAMMPS values (largest change {dm:.4f} amu)", flush=True)
fc = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
SET = {"D": ("double", pc.PME_FINE), "D2": ("double", pc.PME_FINE), "Dp": ("double", pc.PME_PROD),
       "M": ("mixed", pc.PME_FINE), "prod": ("mixed", pc.PME_PROD)}
T, EN = {"LAMMPS": L}, {}
for name in a.runs.split(","):
    prec, pme = SET[name]
    fc.setCutoffDistance(pme[0]); fc.setPMEParameters(pme[1], pme[2], pme[2], pme[2])
    c = pc.context(system, pc.velocity_verlet(a.dt), a.platform, prec, a.device)
    c.setPositions(x0); c.setVelocities(v0)
    X, E = [], []
    for k in range(len(Lsteps)):
        if k:
            c.getIntegrator().step(a.every)
        st = c.getState(getPositions=True, getEnergy=True)
        X.append(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        E.append((st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(unit.kilocalorie_per_mole))
    T[name] = np.array(X); EN[name] = np.array(E)
    np.save(f"traj_{name}.npy", T[name].astype(np.float32))
    print(f"{name}: done, total-energy drift {EN[name][-1] - EN[name][0]:+.3f} kcal/mol over {a.steps} steps", flush=True)
    del c
if log:
    rows, cols = [], None
    for ln in open(log):
        s = ln.split()
        if s[:1] == ["Step"]:
            cols = s; continue
        if cols and len(s) == len(cols):
            try:
                rows.append([float(v) for v in s]); hdr = cols
            except ValueError:
                cols = None
    cols = hdr
    R = np.array(rows); st = R[:, cols.index("Step")]
    keep = np.isin(st, Lsteps)
    if "TotEng" in cols and keep.any():
        EN["LAMMPS"] = R[keep, cols.index("TotEng")]

cls = pc.particle_classes(types); cls["all"] = np.arange(len(types))
t_ps = Lsteps * a.dt * 1e-3
pairs = [("LAMMPS", "D")] + [(k, "D") for k in T if k not in ("LAMMPS", "D")]
div = {}
for p, q in pairs:
    if q not in T:
        continue
    d = pc.min_image(T[p] - T[q], pc.BOX)
    div[f"{p} vs {q}"] = {c: np.sqrt((d[:, idx] ** 2).sum(2).mean(1)) for c, idx in cls.items() if len(idx)}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, v in div.items():
    ax[0].semilogy(t_ps[1:], np.maximum(v["all"][1:], 1e-12), label=k)
    ax[1].semilogy(t_ps[1:], np.maximum(v["CA"][1:], 1e-12), label=k)
for x_, ttl in zip(ax, ("all particles", "histone CA")):
    x_.set_xlabel("time (ps)"); x_.set_ylabel("rms separation (nm)"); x_.set_title(ttl); x_.legend(fontsize=7)
fig.tight_layout(); fig.savefig("divergence.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4))
for k, e in EN.items():
    ax.plot(t_ps[:len(e)], e - e[0], label=k)
ax.set_xlabel("time (ps)"); ax.set_ylabel("E_total - E_total(0) (kcal/mol)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("energy.png", dpi=130); plt.close(fig)

def at(v, ps):
    return float(v[np.argmin(abs(t_ps - ps))])
summary = {}
print(f"\nrms separation (nm), all particles:   " + "  ".join(f"{p:>8s}" for p in ("0.05ps", "0.5ps", "2ps", "end")))
for k, v in div.items():
    vals = [at(v["all"], 0.05), at(v["all"], 0.5), at(v["all"], 2.0), float(v["all"][-1])]
    summary[k] = dict(all=vals, by_class={c: float(x[-1]) for c, x in v.items()},
                      doubling_ps=None)
    # e-folding time of the separation between 1e-6 and 1e-2 nm (Lyapunov-like growth)
    y = v["all"]; m = (y > 1e-6) & (y < 1e-2) & (t_ps > 0)
    if m.sum() > 3:
        summary[k]["efold_ps"] = float(1 / np.polyfit(t_ps[m], np.log(y[m]), 1)[0])
    print(f"{k:22s} " + "  ".join(f"{x:8.1e}" for x in vals)
          + (f"   e-fold {summary[k].get('efold_ps', float('nan')):.2f} ps" if "efold_ps" in summary[k] else ""))
json.dump(dict(dt_fs=a.dt, steps=a.steps, every=a.every, mass_change_amu=dm, divergence=summary,
               energy_drift_kcal={k: float(e[-1] - e[0]) for k, e in EN.items()}),
          open("stage2_nve.json", "w"), indent=1)
print("written", os.path.abspath("stage2_nve.json"))
