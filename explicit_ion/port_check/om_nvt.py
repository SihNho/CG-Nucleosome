"""Stage 3 (OpenMM side): production-setting run of the authors' single-nucleosome example, for statistics.

  python om_nvt.py --frame start.dump --prot P --dna D --data DATA --pc PC --rigid GROUPFILE --ns 10 --seed 1 --out DIR

Same settings as Stage 2 pair windows / arrays: rigid core + inner 73 bp, Nose-Hoover 300 K (1 ps), 10 fs,
CUDA mixed, production Ewald, LAMMPS masses. Starts from the authors' frame (step-0 positions of start.dump),
new velocities from --seed. Saves all particles every 10 ps to all.f32 (float32, n x 3, nm, unwrapped),
energy.csv (time_ps, epot, ekin kcal/mol). Resumable.
"""
import os, sys, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, openmm as mm, openmm.unit as unit
from openabc.forcefields.rigid import createRigidBodies
import pc_common as pc

ap = argparse.ArgumentParser()
for k in ("frame", "prot", "dna", "data", "pc", "rigid"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--ns", type=float, default=10); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--device", default="0"); ap.add_argument("--platform", default="CUDA"); ap.add_argument("--out", default="stage3_omm")
ap.add_argument("--every", type=int, default=1000)
a = ap.parse_args()
for _k in ("frame", "traj", "prot", "dna", "data", "pc", "rigid", "log"):
    if getattr(a, _k, None):
        setattr(a, _k, os.path.abspath(getattr(a, _k)))
frame = os.path.abspath(a.frame)
os.makedirs(a.out, exist_ok=True); os.chdir(a.out)
step, lo, hi, D = next(pc.read_dump(frame))
types = D["type"].astype(int)
xcol = ("xu", "yu", "zu") if "xu" in D else ("x", "y", "z")
xyz = (np.stack([D[c] for c in xcol], 1) - lo) / 10.0
model, system, info, rg = pc.build(a.prot, a.dna, a.pc, types[pc.NM:], pme=pc.PME_PROD, rigid=a.rigid)
pc.set_lammps_masses(system, types, a.data)
createRigidBodies(system, [mm.Vec3(*p) for p in xyz] * unit.nanometer, rg)
integ = mm.NoseHooverIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 10 * unit.femtosecond)
ctx = pc.context(system, integ, a.platform, "mixed", a.device)
done = 0
if os.path.exists("state.chk") and os.path.exists("progress.json"):
    ctx.loadCheckpoint(open("state.chk", "rb").read()); done = json.load(open("progress.json"))["steps"]
    nfr = done // a.every
    with open("all.f32", "r+b") as g: g.truncate(nfr * len(types) * 12)
    rows = open("energy.csv").read().splitlines()[:nfr + 1]; open("energy.csv", "w").write("\n".join(rows) + "\n")
else:
    ctx.setPositions(xyz); ctx.computeVirtualSites()
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, a.seed)
    open("all.f32", "wb").close(); open("energy.csv", "w").write("time_ps,epot_kcal,ekin_kcal\n")
    json.dump(dict(vars(a), n=len(types), lo_A=lo.tolist()), open("setup.json", "w"), indent=1)
total = int(a.ns * 1e5); t0 = time.time(); s0 = done
while done < total:
    integ.step(a.every); done += a.every
    st = ctx.getState(getPositions=True, getEnergy=True)
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    with open("all.f32", "ab") as g:
        g.write(x.astype(np.float32).tobytes())
    with open("energy.csv", "a") as g:
        g.write(f"{done * 0.01:.1f},{st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole):.2f},"
                f"{st.getKineticEnergy().value_in_unit(unit.kilocalorie_per_mole):.2f}\n")
    if done % 100000 == 0 or done >= total:
        open("state_tmp.chk", "wb").write(ctx.createCheckpoint()); os.replace("state_tmp.chk", "state.chk")
        json.dump(dict(steps=done), open("progress.json", "w"))
        print(f"{done * 1e-5:.1f} ns  {(done - s0) * 1e-5 / (time.time() - t0) * 86400:.0f} ns/day", flush=True)
print("finished", flush=True)
