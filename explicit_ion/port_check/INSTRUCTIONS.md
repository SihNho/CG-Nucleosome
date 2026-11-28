# Port check: authors' LAMMPS (CPU) vs our OpenMM port (GPU)

Goal: show that the OpenMM/OpenABC port gives the same forces, the same short-time dynamics and the same equilibrium
statistics as the authors' LAMMPS code, and put a number on any difference by comparing it with differences that
are known to be harmless (GPU vs CPU arithmetic, mixed vs double precision, Ewald settings).

System: the authors' single-nucleosome example. Use the same frame and inputs as `model/validate_full.py`, which
already matched per-term energies. All scripts here take `--prot --dna --data --pc` exactly as `validate_full.py`
did (PROT, DNA, DATA, PC). Particle order = LAMMPS atom id.

Do not stop or change any running job. Stages 1–2 take minutes on a GPU. In stage 3 the LAMMPS part runs on CPU.

## Why identical seeds are not enough
LAMMPS and OpenMM use different random-number generators, different thermostat splitting and PPPM vs PME. Even one
code on CPU vs GPU diverges within ps through round-off and chaos. So the comparison is staged:
1. one frame, no dynamics → forces must agree (deterministic);
2. identical positions + velocities, NVE, no thermostat (no randomness at all) → measure how fast the two
   trajectories separate, against OpenMM-vs-OpenMM baselines;
3. long thermostatted runs → compare distributions (statistical).

## LAMMPS runs (start from the authors' run input and the validate_full frame)
Common to L1 and L2 (the all-flexible, all-pairs setup already used for validate_full):
- no `fix rigid`; `neigh_modify exclude none`
- `kspace_style pppm 1.0e-6` (tighter than the production 1e-4)
- check that the LAMMPS input has no histone dihedral / native-contact (SMOG list) terms active. The OpenMM
  build has none, as in validate_full. If they are present, switch them off in both or report it.

**L1, forces (stage 1)**
```
run 0
dump f all custom 1 lmp_forces.dump id type x y z fx fy fz
dump_modify f sort id format float %.12g
```
(place the dump before `run 0`.)

**L2, NVE (stage 2)**
```
velocity all create 300.0 4928459 dist gaussian mom yes rot no
unfix <every thermostat / integrator fix>
fix nve_all all nve
timestep 5.0
thermo 10
thermo_style custom step pe ke etotal
thermo_modify format float %.10g
dump t all custom 10 lmp_nve.dump id type xu yu zu vx vy vz
dump_modify t sort id format float %.12g
run 2000
```
Keep `log.lammps`. Optionally repeat with `timestep 10.0` (lmp_nve_dt10.dump, then `--dt 10`).

**L3, production statistics (stage 3)**
The authors' production input unchanged (rigid core, their thermostat, production pppm), from the same frame,
plus `dump s all custom 1000 lmp_nvt_s1.dump id type xu yu zu` with `dump_modify s sort id`. Run 10 ns with a
new velocity seed; a second seed if CPU time allows. If 10 ns would take more than about a day, use 5 ns and say so.

## OpenMM / comparison commands (from ~/md_nucleosome_WT/explicit_ion/port_check)
```
python force_compare.py --frame lmp_forces.dump --prot $PROT --dna $DNA --data $DATA --pc $PC --device <gpu>
python nve_compare.py   --traj lmp_nve.dump --log log.lammps --prot $PROT --dna $DNA --data $DATA --pc $PC --dt 5 --steps 2000 --every 10 --device <gpu>
python om_nvt.py --frame lmp_forces.dump --prot $PROT --dna $DNA --data $DATA --pc $PC --rigid $RIGID --ns 10 --seed 1 --out omm_s1 --device <gpu>
python om_nvt.py ... --seed 2 --out omm_s2
python compare_stats.py --lmp lmp_nvt_s1.dump [lmp_nvt_s2.dump] --omm omm_s1 omm_s2 --skip-ns 1
```
Here `$RIGID` is `explicit_ion/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt`. `force_compare.py` without
`--skip-reference` also evaluates the OpenMM Reference (CPU, double) platform, which is slower but takes only one
frame.

## What counts as acceptable
- **Stage 1.** The LAMMPS-vs-OpenMM rms force difference per class should be at or below the
  OpenMM-production-vs-OpenMM-reference difference (fast Ewald + mixed precision), and a few ×1e-3 relative or
  better. The 20-largest list shows which term dominates on outliers.
- **Stage 2.** LAMMPS-vs-D should start at the size implied by stage 1 and grow exponentially at the same e-fold
  rate as M-vs-D and prod-vs-D (chaos). A linear or immediate large separation, or a different energy drift,
  means a real difference. D2-vs-D shows whether the GPU code is bitwise reproducible.
- **Stage 3.** |z| < 2 for every quantity and overlapping RDFs (Na-P, Mg-P, Cl-P). The ion RDFs test the
  explicit-ion terms that the PMF and array runs depend on.

## Report back (copy to Dropbox explicit_ion/port_check/results/)
stage1_forces/stage1_forces.json and the printed table; stage2_nve/{stage2_nve.json, divergence.png, energy.png};
stage3_stats/{stage3_stats.json, stats.png, rdf.png}; the LAMMPS inputs actually used (L1–L3); LAMMPS ns/day.

Scripts were smoke-tested locally on fake "LAMMPS" files generated with OpenMM (no LAMMPS or x3dna on that PC).
