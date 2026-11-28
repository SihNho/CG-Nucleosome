"""Write the LAMMPS inputs L12 (stages 1-2) and L3 (stage 3) from lmp_ref/ref_nucl.in, and the SMOG-free list files.
  python mk_inputs.py <lmp_ref dir> <out dir>
L12: authors' input up to the 30 ps frame (identical to ref_nucl.in, frame B), then all flexible, all pairs, pppm 1e-6,
     with the histone SMOG dihedrals (k = 0) and native-contact list (one dummy zero entry) switched off, because the
     OpenMM build has neither (they act only inside the rigid core in production).
L3:  authors' production settings unchanged (rigid core, nvt, pppm 1e-4, SMOG lists as given), new velocity seed."""
import sys, os, shutil
ref, out = sys.argv[1:3]
src = open(f"{ref}/ref_nucl.in").read()
head = src.split("# frame A:")[0]
assert "fix myfix" not in head and "thermo              1" in head
prep = """minimize        1.0e-4 1.0e-6 100 1000
reset_timestep 0
velocity            all create ${T} 4711 rot yes mom yes dist gaussian
fix myfix   nonRigidBody nvt temp ${T} ${T} 1000.0
fix             rigidBody core rigid/nvt group 1 nucl1 temp ${T} ${T} 1000.0
thermo 500
run 3000
"""

def copy_inputs(d):
    os.makedirs(d, exist_ok=True)
    shutil.copy(f"{ref}/data.prot_dna_ions", d)
    for sub in ("dna_list_files", "forcefield", "groupsDefinition", "prot_list_files"):
        shutil.copytree(f"{ref}/{sub}", f"{d}/{sub}", dirs_exist_ok=True)

# ---- L12 ----
d = f"{out}/lmp12"; copy_inputs(d)
rows = [l.split() for l in open(f"{ref}/prot_list_files/ca_dihed_list.txt") if l.strip()]
with open(f"{d}/prot_list_files/ca_dihed_list_zero.txt", "w") as f:
    for r in rows:
        assert len(r) == 6
        f.write("\t".join(r[:5] + ["0.0000000000e+00"]) + "\n")
r = open(f"{ref}/prot_list_files/ca_pair_list.txt").readline().split()
assert len(r) == 8 and r[2] == "ca"
with open(f"{d}/prot_list_files/ca_pair_list_zero.txt", "w") as f:      # one entry, zero strength and zero repulsion
    f.write("\t".join([r[0], r[1], "ca", "0.0000000000e+00", r[4], r[5], "0.0000000000e+00", r[7]]) + "\n")
open(f"{d}/L12.in", "w").write(head + prep + """
# ---- stage 1 (L1): forces on this frame, all flexible, every pair, pppm 1e-6 ----
unfix myfix
unfix rigidBody
# histone SMOG dihedrals and native contacts off (the preparation above used the authors' lists unchanged)
dihedral_style      hybrid list ./dna_list_files/in00_dihe.list list/ca ./prot_list_files/ca_dihed_list_zero.txt
dihedral_coeff      1 list
dihedral_coeff      2 list/ca
pair_style          hybrid/overlay 3spn2 bdna/curv ${T} ${salt} 18.0 20.0 list ./prot_list_files/ca_pair_list_zero.txt ${cut_lj_pair} nocheck coul/long 20.0 coul/diel 12.0 gauss/cut 12.0 gauss/cut 12.0 lj/cut 12.0
pair_coeff          * * list
include             ./forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
pair_modify         shift yes
neigh_modify exclude none
kspace_style pppm 1.0e-6
reset_timestep 0
thermo_style custom step pe ke etotal
thermo_modify format float %.10g
thermo 1
dump f all custom 1 lmp_forces.dump id type x y z fx fy fz
dump_modify f sort id format float %.12g
run 0
undump f

# ---- stage 2 (L2): NVE from the same frame, 5 fs, 2000 steps ----
log log_nve.lammps
velocity all create 300.0 4928459 dist gaussian mom yes rot no
fix nve_all all nve
timestep 5.0
thermo 10
dump t all custom 10 lmp_nve.dump id type xu yu zu vx vy vz
dump_modify t sort id format float %.12g
run 2000
""")

# ---- L3 (two velocity seeds) ----
for k, seed in ((1, 20261117), (2, 20261118)):
    d = f"{out}/lmp3_s{k}"; copy_inputs(d)
    open(f"{d}/L3.in", "w").write(head + prep + f"""
# ---- stage 3 (L3): authors' production settings, new velocities, 10 ns ----
reset_timestep 0
velocity            all create ${{T}} {seed} rot yes mom yes dist gaussian
thermo 1000
dump s all custom 1000 lmp_nvt_s{k}.dump id type xu yu zu
dump_modify s sort id
restart 100000 restart.a restart.b
run 1000000
""")
print("inputs written under", out)
