"""Write L3r.in: continue an L3 run from a LAMMPS restart file (used after the NaN crash at the DNA end).
  python mk_restart_in.py <dir with L3.in>      then:  lmp -in L3r.in -var RST <file> -var ATT <n> -var NTOT <steps>
Same styles, coefficients, groups and fixes as L3.in. Per attempt: new fix IDs (thermostat chains start fresh) and a
1e-6 A random displacement of the flexible atoms (seed = attempt), so a retry does not repeat the same trajectory."""
import sys, re
d = sys.argv[1]
s = open(f"{d}/L3.in").read()
head = s.split("minimize")[0]
assert "read_data           data.prot_dna_ions" in head
head = head.replace("read_data           data.prot_dna_ions", "read_restart        ${RST}")
dump = re.search(r"dump s all custom 1000 (\S+) id type xu yu zu", s).group(1)
open(f"{d}/L3r.in", "w").write(head + f"""
displace_atoms nonRigidBody random 1.0e-6 1.0e-6 1.0e-6 ${{ATT}}
fix myfix${{ATT}}   nonRigidBody nvt temp ${{T}} ${{T}} 1000.0
fix             rigidBody${{ATT}} core rigid/nvt group 1 nucl1 temp ${{T}} ${{T}} 1000.0
thermo 1000
dump s all custom 1000 {dump} id type xu yu zu
dump_modify s sort id append yes
restart 1000 rst.*
run ${{NTOT}} upto
""")
print("written", f"{d}/L3r.in", "dump", dump)
