"""Full explicit-ion model built by explicit_ion_model.build_system, evaluated on the LAMMPS frame.
Reference: LAMMPS run 0 on the same frame with 'neigh_modify exclude none' (all pairs evaluated)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, openmm as mm, openmm.unit as unit
import explicit_ion_model as eim

PROT, DNA, DATA, PC, FRAME = sys.argv[1:6]
ids, types, xyz = [], [], []
with open(FRAME) as f:
    it = iter(f)
    for ln in it:
        if ln.startswith("ITEM: ATOMS"):
            break
    for ln in it:
        s = ln.split(); types.append(int(s[1])); xyz.append([float(v) for v in s[3:6]])
types = np.array(types); xyz = np.array(xyz) / 10.0
NM = 1854
model, system, info = eim.build_system([PROT], DNA, PC, types[NM:], 60.0, rigid_groups=(), p_dna_wca=True,
                                       pme=(2.0, 1.30411, 240))
assert info["n_macro"] == NM and (info["ltype"][NM:] == types[NM:]).all()
# macromolecule types must agree with LAMMPS (base types 7-14 are end variants of 3-6)
lt = types[:NM].copy(); lt[(lt >= 7) & (lt <= 14)] = (lt[(lt >= 7) & (lt <= 14)] - 3) % 4 + 3
print("type mismatches vs LAMMPS:", int((lt != info["ltype"][:NM]).sum()),
      "| exclusions:", len(info["excl"]), "(OpenABC", info["n_excl_openabc"], ", special", info["n_special"], ")")
ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                 {"Precision": "double", "DeviceIndex": "0"})
ctx.setPositions(xyz + 30.0)
E = eim.energies(ctx)
for g, nm in eim.GROUPS.items():
    print(f"  {g:2d} {nm:36s} {E[g]:14.4f}")
ref = dict(bP=57.6699, aP=64.729089, bD=43.895059, aD=-738.0429, dD=-898.93708,
           e3spn=1467.6711, elj=-95.802097, gauss=1402.2466, ecd=-952.8614, coul=-2370.7963 - 5635.6862)
rows = [("protein bonds", E[1], ref["bP"]), ("protein angles", E[2], ref["aP"]), ("DNA bonds", E[5], ref["bD"]),
        ("DNA angles + stacking", E[6] + E[7], ref["aD"]), ("DNA dihedrals", E[8], ref["dD"]),
        ("3spn2 pair + all lj/cut", E[9] + E[10] + E[11] + E[12], ref["e3spn"] + ref["elj"]),
        ("gauss 1+2", E[14] + E[15], ref["gauss"]),
        ("coul/diel (LAMMPS shift is buggy)", E[13], ref["ecd"]),
        ("Coulomb (LAMMPS pppm 1e-4, coarse)", E[16], ref["coul"])]
print(f"\n{'term (kcal/mol), all pairs':38s} {'OpenMM':>13s} {'LAMMPS':>13s} {'diff':>9s}")
for nm, a, b in rows:
    print(f"{nm:38s} {a:13.3f} {b:13.3f} {a - b:9.3f}")
