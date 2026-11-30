"""Parameter-by-parameter audit: OpenMM port (OpenABC tables) vs the authors' LAMMPS input files, single nucleosome.

  python param_audit.py --ref LMP_REF_DIR --prot P --dna D [--base-steps openabc|authors]
--base-steps picks the DNA template's base-step table in eim.build_system (model/base_steps.py).
No dynamics, no GPU. Units printed: A, degrees, kcal/mol.
"""
import os, sys, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "model"))
import numpy as np, openmm as mm, openmm.unit as unit
import explicit_ion_model as eim

ap = argparse.ArgumentParser()
for k in ("ref", "prot", "dna"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--base-steps", default="openabc", choices=("openabc", "authors"))
a = ap.parse_args()
for k in ("ref", "prot", "dna"):
    setattr(a, k, os.path.abspath(getattr(a, k)))
PC = f"{a.ref}/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
KC = 4.184; DEG = 180 / np.pi

# ---- LAMMPS data file ----
sec, cur = collections.defaultdict(list), None
for ln in open(f"{a.ref}/data.prot_dna_ions"):
    s = ln.split()
    if not s:
        continue
    if s[0] in ("Masses", "Atoms", "Bonds", "Angles", "Dihedrals", "Velocities"):
        cur = s[0]; continue
    if cur and s[0].lstrip("-").isdigit():
        sec[cur].append(s)
mass_t = {int(s[0]): float(s[1]) for s in sec["Masses"]}
A = np.array([[float(v) for v in s[:8]] for s in sec["Atoms"]]); A = A[np.argsort(A[:, 0])]
l_mol, l_type, l_q = A[:, 1].astype(int), A[:, 3].astype(int), A[:, 4]
NM = int((l_type <= 34).sum()); print("macromolecule particles:", NM, " total", len(A))

os.makedirs("param_audit_tmp", exist_ok=True); os.chdir("param_audit_tmp")
model, system, info = eim.build_system([a.prot], a.dna, PC, l_type[NM:], 60.0, base_steps=a.base_steps)
assert info["n_macro"] == NM
atoms = info["atoms"]

def rd(path, n_id):
    out = {}
    for ln in open(path):
        s = ln.split()
        if s:
            out[tuple(int(v) - 1 for v in s[:n_id])] = [float(v) if v.replace(".", "").replace("-", "").replace("e", "").replace("+", "").isdigit() else v for v in s[n_id:]]
    return out
def key(t):
    t = tuple(int(v) for v in t); return min(t, t[::-1])
def report(name, rows, n_l):
    """rows: list of (label, omm value, lammps value)"""
    print(f"\n== {name}: {len(rows[0][1]) if rows else 0} items matched (LAMMPS list has {n_l})")
    for label, o, l in rows:
        o, l = np.asarray(o, float), np.asarray(l, float); d = np.abs(o - l)
        print(f"   {label:24s} max |d| {d.max():.3e}  mean |d| {d.mean():.3e}  n(|d|>1e-4) {(d > 1e-4).sum()}  (range of LAMMPS values {l.min():.5g} .. {l.max():.5g})")

# ---- DNA bonds ----
L = {key(k): v for k, v in rd(f"{a.ref}/dna_list_files/in00_bond.list", 2).items()}
df = model.dna_bonds; ks = [key((r.a1, r.a2)) for r in df.itertuples()]
miss = [k for k in ks if k not in L]; print("\nDNA bonds: OpenABC", len(ks), "LAMMPS", len(L), "unmatched", len(miss))
Lv = np.array([L[k] for k in ks if k in L]); m = np.array([k in L for k in ks])
report("DNA bonds", [("r0 (A)", df.r0[m] * 10, Lv[:, 0]), ("k2 (kcal/mol/A^2)", df.k_bond_2[m] / KC / 100, Lv[:, 1]),
                     ("k3", df.k_bond_3[m] / KC / 1e3, Lv[:, 2]), ("k4 (kcal/mol/A^4)", df.k_bond_4[m] / KC / 1e4, Lv[:, 3])], len(L))
# ---- DNA angles ----
L = {key(k): v for k, v in rd(f"{a.ref}/dna_list_files/in00_angl.list", 3).items()}
df = model.dna_angles; ks = [key((r.a1, r.a2, r.a3)) for r in df.itertuples()]
m = np.array([k in L for k in ks]); print("\nDNA angles: OpenABC", len(ks), "LAMMPS", len(L), "unmatched", (~m).sum())
Lv = np.array([L[k] for k in ks if k in L])
report("DNA angles", [("theta0 (deg)", df.theta0[m] * DEG, Lv[:, 0]), ("k: epsilon/4.184 vs list", df.epsilon[m] / KC, Lv[:, 1]),
                      ("k_angle/2/4.184 vs list", df.k_angle[m] / 2 / KC, Lv[:, 1])], len(L))
# ---- DNA dihedrals ----
L = {key(k): v for k, v in rd(f"{a.ref}/dna_list_files/in00_dihe.list", 4).items()}
df = model.dna_dihedrals; ks = [key((r.a1, r.a2, r.a3, r.a4)) for r in df.itertuples()]
m = np.array([k in L for k in ks]); print("\nDNA dihedrals: OpenABC", len(ks), "LAMMPS", len(L), "unmatched", (~m).sum())
Lv = np.array([[float(x) for x in L[k]] for k in ks if k in L])
dphi = (df.theta0[m].to_numpy() * DEG - Lv[:, 0]) % 360.0
print("   theta0(OpenABC) - phi0(LAMMPS) mod 360: min %.6f max %.6f (a constant = convention)" % (dphi.min(), dphi.max()))
off = np.round(np.median(dphi)); dd = (dphi - off + 180) % 360 - 180
report("DNA dihedrals", [("phi0 after offset (deg)", dd, 0 * dd), ("K periodic (kcal)", df.K_dihedral[m] / KC, Lv[:, 1]),
                         ("K gaussian (kcal)", df.K_gaussian[m] / KC, Lv[:, 2]), ("sigma", df.sigma[m], Lv[:, 3])], len(L))
print("   dihedral_type values (OpenABC):", dict(collections.Counter(df.dihedral_type)), " LAMMPS last column:", dict(collections.Counter(Lv[:, 4])))
# ---- DNA stacking: per-type coefficients ----
st = []
for ln in open(f"{a.ref}/forcefield/bonded_ff.txt"):
    s = ln.split()
    if len(s) > 3 and s[2] == "stacking/3spn2":
        st.append([float(v) for v in s[3:8]])
st = np.array(st); df = model.dna_stackings
O = np.unique(np.round(np.c_[df.epsilon / KC, df.sigma * 10, df.theta0 * DEG, df.alpha / 10, df.rng], 4), axis=0)
Ls = np.unique(np.round(st, 4), axis=0)
print("\n== DNA stacking: distinct (eps, sigma, theta0, alpha, range) sets: OpenABC", len(O), " LAMMPS angle types", len(Ls),
      " OpenABC sets found in LAMMPS:", sum(any(np.allclose(o, l, atol=2e-3) for l in Ls) for o in O))
# ---- protein bonds / angles ----
L = {key(k): v for k, v in rd(f"{a.ref}/prot_list_files/ca_bond_list.txt", 2).items()}
df = model.protein_bonds; ks = [key((r.a1, r.a2)) for r in df.itertuples()]; m = np.array([k in L for k in ks])
Lv = np.array([L[k] for k in ks if k in L]); print("\nprotein bonds: OpenABC", len(ks), "LAMMPS", len(L), "unmatched", (~m).sum())
report("protein bonds", [("r0 (A)", df.r0[m] * 10, Lv[:, 0]), ("k_bond/2/418.4 vs list", df.k_bond[m] / 2 / KC / 100, Lv[:, 1])], len(L))
L = {key(k): v for k, v in rd(f"{a.ref}/prot_list_files/ca_angle_list.txt", 3).items()}
df = model.protein_angles; ks = [key((r.a1, r.a2, r.a3)) for r in df.itertuples()]; m = np.array([k in L for k in ks])
Lv = np.array([L[k] for k in ks if k in L]); print("\nprotein angles: OpenABC", len(ks), "LAMMPS", len(L), "unmatched", (~m).sum())
report("protein angles", [("theta0 (deg)", df.theta0[m] * DEG, Lv[:, 0]), ("k_angle/2/4.184 vs list", df.k_angle[m] / 2 / KC, Lv[:, 1])], len(L))

# ---- charges, types, masses ----
q, lt = info["q"], info["ltype"]
print("\n== charges: max |q_omm - q_lammps| over all particles %.3e ; n different %d" % (np.abs(q - l_q).max(), (np.abs(q - l_q) > 1e-9).sum()))
dt = np.where(lt != l_type)[0]
print("== types: particles with a different type number:", len(dt), [(int(i), int(lt[i]), int(l_type[i])) for i in dt])
mo = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
ml = np.array([mass_t[t] for t in l_type]); dm = np.abs(mo - ml)
print("== masses: max |dm| %.4f amu; by LAMMPS type (type: omm, lammps):" % dm.max(),
      {int(t): (round(float(mo[l_type == t][0]), 4), mass_t[t]) for t in np.unique(l_type) if dm[l_type == t].max() > 1e-3})

# ---- pair coefficient file: DNA end types (7-10 = 5' end, 11-14 = 3' end) vs plain base types 3-6 ----
coef = eim.read_pair_coeff(PC)
bad = []
for style, d in coef.items():
    for t in (3, 4, 5, 6):
        for e in (t + 4, t + 8):
            for x in range(1, 38):
                ke, kt = (min(e, x), max(e, x)), (min(t, x), max(t, x))
                if x in range(3, 15):       # base-base entries: compare with the plain type of x as well
                    xb = 3 + (x - 3) % 4; kt = (min(t, xb), max(t, xb))
                if d.get(ke) != d.get(kt):
                    bad.append((style, ke, d.get(ke), kt, d.get(kt)))
print("\n== pair-coeff entries of end-base types that differ from the plain base type:", len(bad)); [print("   ", b) for b in bad[:12]]

# ---- contact table of OpenABC (group 11) vs lj/cut and 3spn2 entries of the authors' file ----
vd = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce) and f.getForceGroup() == 11][0]
maps = {}
for i in range(vd.getNumTabulatedFunctions()):
    nx, ny, v = vd.getTabulatedFunction(i).getFunctionParameters(); maps[vd.getTabulatedFunctionName(i)] = np.array(v).reshape(nx, ny, order="F")
t2i = {}
for i in range(NM):
    t = 3 + (int(l_type[i]) - 3) % 4 if 3 <= l_type[i] <= 14 else int(l_type[i])
    t2i.setdefault(t, set()).add(int(vd.getParticleParameters(i)[0]))
assert all(len(v) == 1 for v in t2i.values()), t2i
t2i = {t: v.pop() for t, v in t2i.items()}
print("\n== contact table (OpenMM group 11) vs authors' file; LAMMPS types present:", sorted(t2i))
rows = collections.defaultdict(list)
for t1 in sorted(t2i):
    for t2 in sorted(t2i):
        if t2 < t1:
            continue
        e, s, c = (maps[n][t2i[t1], t2i[t2]] for n in ("epsilon_map", "sigma_map", "cutoff_map"))
        lj, sp = coef["lj/cut"].get((t1, t2)), coef["3spn2"].get((t1, t2))
        cls = "prot-prot" if t1 >= 15 else ("DNA-prot" if t2 >= 15 else "DNA-DNA")
        rows[cls].append((t1, t2, e / KC, s * 10, c * 10, lj, sp))
for cls, R in rows.items():
    n_bad, ex = 0, []
    for t1, t2, e, s, c, lj, sp in R:
        if cls == "DNA-DNA":
            ref = lj if (t1, t2) == (1, 1) else sp           # P-P is the explicit-ion LJ; the rest 3SPN2 excluded volume
            rc = (ref[2] if ref and len(ref) > 2 else 12.0) if (t1, t2) == (1, 1) else (ref[1] * 2 ** (1 / 6) if ref else None)
        else:
            ref = lj; rc = (ref[2] if len(ref) > 2 else 12.0) if ref else None
        ok = ref is not None and abs(e - ref[0]) < 1e-5 and abs(s - ref[1]) < 1e-5 and abs(c - rc) < 1e-4
        if not ok:
            n_bad += 1; ex.append((t1, t2, round(e, 6), round(s, 5), round(c, 5), ref, rc))
    print(f"   {cls}: {len(R)} type pairs, not identical (eps, sigma, cutoff): {n_bad}"); [print("      ", x) for x in ex[:8]]
print("   note: P - DNA-site pairs also carry the authors' extra WCA (OpenMM group 12), read from the same file")
