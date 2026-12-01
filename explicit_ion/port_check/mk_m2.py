"""Two-nucleosome frame (`m2`) for the port check: two nucleosomes in contact + Na+/Mg2+/Cl- (the conditions of the pair PMF), built from
the single-nucleosome L1 frame, as LAMMPS inputs in the authors' format and as an npz for OpenMM.

  python mk_m2.py --src lmp_terms --npz stage1_terms/terms.npz --out lmp_m2 [--r 6.2 --theta 30 --nmg 400]

Particle order (identical in both codes): histone 1, histone 2, DNA 1, DNA 2, Na, Mg, Cl.
Copy 2 = copy 1 rotated by theta about u1 and moved by r along w1 (same construction as model/run_pair2d.py).
Ions of the L1 frame closer than 0.5 nm to copy 2 are removed; Na nearest to phosphates / acidic residues and some
bulk Na are turned into Mg; Na or Cl far from the nucleosomes are removed until the system is neutral.
No dynamics here: the frame is only used for single-point force comparisons.
"""
import os, sys, math, argparse, collections, shutil
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--r", type=float, default=6.2); ap.add_argument("--theta", type=float, default=30.0)
ap.add_argument("--nmg", type=int, default=400)
a = ap.parse_args()
NP, ND, BOX = 974, 880, 60.0
NM = NP + ND
z = np.load(a.npz); xyz = z["xyz_nm"].astype(float); types = z["types"].astype(int)
os.makedirs(a.out, exist_ok=True)

# ---- LAMMPS data of the single nucleosome ----
head, sec, cur = [], collections.defaultdict(list), None
for ln in open(f"{a.src}/data.prot_dna_ions"):
    s = ln.split()
    if s and s[0] in ("Masses", "Atoms", "Bonds", "Angles", "Dihedrals", "Velocities"):
        cur = s[0]; continue
    if cur is None:
        head.append(ln)
    elif s:
        sec[cur].append(s)
A = sorted(sec["Atoms"], key=lambda s: int(s[0]))
assert [int(s[3]) for s in A] == types.tolist()
mol = np.array([int(s[1]) for s in A]); res = np.array([int(s[2]) for s in A]); q = np.array([float(s[4]) for s in A])
nmol, nres = mol[:NM].max(), res[:NM].max()

def rng_idx(spans):
    return np.concatenate([np.arange(i - 1, j) for i, j in spans])
G_C = rng_idx([(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)])
G_D = rng_idx([(81, 131), (568, 618)])
G_U = rng_idx([(63, 120), (165, 217), (750, 811), (885, 949)])
def frame(ca):
    c = ca[G_C].mean(0); v = ca[G_D].mean(0) - c; u = ca[G_U].mean(0) - c; w = np.cross(u, v)
    return c, u / np.linalg.norm(u), v / np.linalg.norm(v), w / np.linalg.norm(w)
def rot(n, deg):
    t = math.radians(deg); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K

m1 = xyz[:NM].copy()
c1, u1, v1, w1 = frame(m1[:NP]); R = rot(u1, a.theta)
r = a.r
while True:
    m2 = (m1 - c1) @ R.T + c1 + w1 * r
    dmin = cKDTree(m1).query(m2)[0].min()
    if dmin > 0.40:
        break
    r += 0.1
shift = BOX / 2 - np.vstack([m1, m2]).mean(0)          # centre the pair in the box
m1 += shift; m2 += shift
assert m1.min() > 1 and m2.min() > 1 and m1.max() < BOX - 1 and m2.max() < BOX - 1
c2 = frame(m2[:NP]); c1b = frame(m1[:NP])
print(f"copy 2: theta {a.theta} deg, centre distance {np.linalg.norm(c2[0] - c1b[0]):.3f} nm (asked {a.r}), "
      f"angle between plane normals {math.degrees(math.acos(c2[3] @ c1b[3])):.1f} deg, closest inter-copy distance {dmin:.3f} nm")
cls = lambda t: np.where(t >= 15, "prot", "dna")
pairs = cKDTree(m1).query_ball_tree(cKDTree(m2), 1.2); cnt = collections.Counter()
for i, js in enumerate(pairs):
    for j in js:
        cnt[tuple(sorted((str(cls(types[i])), str(cls(types[j])))))] += 1
print("inter-copy pairs within 1.2 nm:", dict(cnt))

ions = (xyz[NM:] + shift) % BOX; it = types[NM:].copy()
keep = cKDTree(m2, boxsize=None).query(ions)[0] > 0.5
print("ions of the L1 frame:", collections.Counter(it.tolist()), " removed (within 0.5 nm of copy 2):", int((~keep).sum()))
ions, it = ions[keep], it[keep]
macro = np.vstack([m1, m2]); mt = np.r_[types[:NM], types[:NM]]
rng = np.random.default_rng(20261118)
na = np.where(it == 35)[0]
dP = cKDTree(macro[mt == 1]).query(ions[na])[0]
dA = cKDTree(macro[(mt == 18) | (mt == 20)]).query(ions[na])[0]
nP, nA = a.nmg // 2, a.nmg * 3 // 20
sel = list(na[np.argsort(dP)[:nP]])
sel += [i for i in na[np.argsort(dA)] if i not in set(sel)][:nA]
rest = np.array([i for i in na if i not in set(sel)])
sel += list(rng.choice(rest, a.nmg - len(sel), replace=False))
it[np.array(sel)] = 36
Q = 2 * q[:NM].sum() + (it == 35).sum() + 2 * (it == 36).sum() - (it == 37).sum()
Q = int(round(Q)); kind = 35 if Q > 0 else 37
far = np.where((it == kind) & (cKDTree(macro).query(ions)[0] > 3.0))[0]
drop = rng.choice(far, abs(Q), replace=False); keep = np.ones(len(it), bool); keep[drop] = False
ions, it = ions[keep], it[keep]
order = np.argsort(it, kind="stable"); ions, it = ions[order], it[order]
Q = 2 * q[:NM].sum() + (it == 35).sum() + 2 * (it == 36).sum() - (it == 37).sum()
print(f"ions now: Na {(it == 35).sum()}  Mg {(it == 36).sum()}  Cl {(it == 37).sum()}  net charge {Q:+.1f}")
mg = ions[it == 36]
for name, m in (("P", mt == 1), ("ASP/GLU CA", (mt == 18) | (mt == 20)), ("any macromolecule site", mt > 0)):
    d = cKDTree(macro[m]).query(mg)[0]
    print(f"   Mg within 0.5 / 0.8 / 1.2 nm of {name}: {(d < 0.5).sum()} / {(d < 0.8).sum()} / {(d < 1.2).sum()}")

# ---- new particle list: histone 1, histone 2, DNA 1, DNA 2, ions ----
def nid(o, k):                    # old 1-based id of the single nucleosome -> new id in copy k
    return NP * k + o if o <= NP else 2 * NP + ND * k + (o - NP)
X = np.vstack([m1[:NP], m2[:NP], m1[NP:], m2[NP:], ions])
T = np.r_[types[:NP], types[:NP], types[NP:NM], types[NP:NM], it]
rows = []
for k in (0, 1):
    for o in range(1, NM + 1):
        rows.append((nid(o, k), mol[o - 1] + nmol * k, res[o - 1] + nres * k, types[o - 1], q[o - 1]))
rows.sort()
for j, t in enumerate(it):
    rows.append((2 * NM + j + 1, 2 * nmol + j + 1, 2 * nres + j + 1, int(t), {35: 1.0, 36: 2.0, 37: -1.0}[int(t)]))
assert [r_[3] for r_ in rows] == T.tolist()
N = len(rows)
def topo(name, n):
    out = []
    for k in (0, 1):
        for s in sec[name]:
            out.append([int(s[1])] + [nid(int(v), k) for v in s[2:2 + n]])
    return out
B, An, Dh = topo("Bonds", 2), topo("Angles", 3), topo("Dihedrals", 4)
with open(f"{a.out}/data.m2", "w") as f:
    f.write("two nucleosomes + Na/Mg/Cl, port-check two-nucleosome frame (built by mk_m2.py)\n\n")
    f.write(f"{N} atoms\n{len(B)} bonds\n{len(An)} angles\n{len(Dh)} dihedrals\n\n")
    for ln in head:
        if any(w in ln for w in ("atom types", "bond types", "angle types", "dihedral types", "xlo", "ylo", "zlo")):
            f.write(ln)
    f.write("\nMasses\n\n" + "".join(f"{s[0]} {s[1]}\n" for s in sec["Masses"]))
    f.write("\nAtoms\n\n")
    for (i, m_, r_, t, qq), p in zip(rows, X):
        p = p * 10 - BOX * 5
        f.write(f"{i} {m_} {r_} {t} {qq:.4f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
    for name, L in (("Bonds", B), ("Angles", An), ("Dihedrals", Dh)):
        f.write(f"\n{name}\n\n" + "".join(f"{j + 1} " + " ".join(map(str, r_)) + "\n" for j, r_ in enumerate(L)))
def relist(src, dst, n):
    with open(dst, "w") as f:
        for k in (0, 1):
            for ln in open(src):
                s = ln.split()
                if s:
                    f.write("\t".join([str(nid(int(v), k)) for v in s[:n]] + s[n:]) + "\n")
for d in ("dna_list_files", "prot_list_files", "forcefield"):
    os.makedirs(f"{a.out}/{d}", exist_ok=True)
relist(f"{a.src}/dna_list_files/in00_bond.list", f"{a.out}/dna_list_files/in00_bond.list", 2)
relist(f"{a.src}/dna_list_files/in00_angl.list", f"{a.out}/dna_list_files/in00_angl.list", 3)
relist(f"{a.src}/dna_list_files/in00_dihe.list", f"{a.out}/dna_list_files/in00_dihe.list", 4)
relist(f"{a.src}/prot_list_files/ca_bond_list.txt", f"{a.out}/prot_list_files/ca_bond_list.txt", 2)
relist(f"{a.src}/prot_list_files/ca_angle_list.txt", f"{a.out}/prot_list_files/ca_angle_list.txt", 3)
relist(f"{a.src}/prot_list_files/ca_dihed_list_zero.txt", f"{a.out}/prot_list_files/ca_dihed_list_zero.txt", 4)
shutil.copy(f"{a.src}/prot_list_files/ca_pair_list_zero.txt", f"{a.out}/prot_list_files/")
for fn in os.listdir(f"{a.src}/forcefield"):
    shutil.copy(f"{a.src}/forcefield/{fn}", f"{a.out}/forcefield/")
np.savez_compressed(f"{a.out}/m2.npz", xyz_nm=X, types=T)

body = open(f"{a.src}/LT.in").read().split("undump f\n", 1)[1]
open(f"{a.out}/LM2.in", "w").write("""# Port-check two-nucleosome frame: two nucleosomes + Na/Mg/Cl. Force field lines as in the authors' input; all flexible, every
# pair, pppm 1e-6, histone SMOG dihedrals (k = 0) and native-contact list (one zero entry) off. Single-point only.
units               real
atom_style          awsemmd
boundary            p p p
newton              on
variable            T   equal  300
variable            salt        equal   150.0
variable            cut_lj_pair equal   20.0
variable            dielec      equal   78.0
read_data           data.m2
bond_style          hybrid list ./dna_list_files/in00_bond.list list/ca ./prot_list_files/ca_bond_list.txt
angle_style         hybrid stacking/3spn2   list    ./dna_list_files/in00_angl.list list/ca ./prot_list_files/ca_angle_list.txt
dihedral_style      hybrid list ./dna_list_files/in00_dihe.list list/ca ./prot_list_files/ca_dihed_list_zero.txt
pair_style          hybrid/overlay 3spn2 bdna/curv ${T} ${salt} 18.0 20.0 list ./prot_list_files/ca_pair_list_zero.txt ${cut_lj_pair} nocheck coul/long 20.0 coul/diel 12.0 gauss/cut 12.0 gauss/cut 12.0 lj/cut 12.0
pair_coeff          * * list
dielectric          ${dielec}
include             ./forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
pair_modify         shift yes
include             ./forcefield/bonded_ff.txt
neighbor            5      bin
neigh_modify        check  yes     one 5000
atom_modify         sort 0 0.0
special_bonds       lj 0.0 0.0 0.0
comm_modify mode single cutoff 30.0
kspace_style pppm 1.0e-6
timestep            10.0
thermo_style custom step pe ke etotal
thermo_modify format float %.10g
thermo 1
dump f all custom 1 f_all.dump id type x y z fx fy fz
dump_modify f sort id format float %.12g
run 0
undump f
""" + body)
print("written:", a.out, " atoms", N)
