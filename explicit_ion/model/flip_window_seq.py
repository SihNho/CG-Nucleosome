"""Reverse the sequence of one nucleosome's DNA window in an atomistic array, keeping the DNA path and the histones.

  python flip_window_seq.py <array dir> <out dir> --k 5 --nrl 167 --flank 20

Window = strand-I residues [k*nrl - flank, k*nrl + 147 + flank), the same range pull_mono.py --k/--nrl/--flank cuts.
Strand I in the window gets the reverse complement of its old sequence, and strand J the matching bases. In the
nucleosome frame this is the old sequence turned about the dyad axis: the base pair that sat at dyad + x now sits at
dyad - x, on the other strand. Only the bases change (backbone kept). Base templates come from the input pdb itself
and are fitted on C1' and three ring atoms, as in make_601_dna.py. Everything outside the window is unchanged.
Writes <out dir>/dna.pdb, copies prot_<k>.pdb, writes fasta.txt (old and new window, strand I 5'->3').
"""
import os, shutil, argparse
import numpy as np

# same constants and fit as make_601_dna.py (that file runs its body on import, so they are repeated here)
BB = {"P", "OP1", "OP2", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}
GLY = {"A": ["C1'", "N9", "C4", "C8"], "G": ["C1'", "N9", "C4", "C8"], "T": ["C1'", "N1", "C2", "C6"], "C": ["C1'", "N1", "C2", "C6"]}
COMP = {"A": "T", "T": "A", "G": "C", "C": "G"}


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T

ap = argparse.ArgumentParser()
ap.add_argument("array"); ap.add_argument("out")
ap.add_argument("--k", type=int, required=True); ap.add_argument("--nrl", type=int, default=167)
ap.add_argument("--flank", type=int, default=20)
a = ap.parse_args()

lines = open(os.path.join(a.array, "dna.pdb")).read().splitlines()
xyz = lambda l: np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
name = lambda l: l[12:16].strip()
base = lambda l: l[17:20].strip()[-1]

# residues in file order, per chain
res, order = {}, []
for i, l in enumerate(lines):
    if l.startswith("ATOM"):
        key = (l[21], int(l[22:26]))
        if key not in res:
            res[key] = []; order.append(key)
        res[key].append(i)
I = sorted(k for k in res if k[0] == "I"); J = sorted(k for k in res if k[0] == "J")
n = len(I); assert len(J) == n
lo, hi = a.k * a.nrl - a.flank, a.k * a.nrl + 147 + a.flank
assert 0 <= lo and hi <= n, (lo, hi, n)
old = "".join(base(lines[res[I[i]][0]]) for i in range(lo, hi))
oldJ = "".join(base(lines[res[J[n - 1 - i]][0]]) for i in range(lo, hi))
assert oldJ == "".join(COMP[c] for c in old), "strands not paired in the window"
new = "".join(COMP[c] for c in reversed(old))
target = {}
for p, i in enumerate(range(lo, hi)):
    target[I[i]] = new[p]; target[J[n - 1 - i]] = COMP[new[p]]

tmpl = {}
for k in order:
    tmpl.setdefault(base(lines[res[k][0]]), k)
repl, nmut = {}, 0
for k, nb in target.items():
    ob = base(lines[res[k][0]])
    if ob == nb:
        continue
    nmut += 1
    atoms = {name(lines[i]): lines[i] for i in res[k]}
    t = {name(lines[i]): lines[i] for i in res[tmpl[nb]]}
    R, tr = kabsch(np.array([xyz(t[m]) for m in GLY[nb]]), np.array([xyz(atoms[m]) for m in GLY[ob]]))
    ref = lines[res[k][0]]
    out = [lines[i][:17] + f"{'D' + nb:>3}" + lines[i][20:] for i in res[k] if name(lines[i]) in BB]
    for m, l in t.items():
        if m not in BB:
            p = xyz(l) @ R.T + tr
            out.append(l[:17] + f"{'D' + nb:>3}" + ref[20:27] + l[27:30] + f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}" + l[54:])
    repl[k] = out

os.makedirs(a.out, exist_ok=True)
done, serial = set(), 0
with open(os.path.join(a.out, "dna.pdb"), "w", newline="\n") as f:
    for i, l in enumerate(lines):
        if not l.startswith("ATOM"):
            f.write(l + "\n"); continue
        key = (l[21], int(l[22:26]))
        if key in repl:
            if key in done:
                continue
            done.add(key); block = repl[key]
        else:
            block = [l]
        for b in block:
            serial += 1
            f.write(f"{b[:6]}{serial % 100000:5d}{b[11:]}\n")
shutil.copy(os.path.join(a.array, f"prot_{a.k}.pdb"), os.path.join(a.out, f"prot_{a.k}.pdb"))
with open(os.path.join(a.out, "fasta.txt"), "w", newline="\n") as f:
    f.write(f">source {os.path.basename(os.path.normpath(a.array))} nucleosome {a.k} window bp {lo}-{hi - 1}, strand I 5'->3'\n{old}\n")
    f.write(f">this array, same window, reversed about the dyad (reverse complement)\n{new}\n")

# check: read back
chk = {}
for l in open(os.path.join(a.out, "dna.pdb")):
    if l.startswith("ATOM") and name(l) == "C1'":
        chk[(l[21], int(l[22:26]))] = base(l)
sI = "".join(chk[k] for k in I); sJ = "".join(chk[k] for k in J)
assert sJ == "".join(COMP[c] for c in reversed(sI)), "strands not complementary after the flip"
assert sI[lo:hi] == new
src = "".join(base(lines[res[k][0]]) for k in I)
assert sI[:lo] == src[:lo] and sI[hi:] == src[hi:]
print(f"window bp {lo}-{hi - 1} ({hi - lo} bp): {nmut} / {2 * (hi - lo)} bases replaced; outside unchanged")
print(f"old {old[:15]}...{old[-15:]}\nnew {new[:15]}...{new[-15:]}")
