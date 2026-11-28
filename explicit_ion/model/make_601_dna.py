"""Thread the Widom 601 147-bp sequence onto the DNA path of the authors' 1KX5 nucleosome (bases replaced,
sugar-phosphate backbone kept).   python make_601_dna.py <in dna pdb> <fasta> <out pdb>

Strand I (5'->3') receives the 601 sequence as written in the fasta (first 147 nt); strand J its reverse complement.
Base templates are taken from the input PDB itself (first residue of each type), fitted on C1' and three ring atoms.
"""
import sys
import numpy as np

BB = {"P", "OP1", "OP2", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}
GLY = {"A": ["C1'", "N9", "C4", "C8"], "G": ["C1'", "N9", "C4", "C8"], "T": ["C1'", "N1", "C2", "C6"], "C": ["C1'", "N1", "C2", "C6"]}
COMP = {"A": "T", "T": "A", "G": "C", "C": "G"}


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


src, fasta, out = sys.argv[1:4]
core = "".join(l.strip() for l in open(fasta) if not l.startswith(">"))[:147]
assert len(core) == 147 and set(core) <= set("ATGC")
res, order = {}, []
for l in open(src):
    if l.startswith("ATOM"):
        key = (l[21], l[22:27])
        if key not in res:
            res[key] = []; order.append(key)
        res[key].append(l)
chains = {}
for k in order:
    chains.setdefault(k[0], []).append(k)
assert sorted(chains) == ["I", "J"] and all(len(v) == 147 for v in chains.values()), {c: len(v) for c, v in chains.items()}
base_of = lambda k: res[k][0][17:20].strip()[-1]
xyz = lambda l: np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
name = lambda l: l[12:16].strip()
tmpl = {}
for k in order:
    tmpl.setdefault(base_of(k), k)
target = {("I", m): core[m] for m in range(147)}
target.update({("J", m): COMP[core[146 - m]] for m in range(147)})
nmut, lines = 0, []
for c in ("I", "J"):
    for m, k in enumerate(chains[c]):
        old, new = base_of(k), target[(c, m)]
        atoms = {name(l): l for l in res[k]}
        if old == new:
            lines += res[k]; continue
        nmut += 1
        t = {name(l): l for l in res[tmpl[new]]}
        R, tr = kabsch(np.array([xyz(t[n]) for n in GLY[new]]), np.array([xyz(atoms[n]) for n in GLY[old]]))
        for l in res[k]:
            if name(l) in BB:
                lines.append(l[:17] + f"{'D' + new:>3}" + l[20:])
        for n, l in t.items():
            if n not in BB:
                p = xyz(l) @ R.T + tr
                ref = res[k][0]
                lines.append(l[:17] + f"{'D' + new:>3}" + ref[20:27] + l[27:30] + f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}" + l[54:])
with open(out, "w") as f:
    for i, l in enumerate(lines):
        f.write(l[:6] + f"{i + 1:5d}" + l[11:])
    f.write("END\n")
seq = {c: "" for c in "IJ"}
for l in lines:
    if name(l) == "C1'":
        seq[l[21]] += l[17:20].strip()[-1]
assert seq["I"] == core and seq["J"] == "".join(COMP[b] for b in reversed(core))
print(f"601 threaded: {nmut} / 294 bases replaced; strand I = {seq['I'][:12]}...{seq['I'][-8:]}")
