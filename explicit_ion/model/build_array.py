"""All-atom starting model of N nucleosomes joined by straight B-DNA linkers, as input for the explicit-ion CG model.

  python build_array.py <template dna pdb (147 bp, chains I/J)> <histone pdb> <linker sequence> <N> <outdir> [twist deg/bp]

The template nucleosome (DNA + histones, same frame) is copied N times. Each linker is ideal B-DNA (PyMOL fnab),
retwisted, and joined by superposing K_OVL overlapping base pairs onto the nucleosomal DNA ends (same procedure as
build/build_tetranucleosome.py). Output: <outdir>/dna.pdb (one duplex, chains I and J), <outdir>/prot_<k>.pdb.
"""
import sys, os, copy
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT")), "build"))
from build_tetranucleosome import kabsch, fnab, retwist, fitxyz, move, res, BB, COMP, RENAME

dna_pdb, prot_pdb, linker, N, out = sys.argv[1], sys.argv[2], sys.argv[3].upper(), int(sys.argv[4]), sys.argv[5]
TWIST = float(sys.argv[6]) if len(sys.argv) > 6 else 34.3
K = 5; LK = len(linker); CLASH = 2.5
os.makedirs(out, exist_ok=True)

def read_chain(path, chain):
    d = {}
    for l in open(path):
        if l.startswith("ATOM") and l[21] == chain:
            k = int(l[22:26])
            if k not in d:
                d[k] = res(l[17:20].strip(), k, {})
            nm = l[12:16].strip()
            d[k]["atoms"][RENAME.get(nm, nm)] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return [d[k] for k in sorted(d)]

tI, tJ = read_chain(dna_pdb, "I"), read_chain(dna_pdb, "J")
assert len(tI) == 147 and len(tJ) == 147
core = "".join(r["resn"][-1] for r in tI)
assert "".join(r["resn"][-1] for r in tJ) == "".join(COMP[c] for c in reversed(core)), "template strands not complementary"
prot_lines = [l for l in open(prot_pdb) if l.startswith(("ATOM", "TER"))]
pxyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in prot_lines if l.startswith("ATOM")])

lA, lB = fnab(core[-K:] + linker + core[:K]); L = len(lA)
a0, rise, a1 = retwist(lA, lB, TWIST)
print(f"core 147 bp from template; linker {LK} bp {linker}; fnab twist {a0:.2f} -> {a1:.2f} deg/bp, rise {rise:.2f} A")

ncps = [dict(I=copy.deepcopy(tI), J=copy.deepcopy(tJ), R=np.eye(3), t=np.zeros(3))]
links = []
for n in range(N - 1):
    u = ncps[-1]
    P = fitxyz(lA[:K] + [lB[L - 1 - j] for j in range(K)])
    Q = fitxyz(u["I"][147 - K:] + [u["J"][146 - (147 - K + j)] for j in range(K)])
    R, t, r1 = kabsch(P, Q)
    A, B = move(lA, R, t), move(lB, R, t)
    P = fitxyz(tI[:K] + [tJ[146 - j] for j in range(K)])
    Q = fitxyz(A[K + LK:] + [B[L - 1 - (K + LK + j)] for j in range(K)])
    R, t, r2 = kabsch(P, Q)
    v = dict(I=move(tI, R, t), J=move(tJ, R, t), R=R, t=t)
    for tgt, src in ((v["I"][0], A[K + LK]), (u["J"][0], B[K + LK])):       # 5' phosphates missing at the template ends
        for nm in ("P", "OP1", "OP2"):
            if nm not in tgt["atoms"]:
                tgt["atoms"][nm] = src["atoms"][nm].copy()
    links.append(dict(A=A[K:K + LK], B=B[K:K + LK])); ncps.append(v)
    if max(r1, r2) > 1.0:
        print(f"junction {n + 1}: overlap fit RMSD {r1:.2f}, {r2:.2f} A")

sI, sJ = [], []
for n in range(N):
    sI += ncps[n]["I"]
    if n < N - 1: sI += links[n]["A"]
for n in reversed(range(N)):
    sJ += ncps[n]["J"]
    if n > 0: sJ += links[n - 1]["B"]
for s in (sI, sJ):
    for nm in ("P", "OP1", "OP2"):
        s[0]["atoms"].pop(nm, None)
    s[:] = [dict(r, atoms={a: r["atoms"][a] for a in BB if a in r["atoms"]} | {a: x for a, x in r["atoms"].items() if a not in BB}) for r in s]
target = (core + linker) * (N - 1) + core
assert "".join(r["resn"][-1] for r in sI) == target and "".join(r["resn"][-1] for r in sJ) == "".join(COMP[c] for c in reversed(target))
for name, s in (("I", sI), ("J", sJ)):
    d = np.array([np.linalg.norm(s[i + 1]["atoms"]["P"] - s[i]["atoms"]["O3'"]) for i in range(len(s) - 1)])
    print(f"strand {name}: {len(s)} nt, O3'-P bond min {d.min():.2f} max {d.max():.2f} A, outliers (>0.25 A off): {int((abs(d - 1.6) > 0.25).sum())}")

serial = 0
with open(f"{out}/dna.pdb", "w") as f:
    for chain, s in (("I", sI), ("J", sJ)):
        for i, r in enumerate(s):
            for nm, x in r["atoms"].items():
                serial += 1
                an = f" {nm:<3s}" if len(nm) < 4 else nm
                f.write(f"ATOM  {serial % 100000:5d} {an} {r['resn']:>3s} {chain}{(i + 1) % 10000:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {nm[0]:>2s}\n")
        f.write("TER\n")
    f.write("END\n")
cen = []
for k, u in enumerate(ncps):
    x = pxyz @ u["R"].T + u["t"]; cen.append(x.mean(0)); i = 0
    with open(f"{out}/prot_{k}.pdb", "w") as f:
        for l in prot_lines:
            if l.startswith("ATOM"):
                l = f"{l[:30]}{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}{l[54:]}"; i += 1
            f.write(l)
        f.write("END\n")
open(f"{out}/fasta.txt", "w").write(f">array {N} x (147 + {LK}) core then linker, strand I 5->3\n{core}\n{linker}\n")

# geometry report
xyz = lambda rs: np.array([x for r in rs for x in r["atoms"].values()])
unit = [np.vstack([xyz(u["I"] + u["J"]), pxyz @ u["R"].T + u["t"]]) for u in ncps]
lk = [xyz(l["A"] + l["B"]) for l in links]
cen = np.array(cen)
print("centre distances (nm) i,i+1:", " ".join(f"{np.linalg.norm(cen[i + 1] - cen[i]) / 10:.1f}" for i in range(N - 1)))
print("centre distances (nm) i,i+2:", " ".join(f"{np.linalg.norm(cen[i + 2] - cen[i]) / 10:.1f}" for i in range(N - 2)))
trees = [cKDTree(u) for u in unit]; bad = 0
for i in range(N):
    for j in range(i + 1, N):
        nc = trees[i].count_neighbors(trees[j], CLASH)
        if nc:
            bad += nc; print(f"  clash NCP{i + 1}-NCP{j + 1}: {nc} atom pairs < {CLASH} A")
    for m, lx in enumerate(lk):
        if m in (i - 1, i): continue
        nc = trees[i].count_neighbors(cKDTree(lx), CLASH)
        if nc:
            bad += nc; print(f"  clash NCP{i + 1}-linker{m + 1}: {nc} atom pairs")
    for m, lx in enumerate(lk):
        if m in (i - 1, i):
            nc = cKDTree(pxyz @ ncps[i]["R"].T + ncps[i]["t"]).count_neighbors(cKDTree(lx), CLASH)
            if nc:
                bad += nc; print(f"  clash NCP{i + 1} histones-own linker{m + 1}: {nc} atom pairs")
allx = np.vstack(unit + lk)
print(f"total clashing pairs {bad}; bounding sphere diameter {np.linalg.norm(allx - allx.mean(0), axis=1).max() * 2 / 10:.1f} nm; "
      f"end-to-end NCP1-NCP{N} {np.linalg.norm(cen[-1] - cen[0]) / 10:.1f} nm; atoms DNA {serial}")
