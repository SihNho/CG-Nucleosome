"""Inter-nucleosome contacts along macro.npy of one umbrella window (read-only analysis).
   python contacts2.py <window dir> [cutoff nm]"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
d = sys.argv[1]; cut = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
box = json.load(open(d + "/setup.json"))["box_nm"]
rec = []
for l in open(d + "/cg_macro.pdb"):
    if l.startswith("ATOM"):
        rec.append((l[12:16].strip(), l[17:20].strip(), l[21], int(l[22:26])))
N = len(rec); isp = np.array([r[0] == "CA" for r in rec])
runs = []; s = 0
for i in range(1, N + 1):
    if i == N or isp[i] != isp[s]:
        runs.append(("prot" if isp[s] else "dna", s, i)); s = i
print("layout:", runs)
pidx = np.where(isp)[0]; didx = np.where(~isp)[0]
NP = len(pidx) // 2; ND = len(didx) // 2
nuc = np.zeros(N, int); nuc[pidx[NP:]] = 1; nuc[didx[ND:]] = 1
# label: histone type + local residue, or DNA strand + nucleotide number counted within the strand
HL = [("H3", 135), ("H4", 102), ("H2A", 128), ("H2B", 122)] * 2
lab = [""] * N
for k in (0, 1):
    pi = pidx[k * NP:(k + 1) * NP]; o = 0
    for c, (h, n) in enumerate(HL):
        for j in range(n): lab[pi[o + j]] = f"{h}{'ab'[c // 4]}:{j + 1}"
        o += n
    di = didx[k * ND:(k + 1) * ND]; half = ND // 2
    for s_ in (0, 1):
        for j, i in enumerate(di[s_ * half:(s_ + 1) * half]):
            lab[i] = f"DNA{'IJ'[s_]}:{(j + 1) // 3 + 1}{rec[i][0]}"
TAIL = {"H3": 37, "H4": 23, "H2A": 15, "H2B": 30}
def cat(i):
    if not isp[i]:
        n = int(lab[i].split(":")[1].rstrip("PSATGCB"))
        return "DNAend" if (n <= 10 or n >= 138) else ("DNAouter" if (n <= 37 or n >= 111) else "DNAinner")
    h = lab[i].split(":")[0][:-1]; n = int(lab[i].split(":")[1])
    if n <= TAIL[h] or (h == "H2A" and n >= 119): return h + "tail"
    return "core"
cats = np.array([cat(i) for i in range(N)])
CEN = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]
csel = np.concatenate([np.arange(a - 1, b) for a, b in CEN])
X = np.load(d + "/macro.npy")
a = np.where(nuc == 0)[0]; b = np.where(nuc == 1)[0]
print(f"{d.rstrip('/').split('/')[-1]}: {len(X)} frames (every 0.5 ns), cutoff {cut} nm")
print("  t_ns  r_centre  min_dist  n_pairs  categories (nuc1-nuc2: pairs)")
tot = {}
for f in range(len(X)):
    x = X[f]
    c0 = x[pidx[:NP]][csel].mean(0); c1 = x[pidx[NP:]][csel].mean(0)
    dv = c1 - c0; dv -= box * np.round(dv / box); r = np.linalg.norm(dv)
    xa = x[a] % box; xb = x[b] % box
    ta = cKDTree(xa, boxsize=box); tb = cKDTree(xb, boxsize=box)
    md = tb.query(xa)[0].min()
    pr = ta.query_ball_tree(tb, cut)
    cnt = {}
    for i, js in enumerate(pr):
        for j in js:
            k = "-".join(sorted((cats[a[i]], cats[b[j]]))); cnt[k] = cnt.get(k, 0) + 1
    if f >= len(X) // 4:
        for k, v in cnt.items(): tot[k] = tot.get(k, 0) + v
    if f % 4 == 3 or f == len(X) - 1:
        print(f"  {0.5 * (f + 1):5.1f}  {r:7.2f}  {md:7.2f}  {sum(cnt.values()):6d}  " + ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda t: -t[1])[:5]))
nf = len(X) - len(X) // 4
print("  mean pairs per frame after first quarter:", ", ".join(f"{k}:{v / nf:.1f}" for k, v in sorted(tot.items(), key=lambda t: -t[1])))
# closest pairs in the last frame
x = X[-1]; xa = x[a] % box; xb = x[b] % box
dd, jj = cKDTree(xb, boxsize=box).query(xa)
o = np.argsort(dd)[:12]
print("  last frame closest pairs:", "; ".join(f"{lab[a[i]]}~{lab[b[jj[i]]]} {dd[i]:.2f}" for i in o))
