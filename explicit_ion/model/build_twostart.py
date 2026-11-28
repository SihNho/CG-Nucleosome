"""Folded two-start start structure for the N x 167 array, from the 1ZBB tetranucleosome (Schalch et al. 2005).

  python build_twostart.py <1ZBB.pdb> <template dna pdb (147 bp, chains I/J)> <histone pdb> <linker seq> <N> <outdir> [mode]

1. The template nucleosome (same histones + 147-bp 601 DNA as in build_array.py) is superposed on the nucleosomes of the
   1ZBB tetranucleosome (asymmetric unit N1, N2 and their images under the crystal two-fold) using histone CA atoms; the
   orientation (which DNA end is the entry) is taken from the direction of the crystal DNA path.
2. The fibre is continued by repeating the dinucleosome (N1, N2) with the screw T that carries N1 onto N3 (mode "13"),
   or that carries (N1, N2) onto (N3, N4) as one body (mode "pair").
3. Each 20-bp linker is ideal B-DNA superposed on the exit of nucleosome k; the mismatch that remains at the entry of
   nucleosome k+1 is spread evenly over the linker base-pair steps (screw interpolation), after choosing the linker twist
   that makes this mismatch smallest. Output as build_array.py: dna.pdb (chains I, J), prot_<k>.pdb, fasta.txt.
"""
import sys, os, copy
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import logm, expm
sys.path.insert(0, os.path.join(os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT")), "build"))
from build_tetranucleosome import kabsch, fnab, retwist, fitxyz, move, res, BB, COMP, RENAME

zbb, dna_pdb, prot_pdb, linker, N, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].upper(), int(sys.argv[5]), sys.argv[6]
MODE = sys.argv[7] if len(sys.argv) > 7 else "13"
K = 5; LK = len(linker); CLASH = 2.5
os.makedirs(out, exist_ok=True)

def read_chain(path, chain):
    d = {}
    for l in open(path):
        if l.startswith("ATOM") and l[21] == chain:
            k = int(l[22:26])
            if k not in d: d[k] = res(l[17:20].strip(), k, {})
            nm = l[12:16].strip()
            d[k]["atoms"][RENAME.get(nm, nm)] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return [d[k] for k in sorted(d)]
def ca(path):
    d = {}
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            d[(l[21], int(l[22:26]))] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return d
def M4(R, t):
    m = np.eye(4); m[:3, :3] = R; m[:3, 3] = t; return m
def ap(m, x): return x @ m[:3, :3].T + m[:3, 3]

tI, tJ = read_chain(dna_pdb, "I"), read_chain(dna_pdb, "J")
assert len(tI) == 147 and len(tJ) == 147
core = "".join(r["resn"][-1] for r in tI)
prot_lines = [l for l in open(prot_pdb) if l.startswith(("ATOM", "TER"))]
pxyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in prot_lines if l.startswith("ATOM")])
tca = ca(prot_pdb)
tP = np.array([r["atoms"]["P"] for r in tI if "P" in r["atoms"]]); tPi = [i for i, r in enumerate(tI) if "P" in r["atoms"]]

# --- 1ZBB tetranucleosome: asymmetric unit + two-fold image ---
S = M4(np.diag([-1.0, 1.0, -1.0]), np.array([127.675, 0.0, 237.126]))
zca = ca(zbb)
zI = np.array([r["atoms"]["P"] for r in read_chain(zbb, "I") if "P" in r["atoms"]])
zJ = np.array([r["atoms"]["P"] for r in read_chain(zbb, "J") if "P" in r["atoms"]])
print(f"1ZBB: chain I {len(zI)} P, chain J {len(zJ)} P; end of chain I to its two-fold image: 5' end "
      f"{np.linalg.norm(zI[0] - ap(S, zJ[-1:])[0]):.1f} A (to image J 3' end), 3' end {np.linalg.norm(zI[-1] - ap(S, zJ[:1])[0]):.1f} A (to image J 5' end)")
SWAP = dict(zip("ABCDEFGH", "EFGHABCD"))
CORE = {"A": (44, 135), "B": (24, 102), "C": (16, 118), "D": (34, 122)}      # histone-fold regions used for fitting
CORE.update({SWAP[c]: v for c, v in list(CORE.items())})
incore = lambda c, r: CORE[c][0] <= r <= CORE[c][1]
# pseudo-dyad of the template nucleosome: superposes it on itself with the two copies of each histone exchanged
P = np.array([x for (c, r), x in tca.items() if incore(c, r)]); Q = np.array([tca[(SWAP[c], r)] for (c, r) in tca if incore(c, r)])
R, t, rms = kabsch(P, Q); DY = M4(R, t)
print(f"template pseudo-dyad: CA rmsd {rms:.2f} A over {len(P)}, rotation {np.degrees(np.arccos((np.trace(R) - 1) / 2)):.1f} deg")
def place(chains, sym, path, name):
    """Template -> crystal octamer (chains = 8 chain ids in template order A..H), optionally through the two-fold;
    of the two dyad-related orientations take the one whose strand I runs 5'->3' along `path`."""
    P, Q = [], []
    for tc, zc in zip("ABCDEFGH", chains):
        for (c, r), x in tca.items():
            if c == tc and incore(c, r) and (zc, r) in zca:
                P.append(x); Q.append(zca[(zc, r)] if sym is None else ap(sym, zca[(zc, r)][None])[0])
    R, t, rms = kabsch(np.array(P), np.array(Q))
    tree = cKDTree(path); best = None
    for flip in (False, True):
        m = M4(R, t) @ (DY if flip else np.eye(4))
        d, idx = tree.query(ap(m, tP)); near = d < 6.0
        slope = np.polyfit(np.array(tPi)[near], idx[near], 1)[0] if near.sum() > 20 else 0.0
        print(f"   {name} flip {flip}: CA rmsd {rms:.2f} A over {len(P)}; strand I P within 6 A of path {int(near.sum())}/{len(tP)}, "
              f"median {np.median(d):.1f} A, path index {idx[near][0] if near.any() else -1}..{idx[near][-1] if near.any() else -1}, slope {slope:+.2f}")
        if best is None or slope > best[1]: best = (m, slope, int(idx[near][0]) if near.any() else -1)
    assert best[1] > 0.8, "no orientation follows the crystal DNA direction"
    return best[0], best[2]
# continuous strand through the tetranucleosome: image of chain J (5'->3'), then chain I (5'->3'); their ends meet at the two-fold
pathS, pathA = ap(S, zJ), zI
cand = [place("abcdefgh", S, pathS, "S(a-h)"), place("ABCDEFGH", S, pathS, "S(A-H)"),
        place("ABCDEFGH", None, pathA, "A-H"), place("abcdefgh", None, pathA, "a-h")]
img = sorted(cand[:2], key=lambda c: c[1]); au = sorted(cand[2:], key=lambda c: c[1])
Ms = [c[0] for c in img + au]
print("path indices of the core starts (image strand, then chain I):", [c[1] for c in img + au])
cen4 = np.array([ap(m, pxyz).mean(0) for m in Ms])
print("tetranucleosome centre distances (A): 1-2 %.1f  2-3 %.1f  3-4 %.1f  1-3 %.1f  2-4 %.1f  1-4 %.1f" % tuple(
    np.linalg.norm(cen4[a] - cen4[b]) for a, b in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3))))

if MODE in ("13", "reg") or MODE.startswith("dih"):
    T = Ms[2] @ np.linalg.inv(Ms[0])
else:
    X = np.vstack([ap(Ms[0], pxyz), ap(Ms[1], pxyz)]); Y = np.vstack([ap(Ms[2], pxyz), ap(Ms[3], pxyz)])
    R, t, rms = kabsch(X, Y); T = M4(R, t); print(f"pair screw: rmsd of (N1,N2)->(N3,N4) {rms:.1f} A")
ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
ax = np.array([T[2, 1] - T[1, 2], T[0, 2] - T[2, 0], T[1, 0] - T[0, 1]]); ax /= np.linalg.norm(ax)
print(f"screw T ({MODE}): rotation {ang:.1f} deg, rise along axis {T[:3, 3] @ ax:.1f} A")
place_m = []
if MODE == "reg":
    # regular fibre: one screw U per nucleosome with U^2 = T (rotation (angle + 360)/2 about the same axis, half the rise),
    # so that every i,i+2 pair is stacked exactly like N1-N3 of the crystal and all linkers are equivalent
    Rt = T[:3, :3]; th = np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1)); d = T[:3, 3] @ ax
    c0 = np.linalg.lstsq(np.eye(3) - Rt, T[:3, 3] - d * ax, rcond=None)[0]
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    best = None
    for half in ((th + 2 * np.pi) / 2, (th - 2 * np.pi) / 2):
        R1 = np.eye(3) + np.sin(half) * Kx + (1 - np.cos(half)) * Kx @ Kx
        U = M4(R1, c0 - R1 @ c0 + d / 2 * ax)
        dev = np.sqrt(((ap(U @ Ms[0], pxyz) - ap(Ms[1], pxyz)) ** 2).sum(1).mean())
        print(f"   U with rotation {np.degrees(half):.1f} deg, rise {d / 2:.1f} A: U^2 - T residual {np.abs(U @ U - T).max():.1e}; rmsd of U(N1) from crystal N2 {dev:.1f} A")
        if best is None or dev < best[1]: best = (U, dev)
    U = best[0]
    for k in range(N): place_m.append(np.linalg.matrix_power(U, k) @ Ms[0])
elif MODE.startswith("dih"):
    # dihedral fibre: odd stack N1, N3 = T N1, ... as in the crystal; even stack = image of the odd stack under a two-fold
    # S* whose axis is perpendicular to and intersects the screw axis of T (then S* T S*^-1 = T^-1 and both stacks have
    # exactly the crystal N1-N3 stacking). S* is the crystal two-fold S moved the least to satisfy this, optionally
    # turned by dbeta (deg) about the screw axis and shifted by dz (A) along it:  mode "dih" or "dih:<dbeta>:<dz>".
    Rt = T[:3, :3]; d = T[:3, 3] @ ax
    c0 = np.linalg.lstsq(np.eye(3) - Rt, T[:3, 3] - d * ax, rcond=None)[0]
    sdir = np.array([0.0, 1.0, 0.0]); spt = np.array([127.675 / 2, 0.0, 237.126 / 2])
    s1 = sdir - (sdir @ ax) * ax; tilt = np.degrees(np.arcsin(abs(sdir @ ax))); s1 /= np.linalg.norm(s1)
    w = spt - c0; nrm = np.cross(ax, sdir); gap = abs(w @ nrm) / np.linalg.norm(nrm)
    A2 = np.array([[ax @ ax, -(ax @ sdir)], [ax @ sdir, -(sdir @ sdir)]]); z, _ = np.linalg.solve(A2, np.array([w @ ax, w @ sdir]))
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    def twofold(dbeta, dz):
        b = np.radians(dbeta)
        s2 = (np.eye(3) + np.sin(b) * Kx + (1 - np.cos(b)) * Kx @ Kx) @ s1; p = c0 + (z + dz) * ax
        Rs = 2 * np.outer(s2, s2) - np.eye(3); return M4(Rs, p - Rs @ p)
    if MODE == "dihopt":                                  # two-fold that brings N2* closest to the crystal N2
        ref = ap(Ms[1], pxyz[::20]); sub = pxyz[::20]
        grid = [(np.sqrt(((ap(twofold(bb, zz) @ Ms[2] @ DY, sub) - ref) ** 2).sum(1).mean()), bb, zz)
                for bb in np.arange(-90, 90.1, 2.0) for zz in np.arange(-60, 60.1, 2.0)]
        _, dbeta, dz = min(grid)
    else:
        dbeta, dz = (float(v) for v in MODE.split(":")[1:3]) if ":" in MODE else (0.0, 0.0)
    Sst = twofold(dbeta, dz)
    rad = np.linalg.norm((cen4[0] - c0) - ((cen4[0] - c0) @ ax) * ax)
    print(f"screw axis passes {rad:.0f} A from the centre of N1")
    print(f"crystal two-fold vs screw axis: {tilt:.1f} deg from perpendicular, axes pass {gap:.1f} A apart; adjusted two-fold: dbeta {dbeta}, dz {dz}; "
          f"S* T S*^-1 T residual {np.abs(Sst @ T @ np.linalg.inv(Sst) @ T - np.eye(4)).max():.1e}")
    M2s = Sst @ Ms[2] @ DY                               # N2* = S*(N3), turned by the nucleosome pseudo-dyad to keep the DNA direction
    print(f"   rmsd of N2* from crystal N2 {np.sqrt(((ap(M2s, pxyz) - ap(Ms[1], pxyz)) ** 2).sum(1).mean()):.1f} A")
    for k in range(N):
        place_m.append(np.linalg.matrix_power(T, k // 2) @ (Ms[0] if k % 2 == 0 else M2s))
elif MODE in ("tetraA", "tetraB"):
    # tetranucleosome repeat with the next tetranucleosome stacked exactly on the odd (A) or even (B) stack
    T13 = Ms[2] @ np.linalg.inv(Ms[0]); T24 = Ms[3] @ np.linalg.inv(Ms[1])
    V = T13 @ T13 if MODE == "tetraA" else T24 @ T24
    for k in range(N): place_m.append(np.linalg.matrix_power(V, k // 4) @ Ms[k % 4])
elif MODE == "tetra":
    # tetranucleosome repeat: the crystal tetranucleosome N1..N4 as it is; the next one is placed by the rigid motion V
    # that best puts its N1, N2 where they would stack on N3, N4 exactly as N3 stacks on N1 and N4 on N2 in the crystal.
    T13 = Ms[2] @ np.linalg.inv(Ms[0]); T24 = Ms[3] @ np.linalg.inv(Ms[1])
    X = np.vstack([ap(Ms[0], pxyz), ap(Ms[1], pxyz)]); Y = np.vstack([ap(T13 @ Ms[2], pxyz), ap(T24 @ Ms[3], pxyz)])
    R, t, rms = kabsch(X, Y); V = M4(R, t)
    print(f"tetranucleosome step V: rmsd from exact crystal-like stacking on N3 and N4 {rms:.1f} A; rotation "
          f"{np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))):.1f} deg")
    for k in range(N): place_m.append(np.linalg.matrix_power(V, k // 4) @ Ms[k % 4])
else:
    for k in range(N):
        m = np.linalg.matrix_power(T, k // 2) @ Ms[k % 2]; place_m.append(m)
ncps = [dict(I=move(tI, m[:3, :3], m[:3, 3]), J=move(tJ, m[:3, :3], m[:3, 3]), R=m[:3, :3], t=m[:3, 3]) for m in place_m]

# --- linkers with closure ---
def bp_fit(Is, Js): return fitxyz(Is + Js)
def linker_try(u, v, tw):
    lA, lB = fnab(core[-K:] + linker + core[:K]); L = len(lA)
    retwist(lA, lB, tw)
    P = fitxyz(lA[:K] + [lB[L - 1 - j] for j in range(K)])
    Q = fitxyz(u["I"][147 - K:] + [u["J"][146 - (147 - K + j)] for j in range(K)])
    R, t, r1 = kabsch(P, Q); A, B = move(lA, R, t), move(lB, R, t)
    P = fitxyz(A[K + LK:] + [B[L - 1 - (K + LK + j)] for j in range(K)])
    Q = fitxyz(v["I"][:K] + [v["J"][146 - j] for j in range(K)])
    R, t, r2 = kabsch(P, Q)
    shift = np.linalg.norm((P @ R.T + t).mean(0) - P.mean(0)); rot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return A, B, M4(R, t), shift, rot, P.mean(0)
links = []
for n in range(N - 1):
    u, v = ncps[n], ncps[n + 1]
    NT = 4 if MODE.startswith("tetra") else 2
    if n < NT:
        scan = [(linker_try(u, v, tw)[3:5], tw) for tw in np.arange(28.0, 40.01, 0.25)]
        sc = [s[0][0] + s[0][1] / 10 for s in scan]; tw = scan[int(np.argmin(sc))][1]
        print(f"linker type {n + 1}: best twist {tw:.2f} deg/bp; mismatch at the far end before closure: shift {scan[int(np.argmin(sc))][0][0]:.1f} A, rotation {scan[int(np.argmin(sc))][0][1]:.1f} deg"
              f"   (at 34.3: shift {[s for s in scan if abs(s[1] - 34.25) < 0.01][0][0][0]:.1f} A, rot {[s for s in scan if abs(s[1] - 34.25) < 0.01][0][0][1]:.1f} deg)")
        tws = tws + [tw] if n else [tw]
    A0, B0, D, shift, rot, _ = linker_try(u, v, tws[n % NT]); L = len(A0); ns = LK + 1
    # uniform superhelical path: every base-pair step gets the same rigid transform W, with W^ns = D Bs^ns, where Bs is
    # the ideal step and D the mismatch at the far end. Of the ns-th roots take the one giving the best backbone bonds.
    mid = L // 2
    Rb, tb, _ = kabsch(fitxyz([A0[mid], B0[L - 1 - mid]]), fitxyz([A0[mid + 1], B0[L - 2 - mid]])); Bs = M4(Rb, tb)
    # The mismatch D is removed by bending/twisting the helix AXIS uniformly: base pair s is moved by C_s = Wp^s P^-s,
    # where P is the translation by one rise along the ideal helix axis and Wp = (D P^ns)^(1/ns) (principal root:
    # a small rotation per step about an axis through the current base pair, so no shear between neighbours).
    Rb_ang = np.arccos(np.clip((np.trace(Rb) - 1) / 2, -1, 1))
    hax = np.array([Rb[2, 1] - Rb[1, 2], Rb[0, 2] - Rb[2, 0], Rb[1, 0] - Rb[0, 1]]); hax /= np.linalg.norm(hax)
    Pm = M4(np.eye(3), (tb @ hax) * hax)
    Wp = expm(logm(D @ np.linalg.matrix_power(Pm, ns)).real / ns).real
    A, B = copy.deepcopy(A0), copy.deepcopy(B0)
    Pi = np.linalg.inv(Pm)
    for j in range(L):                                    # base pair j: A[j] with B[L-1-j]
        s = min(ns, max(0, j - (K - 1)))                  # last core bp of nucleosome k stays, first core bp of k+1 gets D
        H = np.linalg.matrix_power(Wp, s) @ np.linalg.matrix_power(Pi, s)
        for r in (A[j], B[L - 1 - j]):
            for kq in r["atoms"]: r["atoms"][kq] = ap(H, r["atoms"][kq][None])[0]
    dev = max(abs(np.linalg.norm(s2[i + 1]["atoms"]["P"] - s2[i]["atoms"]["O3'"]) - 1.6) for s2 in (A, B) for i in range(L - 1))
    if n < NT:
        wang = np.degrees(np.arccos(np.clip((np.trace(Wp[:3, :3]) - 1) / 2, -1, 1)))
        print(f"   linker type {n + 1}: ideal step {np.degrees(Rb_ang):.2f} deg, rise {tb @ hax:.2f} A; axis correction per step {wang:.2f} deg, "
              f"{np.linalg.norm(Wp[:3, 3] - Pm[:3, 3]):.2f} A; largest O3'-P deviation inside the linker {dev:.2f} A; closure residual {np.abs(H - D).max():.1e}")
    for tgt, src in ((v["I"][0], A[K + LK]), (u["J"][0], B[K + LK])):
        for nm in ("P", "OP1", "OP2"):
            if nm not in tgt["atoms"]: tgt["atoms"][nm] = src["atoms"][nm].copy()
    links.append(dict(A=A[K:K + LK], B=B[K:K + LK]))

sI, sJ = [], []
for n in range(N):
    sI += ncps[n]["I"]
    if n < N - 1: sI += links[n]["A"]
for n in reversed(range(N)):
    sJ += ncps[n]["J"]
    if n > 0: sJ += links[n - 1]["B"]
for s in (sI, sJ):
    for nm in ("P", "OP1", "OP2"): s[0]["atoms"].pop(nm, None)
    s[:] = [dict(r, atoms={a: r["atoms"][a] for a in BB if a in r["atoms"]} | {a: x for a, x in r["atoms"].items() if a not in BB}) for r in s]
target = (core + linker) * (N - 1) + core
assert "".join(r["resn"][-1] for r in sI) == target and "".join(r["resn"][-1] for r in sJ) == "".join(COMP[c] for c in reversed(target))
for name, s in (("I", sI), ("J", sJ)):
    d = np.array([np.linalg.norm(s[i + 1]["atoms"]["P"] - s[i]["atoms"]["O3'"]) for i in range(len(s) - 1)])
    w = np.where(abs(d - 1.6) > 0.25)[0]
    print(f"strand {name}: {len(s)} nt, O3'-P bond min {d.min():.2f} max {d.max():.2f} A, outliers (>0.25 A off): {len(w)}  at {list(w[:12])}")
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
open(f"{out}/fasta.txt", "w").write(f">two-start array {N} x (147 + {LK}) core then linker, strand I 5->3\n{core}\n{linker}\n")

# --- geometry report ---
xyz = lambda rs: np.array([x for r in rs for x in r["atoms"].values()])
unit = [np.vstack([xyz(u["I"] + u["J"]), pxyz @ u["R"].T + u["t"]]) for u in ncps]
lk = [xyz(l["A"] + l["B"]) for l in links]
cen = np.array(cen)
print("centre distances (nm) i,i+1:", " ".join(f"{np.linalg.norm(cen[i + 1] - cen[i]) / 10:.1f}" for i in range(N - 1)))
print("centre distances (nm) i,i+2:", " ".join(f"{np.linalg.norm(cen[i + 2] - cen[i]) / 10:.1f}" for i in range(N - 2)))
# nucleosome axis = normal of the DNA superhelix plane (smallest principal axis of the core DNA P atoms)
axes = []
for u in ncps:
    p = np.array([r["atoms"]["P"] for r in u["I"][20:127] + u["J"][20:127] if "P" in r["atoms"]])
    axes.append(np.linalg.svd(p - p.mean(0))[2][2])
print("i,i+2: angle between nucleosome axes (deg) / offset perpendicular to the axis (A):",
      " ".join(f"{np.degrees(np.arccos(abs(axes[i] @ axes[i + 2]))):.0f}/{np.linalg.norm((cen[i + 2] - cen[i]) - ((cen[i + 2] - cen[i]) @ axes[i]) * axes[i]):.0f}" for i in range(N - 2)))
trees = [cKDTree(u) for u in unit]; bad = 0; rows = []
pr = [pxyz @ u["R"].T + u["t"] for u in ncps]
for i in range(N):
    for j in range(i + 1, N):
        nc = trees[i].count_neighbors(trees[j], CLASH)
        if nc: bad += nc; rows.append(f"NCP{i + 1}-NCP{j + 1}:{nc}")
    for m, lx in enumerate(lk):
        nc = (trees[i] if m not in (i - 1, i) else cKDTree(pr[i])).count_neighbors(cKDTree(lx), CLASH)
        if nc: bad += nc; rows.append(f"NCP{i + 1}{'' if m not in (i - 1, i) else ' histones'}-linker{m + 1}:{nc}")
for a in range(len(lk)):
    for b in range(a + 1, len(lk)):
        nc = cKDTree(lk[a]).count_neighbors(cKDTree(lk[b]), CLASH)
        if nc: bad += nc; rows.append(f"linker{a + 1}-linker{b + 1}:{nc}")
print("clashing atom pairs (< 2.5 A):", "; ".join(rows[:14]) + (" ..." if len(rows) > 14 else "") if rows else "none")
# the same split into rigid parts (histone folds + core DNA) and flexible parts (histone tails); CA / P level contacts too
flex = np.array([not incore(l[21], int(l[22:26])) for l in prot_lines if l.startswith("ATOM")])
isfl = [np.concatenate([np.zeros(len(u_) - len(flex), bool), flex]) for u_ in unit]
rr = rf = 0; worst = []
for i in range(N):
    for j in range(i + 1, N):
        pairs = trees[i].query_ball_tree(trees[j], CLASH)
        a = np.array([(p, q) for p, qs in enumerate(pairs) for q in qs], dtype=int).reshape(-1, 2)
        if len(a):
            r_ = int((~isfl[i][a[:, 0]] & ~isfl[j][a[:, 1]]).sum()); rr += r_; rf += len(a) - r_
            if r_: worst.append(f"NCP{i + 1}-NCP{j + 1}:{r_}")
print(f"nucleosome-nucleosome clashes: rigid-rigid {rr} ({'; '.join(worst[:8])}), involving a histone tail {rf}")
# coarse-grained level (what the model sees): rigid histone-fold CA and core-DNA P of different nucleosomes
caf = np.array([l[12:16].strip() == "CA" and incore(l[21], int(l[22:26])) for l in prot_lines if l.startswith("ATOM")])
cgc = [pr[i][caf] for i in range(N)]
cgp = [np.array([r["atoms"]["P"] for r in u["I"] + u["J"] if "P" in r["atoms"]]) for u in ncps]
rows = []
for i in range(N):
    for j in range(i + 1, N):
        a = cKDTree(cgc[i]).count_neighbors(cKDTree(cgc[j]), 4.5)
        b = cKDTree(cgc[i]).count_neighbors(cKDTree(cgp[j]), 5.7) + cKDTree(cgp[i]).count_neighbors(cKDTree(cgc[j]), 5.7)
        c = cKDTree(cgp[i]).count_neighbors(cKDTree(cgp[j]), 6.0)
        dmin = cKDTree(cgc[i]).query(cgc[j])[0].min()
        if a + b + c or dmin < 8: rows.append(f"NCP{i + 1}-{j + 1}: CA-CA<4.5 {a}, CA-P<5.7 {b}, P-P<6 {c}, closest CA-CA {dmin:.1f}")
print("coarse-grained overlaps between rigid cores:\n   " + "\n   ".join(rows[:8]))
allx = np.vstack(unit + lk)
print(f"total clashing pairs {bad}; bounding sphere diameter {np.linalg.norm(allx - allx.mean(0), axis=1).max() * 2 / 10:.1f} nm; "
      f"extent {np.round((allx.max(0) - allx.min(0)) / 10, 1)} nm; end-to-end NCP1-NCP{N} {np.linalg.norm(cen[-1] - cen[0]) / 10:.1f} nm; atoms DNA {serial}")
