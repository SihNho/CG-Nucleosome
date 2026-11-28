"""Build an all-heavy-atom starting model of a 4 x 601 nucleosome array (NRL 197, 738 bp).

Template : PDB 1KX5 (X. laevis octamer with full tails, 147 bp DNA)
DNA      : 1KX5 DNA bases replaced by the Widom 601 core sequence (backbone kept)
Linkers  : 50 bp ideal B-DNA (PyMOL fnab), retwisted to TWIST deg/bp, joined by
           superposing K_OVL overlapping base pairs onto the nucleosomal DNA ends

Usage: python build_tetranucleosome.py 1KX5.pdb repeat_197bp.fasta out.pdb
"""
import copy
import sys

import numpy as np
from pymol import cmd
from scipy.spatial import cKDTree

TWIST = 34.3   # deg/bp, ~10.5 bp/turn
K_OVL = 5      # overlapping bp used to join linker and nucleosomal DNA
N_NCP = 4
CLASH = 2.5    # A, heavy-atom clash cutoff

BB = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"]
FIT = ["O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"]
GLY = {"DA": ["C1'", "N9", "C4", "C8"], "DG": ["C1'", "N9", "C4", "C8"],
       "DT": ["C1'", "N1", "C2", "C6"], "DC": ["C1'", "N1", "C2", "C6"]}
COMP = {"A": "T", "T": "A", "G": "C", "C": "G"}
RENAME = {"O1P": "OP1", "O2P": "OP2", "C5M": "C7"}


def kabsch(P, Q):
    """Return R, t, rmsd such that P @ R.T + t ~ Q."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = qc - pc @ R.T
    rmsd = np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean())
    return R, t, rmsd


def res(resn, resi, atoms):
    return {"resn": resn, "resi": resi, "atoms": atoms}  # atoms: dict name -> xyz


def move(residues, R, t):
    out = copy.deepcopy(residues)
    for r in out:
        for k in r["atoms"]:
            r["atoms"][k] = r["atoms"][k] @ R.T + t
    return out


def read_pdb(path):
    chains = {}
    for l in open(path):
        if not l.startswith("ATOM"):
            continue
        ch, key = l[21], (int(l[22:26]), l[26])
        d = chains.setdefault(ch, {})
        if key not in d:
            d[key] = res(l[17:20].strip(), key[0], {})
        name = RENAME.get(l[12:16].strip(), l[12:16].strip())
        d[key]["atoms"][name] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return {ch: list(d.values()) for ch, d in chains.items()}


def fnab(seq):
    """Ideal B-DNA duplex. Returns strand A (5'->3') and strand B (5'->3')."""
    cmd.delete("all")
    cmd.fnab(seq, name="d", mode="DNA", form="B", dbl_helix=1)
    d = {}
    for a in cmd.get_model("d").atom:
        if a.symbol == "H":
            continue
        k = (a.chain, int(a.resi))
        if k not in d:
            d[k] = res(a.resn, int(a.resi), {})
        d[k]["atoms"][RENAME.get(a.name, a.name)] = np.array(a.coord)
    A = [d[k] for k in sorted(k for k in d if k[0] == "A")]
    B = [d[k] for k in sorted(k for k in d if k[0] == "B")]
    return A, B


def fitxyz(residues, names=FIT):
    return np.array([r["atoms"][n] for r in residues for n in names])


def helix_screw(A):
    """Screw axis (unit vector n, point c), twist (deg) and rise of an ideal helix."""
    i = len(A) // 2
    R, t, _ = kabsch(fitxyz([A[i]]), fitxyz([A[i + 1]]))
    ang = np.degrees(np.arccos((np.trace(R) - 1) / 2))
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n /= np.linalg.norm(n)
    rise = t @ n
    c = np.linalg.lstsq(np.eye(3) - R, t - rise * n, rcond=None)[0]
    return n, c, ang, rise


def rot_axis(n, deg):
    a = np.radians(deg)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def retwist(A, B, twist):
    n, c, ang, rise = helix_screw(A)
    L = len(A)
    for j in range(L):
        R = rot_axis(n, (twist - ang) * j)
        for r in (A[j], B[L - 1 - j]):
            for k in r["atoms"]:
                r["atoms"][k] = (r["atoms"][k] - c) @ R.T + c
    return ang, rise, helix_screw(A)[2]


def mutate(r, new, templates):
    """Replace the base of nucleotide r, keeping sugar-phosphate atoms."""
    if r["resn"] == new:
        return
    tpl = templates[new]
    P = np.array([tpl["atoms"][n] for n in GLY[new]])
    Q = np.array([r["atoms"][n] for n in GLY[r["resn"]]])
    R, t, _ = kabsch(P, Q)
    atoms = {k: v for k, v in r["atoms"].items() if k in BB}
    for k, v in tpl["atoms"].items():
        if k not in BB:
            atoms[k] = v @ R.T + t
    r["resn"], r["atoms"] = new, atoms


def transplant_h3_tail(prot, dna_xyz):
    """In 1KX5 the H3 tail of chain E crosses the path of the entry-side linker.
    Replace it by the tail conformation of the dyad-related copy (chain A),
    which leaves its DNA end free. Splice residue chosen by best local fit."""
    A = {r["resi"]: r for r in prot["A"]}
    E = {r["resi"]: r for r in prot["E"]}
    bbx = lambda d, ids: np.array([d[i]["atoms"][n] for i in ids for n in ("N", "CA", "C", "O")])
    others = np.vstack([dna_xyz] + [x for c, rs in prot.items() if c != "E"
                                    for r in rs for x in r["atoms"].values()])
    tree = cKDTree(others)
    best = None
    for S in range(30, 45):
        ids = list(range(S + 1, S + 9))
        R, t, rm = kabsch(bbx(A, ids), bbx(E, ids))
        tail = move([A[i] for i in range(1, S + 1)], R, t)
        bond = np.linalg.norm(tail[-1]["atoms"]["C"] - E[S + 1]["atoms"]["N"])
        rest = np.array([x for i, r in E.items() if i > S + 1 for x in r["atoms"].values()])
        txyz = np.array([x for r in tail for x in r["atoms"].values()])
        nclash = cKDTree(txyz).count_neighbors(tree, CLASH) + cKDTree(txyz).count_neighbors(cKDTree(rest), CLASH)
        score = (nclash, abs(bond - 1.33) + rm)
        if best is None or score < best[0]:
            best = (score, S, tail, bond, rm, nclash)
    _, S, tail, bond, rm, nclash = best
    prot["E"] = tail + [r for r in prot["E"] if r["resi"] > S]
    print(f"H3 chain E tail 1-{S} replaced by chain A conformation: local fit RMSD {rm:.2f} A, "
          f"C-N splice bond {bond:.2f} A, clashes with rest of nucleosome: {nclash}")


def main(pdb, fasta, out):
    rep = "".join(l.strip() for l in open(fasta) if not l.startswith(">"))
    core, linker = rep[:147], rep[147:]
    assert len(core) == 147 and len(linker) == 50
    target = (core + linker) * (N_NCP - 1) + core

    # --- template nucleosome, DNA mutated to 601 ---
    ch = read_pdb(pdb)
    tA, tB = fnab("ATGC")
    templates = {r["resn"]: r for r in tA}
    ncp = {"I": ch["I"], "J": ch["J"], "prot": {c: ch[c] for c in "ABCDEFGH"}}
    assert len(ncp["I"]) == 147 and len(ncp["J"]) == 147
    nmut = 0
    for m in range(147):
        for strand, base in (("I", core[m]), ("J", COMP[core[146 - m]])):
            r = ncp[strand][m]
            nmut += r["resn"] != "D" + base
            mutate(r, "D" + base, templates)
    print(f"bases replaced in template DNA: {nmut} / 294")
    transplant_h3_tail(ncp["prot"], np.array([x for r in ncp["I"] + ncp["J"] for x in r["atoms"].values()]))

    # --- ideal linker with K_OVL overlap on both sides ---
    k = K_OVL
    lA, lB = fnab(core[-k:] + linker + core[:k])
    L = len(lA)
    a0, rise, a1 = retwist(lA, lB, TWIST)
    print(f"linker: fnab twist {a0:.2f} -> {a1:.2f} deg/bp, rise {rise:.2f} A")

    def ncp_all(u):
        return u["I"] + u["J"] + [r for c in u["prot"].values() for r in c]

    def move_ncp(u, R, t):
        return {"I": move(u["I"], R, t), "J": move(u["J"], R, t),
                "prot": {c: move(v, R, t) for c, v in u["prot"].items()}}

    ncps, links = [copy.deepcopy(ncp)], []
    for n in range(N_NCP - 1):
        u = ncps[-1]
        # linker start onto 3' end of NCP n
        P = fitxyz(lA[:k] + [lB[L - 1 - j] for j in range(k)])
        Q = fitxyz(u["I"][147 - k:] + [u["J"][146 - (147 - k + j)] for j in range(k)])
        R, t, r1 = kabsch(P, Q)
        A, B = move(lA, R, t), move(lB, R, t)
        # next NCP onto linker end
        P = fitxyz(ncp["I"][:k] + [ncp["J"][146 - j] for j in range(k)])
        Q = fitxyz(A[k + 50:] + [B[L - 1 - (k + 50 + j)] for j in range(k)])
        R, t, r2 = kabsch(P, Q)
        v = move_ncp(ncp, R, t)
        # graft 5' phosphates that the crystal ends lack
        for tgt, src in ((v["I"][0], A[k + 50]), (u["J"][0], B[k + 50])):
            for nm in ("P", "OP1", "OP2"):
                if nm not in tgt["atoms"]:
                    tgt["atoms"][nm] = src["atoms"][nm].copy()
        links.append({"A": A[k:k + 50], "B": B[k:k + 50]})
        ncps.append(v)
        print(f"junction {n + 1}: overlap fit RMSD {r1:.2f} A (NCP{n + 1} exit), {r2:.2f} A (NCP{n + 2} entry)")

    # --- assemble strands ---
    sI, sJ = [], []
    for n in range(N_NCP):
        sI += ncps[n]["I"]
        if n < N_NCP - 1:
            sI += links[n]["A"]
    for n in reversed(range(N_NCP)):
        sJ += ncps[n]["J"]
        if n > 0:
            sJ += links[n - 1]["B"]
    for s in (sI, sJ):
        for nm in ("P", "OP1", "OP2"):
            s[0]["atoms"].pop(nm, None)  # 5'-OH termini
        s[:] = [dict(r, atoms={a: r["atoms"][a] for a in BB if a in r["atoms"]}
                     | {a: x for a, x in r["atoms"].items() if a not in BB}) for r in s]
    seqI = "".join(r["resn"][1] for r in sI)
    seqJ = "".join(r["resn"][1] for r in sJ)
    assert seqI == target, "strand I sequence mismatch"
    assert seqJ == "".join(COMP[c] for c in reversed(target)), "strand J sequence mismatch"
    print(f"DNA: {len(sI)} bp, sequence verified on both strands")

    for name, s in (("I", sI), ("J", sJ)):
        d = np.array([np.linalg.norm(s[i + 1]["atoms"]["P"] - s[i]["atoms"]["O3'"]) for i in range(len(s) - 1)])
        bad = [(i + 1, round(float(x), 2)) for i, x in enumerate(d) if abs(x - 1.6) > 0.25]
        print(f"strand {name}: O3'-P bond min {d.min():.2f} max {d.max():.2f} A; outliers (after res, A): {bad}")
    wc = []
    for i in range(len(sI)):
        a, b = sI[i], sJ[len(sJ) - 1 - i]
        n1 = lambda r: r["atoms"]["N1"] if r["resn"] in ("DA", "DG") else r["atoms"]["N3"]
        wc.append(np.linalg.norm(n1(a) - n1(b)))
    wc = np.array(wc)
    print(f"Watson-Crick N1-N3 distance: mean {wc.mean():.2f}, min {wc.min():.2f}, max {wc.max():.2f} A; "
          f">3.5 A at bp {[i + 1 for i in np.where(wc > 3.5)[0]]}")

    # --- write PDB ---
    chain_ids = ["ABCDEFGH", "KLMNOPQR", "STUVWXYZ", "abcdefgh"]
    hist = dict(zip("ABCDEFGH", ["H3", "H4", "H2A", "H2B"] * 2))
    lines, serial, groups = [], 0, []  # groups: (label, xyz array, is_protein)

    def emit(residues, chain, renumber, seg):
        nonlocal serial
        for i, r in enumerate(residues):
            resi = i + 1 if renumber else r["resi"]
            for nm, x in r["atoms"].items():
                serial += 1
                an = f" {nm:<3s}" if len(nm) < 4 else nm
                lines.append(f"ATOM  {serial:5d} {an} {r['resn']:>3s} {chain}{resi:4d}    "
                             f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00      {seg:<4s}{nm[0]:>2s}")
        lines.append("TER")

    emit(sI, "I", True, "DNAI")
    emit(sJ, "J", True, "DNAJ")
    for n, u in enumerate(ncps):
        for c, rs in u["prot"].items():
            emit(rs, chain_ids[n]["ABCDEFGH".index(c)], False, f"N{n + 1}{c}")
    with open(out, "w") as f:
        f.write("REMARK   Tetranucleosome 4 x Widom 601, NRL 197, 738 bp, heavy atoms only\n")
        f.write("REMARK   Template 1KX5; DNA chains I/J numbered 1-738; I(i) pairs with J(739-i)\n")
        for n in range(N_NCP):
            f.write(f"REMARK   NCP{n + 1}: DNA I {n * 197 + 1}-{n * 197 + 147}; histone chains "
                    + " ".join(f"{chain_ids[n][i]}={hist[c]}" for i, c in enumerate("ABCDEFGH")) + "\n")
        f.write("\n".join(lines) + "\nEND\n")
    print(f"wrote {out}: {serial} atoms")

    # --- geometry / clash report ---
    xyz = lambda rs: np.array([x for r in rs for x in r["atoms"].values()])
    units = {f"NCP{n + 1}": xyz(ncp_all(u)) for n, u in enumerate(ncps)}
    prot = {f"NCP{n + 1}": xyz([r for c in u["prot"].values() for r in c]) for n, u in enumerate(ncps)}
    lk = {f"linker{n + 1}": xyz(l["A"] + l["B"]) for n, l in enumerate(links)}
    com = {k: v.mean(0) for k, v in units.items()}
    names = list(units)
    print("NCP centre-to-centre distances (nm):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            nclash = cKDTree(units[a]).count_neighbors(cKDTree(units[b]), CLASH)
            dmin = cKDTree(units[a]).query(units[b])[0].min()
            print(f"  {a}-{b}: {np.linalg.norm(com[a] - com[b]) / 10:6.1f}   min atom dist {dmin:6.1f} A   pairs < {CLASH} A: {nclash}")
    print("linker DNA vs histone clashes:")
    for ln, lx in lk.items():
        for pn, px in prot.items():
            nclash = cKDTree(lx).count_neighbors(cKDTree(px), CLASH)
            dmin = cKDTree(lx).query(px)[0].min()
            print(f"  {ln}-{pn} histones: min {dmin:6.1f} A   pairs < {CLASH} A: {nclash}")
    for ln, lx in lk.items():
        for pn in names:
            if pn in (f"NCP{ln[-1]}", f"NCP{int(ln[-1]) + 1}"):
                continue
            dmin = cKDTree(lx).query(units[pn])[0].min()
            print(f"  {ln}-{pn} (non-adjacent): min {dmin:6.1f} A")
    allxyz = np.vstack(list(units.values()) + list(lk.values()))
    ext = allxyz.max(0) - allxyz.min(0)
    w, v = np.linalg.eigh(np.cov((allxyz - allxyz.mean(0)).T))
    pe = (allxyz - allxyz.mean(0)) @ v
    pext = pe.max(0) - pe.min(0)
    print(f"extent along principal axes (nm): {pext[2] / 10:.1f} x {pext[1] / 10:.1f} x {pext[0] / 10:.1f}")
    dmax = np.linalg.norm(allxyz - allxyz.mean(0), axis=1).max() * 2 / 10
    print(f"bounding sphere diameter (nm): {dmax:.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
