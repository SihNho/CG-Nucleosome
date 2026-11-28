"""Histone-tail contributions to nucleosome-nucleosome contacts in the 12-mer array run.

    python array_tails.py [--run ../array/n12_l20_Mg1mM/run1] [--t0 50] [--cut 1.0] [--out out/array_n12_l20_Mg1mM]

Same definitions as tails.py / contacts_table.py (pair runs): tails H3 1-37, H4 1-23, H2A 1-15 and
119-128, H2B 1-30 (1KX5 chain numbering); acidic patch H2A E56 E61 E64 D90 E91 E92, H2B E105 E113;
contact = bead pair closer than 1.0 nm. Frames: macro.f32 (0.5 ns) after --t0.

DNA ownership: the 147 bp wrapped on nucleosome k belong to k; the 20 bp linkers belong to no
nucleosome ("linker"). Owner of every protein bead is its nucleosome.

Outputs (in --out):
  tails_by_type.csv   per tail type: fraction of (tail copy, frame) touching another nucleosome
                      [any part / its DNA / its core / its acidic patch], split by |i-j|, plus a
                      non-adjacent linker, and own DNA
  pair_components.csv per nucleosome pair (i<j) with any contact: mean bead-pair counts by
                      component class (tail-DNA, tail-core, tail-tail, core-DNA, core-core, DNA-DNA)
                      and by tail type
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
N, NRL, NP = 12, 167, 974
NBP = N * 147 + (N - 1) * (NRL - 147)
NI = 3 * NBP - 1
HL = [("H3", 135), ("H4", 102), ("H2A", 128), ("H2B", 122)] * 2
TAIL = {"H3": 37, "H4": 23, "H2A": 15, "H2B": 30}
PATCH = {"H2A": [56, 61, 64, 90, 91, 92], "H2B": [102, 110]}
TAILS = ["H3", "H4", "H2A-N", "H2A-C", "H2B"]


def topology():
    n = N * NP + 2 * NI
    owner = np.full(n, -1)            # nucleosome index, -1 = linker DNA
    kind = np.empty(n, object)        # tail name / core / dna / linker
    patch = np.zeros(n, bool)
    copy = np.full(n, -1)             # tail copy id (global) for tail beads
    cid = 0
    for k in range(N):
        o = k * NP
        for h, L in HL:
            loc = np.arange(1, L + 1)
            idx = o + loc - 1
            kind[idx] = "core"
            owner[idx] = k
            m = loc <= TAIL[h]
            kind[idx[m]] = "H2A-N" if h == "H2A" else h
            copy[idx[m]] = cid; cid += 1
            if h == "H2A":
                m = loc >= 119
                kind[idx[m]] = "H2A-C"; copy[idx[m]] = cid; cid += 1
            for j in PATCH.get(h, []):
                patch[o + j - 1] = True
            o += L
    for s in range(2):
        b = np.arange(NI)
        bp = (b + 1) // 3 if s == 0 else NBP - 1 - (b + 1) // 3
        k, r = bp // NRL, bp % NRL
        nuc = r < 147
        g = N * NP + s * NI + b
        owner[g] = np.where(nuc, k, -1)
        kind[g] = np.where(nuc, "dna", "linker")
        # remember which linker (between k and k+1) for adjacency
    link_of = np.full(n, -1)
    for s in range(2):
        b = np.arange(NI)
        bp = (b + 1) // 3 if s == 0 else NBP - 1 - (b + 1) // 3
        g = N * NP + s * NI + b
        lk = np.where(bp % NRL >= 147, bp // NRL, -1)
        link_of[g] = lk
    return owner, kind, patch, copy, cid, link_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--t0", type=float, default=50.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--cut", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "array_n12_l20_Mg1mM"))
    a = ap.parse_args()
    per = (N * NP + 2 * NI) * 3
    M = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    M = M[: M.size // per * per].reshape(-1, N * NP + 2 * NI, 3)
    t = 0.5 * (np.arange(len(M)) + 1)
    fr = np.where((t > a.t0) & (t <= a.t1))[0]
    owner, kind, patch, copy, ncopy, link_of = topology()
    is_tail = np.isin(kind, TAILS)
    is_prot = kind != "dna"; is_prot &= kind != "linker"
    copy_type = {}
    copy_nuc = {}
    for i in np.where(is_tail)[0]:
        copy_type[copy[i]] = kind[i]; copy_nuc[copy[i]] = owner[i]
    T = len(fr)
    # flags[copy, frame, category]
    cats = ["own_dna", "oth_any_s1", "oth_any_s2", "oth_any_s3p", "oth_dna_s1", "oth_dna_s2", "oth_dna_s3p",
            "oth_core_s1", "oth_core_s2", "oth_core_s3p", "oth_patch_s1", "oth_patch_s2", "oth_patch_s3p",
            "linker_nonadj", "oth_any"]
    F = np.zeros((ncopy, T, len(cats)), bool)
    ci = {c: i for i, c in enumerate(cats)}
    comp = {}
    sclass = lambda s: "s1" if s == 1 else ("s2" if s == 2 else "s3p")
    for n, f in enumerate(fr):
        X = M[f]
        P = cKDTree(X).query_pairs(a.cut * 10 / 10, output_type="ndarray")  # nm
        i, j = P[:, 0], P[:, 1]
        oi, oj = owner[i], owner[j]
        # tail -> own DNA
        for x, y in ((i, j), (j, i)):
            m = is_tail[x] & (kind[y] == "dna") & (owner[y] == owner[x])
            F[copy[x[m]], n, ci["own_dna"]] = True
        # inter-nucleosome (both owned, different)
        inter = (oi >= 0) & (oj >= 0) & (oi != oj)
        ii, jj = i[inter], j[inter]
        for x, y in ((ii, jj), (jj, ii)):
            m = is_tail[x]
            xs, ys = x[m], y[m]
            sep = np.abs(owner[xs] - owner[ys])
            for s in (1, 2, 3):
                ms = sep == s if s < 3 else sep >= 3
                c = copy[xs[ms]]; yk = kind[ys[ms]]
                F[c, n, ci[f"oth_any_{sclass(s)}"]] = True
                F[c[yk == "dna"], n, ci[f"oth_dna_{sclass(s)}"]] = True
                F[c[(yk != "dna")], n, ci[f"oth_core_{sclass(s)}"]] = True
                F[c[patch[ys[ms]]], n, ci[f"oth_patch_{sclass(s)}"]] = True
            F[copy[xs], n, ci["oth_any"]] = True
        # tail -> linker not adjacent to own nucleosome
        for x, y in ((i, j), (j, i)):
            m = is_tail[x] & (kind[y] == "linker")
            xs, ys = x[m], y[m]
            k, l = owner[xs], link_of[ys]
            nonadj = (l != k) & (l != k - 1)
            F[copy[xs[nonadj]], n, ci["linker_nonadj"]] = True
        # pair components
        a_, b_ = np.minimum(oi[inter], oj[inter]), np.maximum(oi[inter], oj[inter])
        ka, kb = kind[ii], kind[jj]
        def cls(p, q):
            tp, tq = np.isin(p, TAILS), np.isin(q, TAILS)
            dp, dq = p == "dna", q == "dna"
            out = np.where(tp & tq, "tail-tail",
                  np.where((tp & dq) | (tq & dp), "tail-DNA",
                  np.where(tp | tq, "tail-core",
                  np.where(dp & dq, "DNA-DNA", np.where(dp | dq, "core-DNA", "core-core")))))
            return out
        cl = cls(ka, kb)
        for key in zip(a_, b_, cl):
            comp[key] = comp.get(key, 0) + 1
        for x in (ka, kb):
            pass
        tt = np.where(np.isin(ka, TAILS), ka, np.where(np.isin(kb, TAILS), kb, "none"))
        for key in zip(a_, b_, tt):
            comp[key + ("by",)] = comp.get(key + ("by",), 0) + 1
    # per tail type summary
    rows = []
    for name in TAILS:
        cs = [c for c in range(ncopy) if copy_type[c] == name]
        sub = F[cs].reshape(-1, len(cats)).mean(0)
        rows.append(dict(tail=name, n_copies=len(cs), **{c: sub[ci[c]] for c in cats}))
    TT = pd.DataFrame(rows)
    TT.to_csv(os.path.join(a.out, "tails_by_type.csv"), index=False, float_format="%.3f")
    # per-copy stacked-position summary: H4 patch contact by nucleosome
    nuc_rows = []
    for k in range(N):
        for name in TAILS:
            cs = [c for c in range(ncopy) if copy_type[c] == name and copy_nuc[c] == k]
            nuc_rows.append(dict(nuc=k + 1, tail=name, oth_any=F[cs][:, :, ci["oth_any"]].mean(),
                                 patch_s2=F[cs][:, :, ci["oth_patch_s2"]].mean(),
                                 patch_any=F[cs][:, :, [ci["oth_patch_s1"], ci["oth_patch_s2"], ci["oth_patch_s3p"]]].any(-1).mean()))
    NN = pd.DataFrame(nuc_rows)
    NN.to_csv(os.path.join(a.out, "tails_by_nucleosome.csv"), index=False, float_format="%.3f")
    pr = {}
    for key, v in comp.items():
        if len(key) == 3:
            pr.setdefault((key[0] + 1, key[1] + 1), {})[key[2]] = v / T
        else:
            pr.setdefault((key[0] + 1, key[1] + 1), {})["by_" + key[2]] = v / T
    PC = pd.DataFrame([dict(i=k[0], j=k[1], sep=k[1] - k[0], **v) for k, v in sorted(pr.items())]).fillna(0)
    PC.to_csv(os.path.join(a.out, "pair_components.csv"), index=False, float_format="%.2f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(f"frames {len(fr)} ({t[fr[0]]:.1f}-{t[fr[-1]]:.1f} ns)")
    print(TT.round(2).to_string(index=False))
    print(PC[PC.sum(1, numeric_only=True) > 30].round(1).to_string(index=False))
    print(NN.pivot(index="nuc", columns="tail", values="oth_any").round(2).to_string())
    print(NN.pivot(index="nuc", columns="tail", values="patch_any").round(2).to_string())


if __name__ == "__main__":
    main()
