"""Per-window inter-nucleosome contact summary, as a table.

Same definitions as model/contacts2.py (MD PC session): two nucleosomes split by halves of the
protein (CA) and DNA particles in cg_macro.pdb, contact = inter-nucleosome particle pair within
`cut` nm under minimum image, categories DNAend (10 bp each end) / DNAouter (to 37 bp) / DNAinner,
histone tails (H3 1-37, H4 1-23, H2A 1-15 & 119-128, H2B 1-30) and core.
macro.npy frames are every 50,000 steps = 0.5 ns, frame f at t = 0.5 (f + 1) ns.

    python contacts_table.py ../stage2/p601_150Na_2Mg [--cut 1.0] [--discard-ns 9.23]
Also used by wham2d.py (--contacts) to add columns to windows.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree

FRAME_NS = 0.5
TAIL = {"H3": 37, "H4": 23, "H2A": 15, "H2B": 30}
HL = [("H3", 135), ("H4", 102), ("H2A", 128), ("H2B", 122)] * 2
CEN = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]


def _topology(pdb):
    rec = [(l[12:16].strip(), int(l[22:26])) for l in open(pdb) if l.startswith("ATOM")]
    N = len(rec)
    isp = np.array([r[0] == "CA" for r in rec])
    pidx, didx = np.where(isp)[0], np.where(~isp)[0]
    NP, ND = len(pidx) // 2, len(didx) // 2
    nuc = np.zeros(N, int); nuc[pidx[NP:]] = 1; nuc[didx[ND:]] = 1
    cats = np.empty(N, dtype=object)
    for k in (0, 1):
        pi = pidx[k * NP:(k + 1) * NP]; o = 0
        assert len(pi) == sum(n for _, n in HL), "unexpected histone particle count"
        for h, n in HL:
            for j in range(n):
                cats[pi[o + j]] = h + "tail" if (j + 1 <= TAIL[h] or (h == "H2A" and j + 1 >= 119)) else "core"
            o += n
        di = didx[k * ND:(k + 1) * ND]; half = ND // 2
        for s in (0, 1):
            for j, i in enumerate(di[s * half:(s + 1) * half]):
                n = (j + 1) // 3 + 1
                cats[i] = "DNAend" if (n <= 10 or n >= 138) else ("DNAouter" if (n <= 37 or n >= 111) else "DNAinner")
    csel = np.concatenate([np.arange(a - 1, b) for a, b in CEN])
    return pidx, NP, nuc, cats, csel


def window_frames(wdir, cut=1.0):
    """Per-frame arrays: t_ns, r_centre_A, min_dist_nm, n_pairs, n_dnaend_core."""
    box = json.load(open(os.path.join(wdir, "setup.json")))["box_nm"]
    pidx, NP, nuc, cats, csel = _topology(os.path.join(wdir, "cg_macro.pdb"))
    X = np.load(os.path.join(wdir, "macro.npy"))
    a, b = np.where(nuc == 0)[0], np.where(nuc == 1)[0]
    ca, cb = cats[a], cats[b]
    out = []
    for f, x in enumerate(X):
        c0, c1 = x[pidx[:NP]][csel].mean(0), x[pidx[NP:]][csel].mean(0)
        dv = c1 - c0; dv -= box * np.round(dv / box)
        ta, tb = cKDTree(x[a] % box, boxsize=box), cKDTree(x[b] % box, boxsize=box)
        md = tb.query(x[a] % box)[0].min()
        pairs = ta.sparse_distance_matrix(tb, cut, output_type="ndarray")
        i, j = pairs["i"], pairs["j"]
        endcore = np.sum(((ca[i] == "DNAend") & (cb[j] == "core")) | ((ca[i] == "core") & (cb[j] == "DNAend")))
        out.append((FRAME_NS * (f + 1), np.linalg.norm(dv) * 10, md, len(i), endcore))
    return np.array(out)


def summarize(wdir, cut=1.0, discard_ns=0.0):
    fr = window_frames(wdir, cut)
    t, n, ec = fr[:, 0], fr[:, 3], fr[:, 4]
    prod = t > discard_ns
    touching = n > 0
    # start of the final unbroken contact stretch (nan if the last frame has no contact)
    if touching[-1]:
        k = len(touching) - 1
        while k > 0 and touching[k - 1]:
            k -= 1
        locked_since = t[k] - FRAME_NS  # contact first seen between the previous frame and this one
    else:
        locked_since = np.nan
    return dict(
        contact_frac=touching[prod].mean(),
        endcore_frac=(ec[prod] > 0).mean(),
        pairs_mean=n[prod].mean(),
        contact_since_ns=locked_since,
        min_dist_last_nm=fr[-1, 2],
        n_frames=len(t),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--cut", type=float, default=1.0)
    p.add_argument("--discard-ns", type=float, default=0.0)
    a = p.parse_args()
    print(f"{'window':10s} {'frames':>6s} {'contact%':>8s} {'end-core%':>9s} {'pairs':>7s} {'since_ns':>8s} {'mind_last':>9s}")
    for d in sorted(glob.glob(os.path.join(a.data, "r*_t*"))):
        if not os.path.isfile(os.path.join(d, "macro.npy")):
            continue
        s = summarize(d, a.cut, a.discard_ns)
        print(f"{os.path.basename(d):10s} {s['n_frames']:6d} {100*s['contact_frac']:8.0f} {100*s['endcore_frac']:9.0f} "
              f"{s['pairs_mean']:7.0f} {s['contact_since_ns']:8.1f} {s['min_dist_last_nm']:9.2f}")


if __name__ == "__main__":
    main()
