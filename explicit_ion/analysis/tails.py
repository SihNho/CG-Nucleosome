"""Histone tail position, contacts and conformation for each umbrella window.

Uses the same topology and tail definitions as contacts_table.py (H3 1-37, H4 1-23, H2A 1-15 and
119-128, H2B 1-30 in the 1KX5 chain numbering of cg_macro.pdb) and the same 1.0 nm contact cutoff.
macro.npy frames are every 0.5 ns; frames with t <= --discard-ns are dropped (default 9.23 ns, the
3/13 of 40 ns that wham2d.py discards).

Per tail copy and frame (4 copies of each tail type: 2 per nucleosome x 2 nucleosomes):
  rg_A        radius of gyration of the tail beads
  ee_A        distance between the first and last tail bead
  ext_A       distance of the tail centroid from its own core centre
  toward      cosine between (tail centroid - own core centre) and the direction to the other core
  own_dna     any tail bead within cut of its own nucleosome's DNA
  oth_dna     ... of the other nucleosome's DNA
  oth_core    ... of the other nucleosome's histone core (non-tail beads)
  oth_patch   ... of the other nucleosome's acidic patch (H2A E56 E61 E64 D90 E91 E92, H2B E105 E113)
Window averages go to tails_windows.csv; per-residue contact with the other nucleosome to
tails_residue.csv.

    python tails.py ../stage2/p601_150Na_2Mg [--out out/p601_150Na_2Mg/tails]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from contacts_table import CEN, FRAME_NS, HL, TAIL, _topology

# acidic patch, local index within chain (H2A numbering = residue number; H2B chain starts at residue 4)
PATCH = {"H2A": [56, 61, 64, 90, 91, 92], "H2B": [102, 110]}
TAILS = ["H3", "H4", "H2A-N", "H2A-C", "H2B"]


def tail_index(pidx, NP):
    """dict (nuc, tail type) -> list of index arrays (one per copy); dict nuc -> patch indices."""
    tails, patch = {}, {}
    for k in (0, 1):
        pi = pidx[k * NP:(k + 1) * NP]; o = 0; pat = []
        for h, n in HL:
            loc = np.arange(1, n + 1)
            sel = {h if h != "H2A" else "H2A-N": loc <= TAIL[h]}
            if h == "H2A":
                sel["H2A-C"] = loc >= 119
            for name, m in sel.items():
                tails.setdefault((k, name), []).append(pi[o + np.where(m)[0]])
            for j in PATCH.get(h, []):
                pat.append(pi[o + j - 1])
            o += n
        patch[k] = np.array(pat)
    return tails, patch


def mi(d, box):
    return d - box * np.round(d / box)


def analyse_window(wdir, cut=1.0, discard_ns=9.23):
    box = json.load(open(os.path.join(wdir, "setup.json")))["box_nm"]
    pidx, NP, nuc, cats, csel = _topology(os.path.join(wdir, "cg_macro.pdb"))
    tails, patch = tail_index(pidx, NP)
    X = np.load(os.path.join(wdir, "macro.npy"))
    isdna = np.zeros(len(nuc), bool); isdna[np.setdiff1d(np.arange(len(nuc)), pidx)] = True
    iscore = np.array([c == "core" for c in cats])
    groups = {(k, g): np.where((nuc == k) & m)[0]
              for k in (0, 1) for g, m in (("dna", isdna), ("core", iscore), ("any", np.ones(len(nuc), bool)))}
    for k in (0, 1):
        groups[(k, "patch")] = patch[k]
    rows, res = [], {}
    for f, x in enumerate(X):
        t = FRAME_NS * (f + 1)
        if t <= discard_ns:
            continue
        xw = x % box
        cen = [x[pidx[k * NP:(k + 1) * NP]][csel].mean(0) for k in (0, 1)]
        trees = {key: cKDTree(xw[idx], boxsize=box) for key, idx in groups.items()}
        for k in (0, 1):
            o = 1 - k
            dir_o = mi(cen[o] - cen[k], box); dir_o /= np.linalg.norm(dir_o)
            for name in TAILS:
                for c, idx in enumerate(tails[(k, name)]):
                    p = cen[k] + mi(x[idx] - cen[k], box)       # tail beads unwrapped around own core
                    cm = p.mean(0); v = cm - cen[k]
                    own_dna = trees[(k, "dna")].query(xw[idx], distance_upper_bound=cut)[0] < cut
                    oth_dna = trees[(o, "dna")].query(xw[idx], distance_upper_bound=cut)[0] < cut
                    oth_core = trees[(o, "core")].query(xw[idx], distance_upper_bound=cut)[0] < cut
                    oth_patch = trees[(o, "patch")].query(xw[idx], distance_upper_bound=cut)[0] < cut
                    oth_any = trees[(o, "any")].query(xw[idx], distance_upper_bound=cut)[0] < cut
                    rows.append(dict(t_ns=t, nuc=k, tail=name, copy=c,
                                     rg_A=10 * np.sqrt(((p - cm) ** 2).sum(1).mean()),
                                     ee_A=10 * np.linalg.norm(p[-1] - p[0]),
                                     ext_A=10 * np.linalg.norm(v), toward=float(v @ dir_o / np.linalg.norm(v)),
                                     own_dna=own_dna.any(), oth_dna=oth_dna.any(),
                                     oth_core=oth_core.any(), oth_patch=oth_patch.any()))
                    r = res.setdefault(name, [])
                    r.append(oth_any)
    df = pd.DataFrame(rows)
    resfrac = {n: np.mean(v, axis=0) for n, v in res.items()}
    return df, resfrac


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "p601_150Na_2Mg", "tails"))
    p.add_argument("--cut", type=float, default=1.0)
    p.add_argument("--discard-ns", type=float, default=9.23)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    win, resid = [], []
    for d in sorted(glob.glob(os.path.join(a.data, "r*_t*"))):
        prog = os.path.join(d, "progress.json")
        if not (os.path.isfile(os.path.join(d, "macro.npy")) and os.path.isfile(prog)):
            continue
        if json.load(open(prog))["steps"] < 4000000:
            continue
        w = os.path.basename(d)
        cv = pd.read_csv(os.path.join(d, "cv.csv"))
        cv = cv[cv.time_ps > a.discard_ns * 1000]
        df, rf = analyse_window(d, a.cut, a.discard_ns)
        g = df.groupby("tail")
        s = g[["rg_A", "ee_A", "ext_A", "toward"]].mean().join(
            g[["own_dna", "oth_dna", "oth_core", "oth_patch"]].mean())
        s.insert(0, "window", w); s.insert(1, "r_mean_A", 10 * cv.r_nm.mean()); s.insert(2, "theta_mean_deg", cv.theta_deg.mean())
        win.append(s.reset_index())
        for n, v in rf.items():
            for j, fr in enumerate(v):
                resid.append(dict(window=w, tail=n, bead=j + 1, oth_contact=fr))
        print(f"{w}: {len(df) // 20} frames", flush=True)
    W = pd.concat(win)[["window", "r_mean_A", "theta_mean_deg", "tail", "rg_A", "ee_A", "ext_A", "toward",
                        "own_dna", "oth_dna", "oth_core", "oth_patch"]]
    W.to_csv(os.path.join(a.out, "tails_windows.csv"), index=False, float_format="%.3f")
    pd.DataFrame(resid).to_csv(os.path.join(a.out, "tails_residue.csv"), index=False, float_format="%.3f")
    print(W.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
