"""Histone tails in the nucleosome pair: where they sit, what they touch, how much of the
inter-nucleosome contact they carry, and whether they bridge the two nucleosomes through DNA.

Same topology, tail definitions and 1.0 nm cutoff as contacts_table.py / tails.py; the first
9.23 ns of each 40 ns window are dropped. Outputs in out/p601_150Na_2Mg/tails/:

  contact_classes.csv   per window: mean inter-nucleosome particle pairs by class
                        (tail-DNA', core-DNA', DNA-DNA', tail-tail', tail-core', core-core')
                        with the SD of three blocks, and the fraction of frames with each class
  tail_detail.csv       per window and tail type: own-DNA binding, partner contacts, bridge
                        (one tail touching its own DNA and the partner's DNA in the same frame),
                        mean |z| and rho of the tail beads in the own-core frame
  tail_density.npz      per tail type, 2D histograms of tail beads in (rho, z) of the own core
                        frame, for the contact windows (<r> < 80 A) and the far windows (<r> > 115 A)
  partner_dna_site.csv  where on the partner DNA the tails land: bp from the dyad, per tail type
  own_dna_site.csv      where on its own DNA each tail lies: bp from the dyad, per tail type
  bridges.csv           per window, frame and tail copy: bridge frames (for choosing render frames)

Core frame (run_pair2d.py, paper's residues): centre = CV core centroid, v -> dyad, u, w = u x v
(normal to the disc face). z = projection on w, rho = distance from the w axis.

    python tails_detail.py ../stage2/p601_150Na_2Mg
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from contacts_table import FRAME_NS, _topology
from tails import TAILS, mi, tail_index

G_C = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]
G_D = [(81, 131), (568, 618)]
G_U = [(63, 120), (165, 217), (750, 811), (885, 949)]


def rng_idx(spans):
    return np.concatenate([np.arange(a - 1, b) for a, b in spans])


GC, GD, GU = rng_idx(G_C), rng_idx(G_D), rng_idx(G_U)
RHO_BINS = np.arange(0, 91, 3.0)   # A
Z_BINS = np.arange(-60, 61, 3.0)   # A


def core_frame(xp):
    """xp: (974, 3) histone particles of one nucleosome (unwrapped) -> centre, u, v, w"""
    c = xp[GC].mean(0); v = xp[GD].mean(0) - c; u = xp[GU].mean(0) - c
    w = np.cross(u, v); u /= np.linalg.norm(u); v /= np.linalg.norm(v); w /= np.linalg.norm(w)
    return c, u, v, w


def dna_bp(pdb, didx, ND):
    """bp index (1..147) of every DNA particle, same rule as contacts_table._topology"""
    bp = {}
    for k in (0, 1):
        di = didx[k * ND:(k + 1) * ND]; half = ND // 2
        for s in (0, 1):
            for j, i in enumerate(di[s * half:(s + 1) * half]):
                bp[i] = (j + 1) // 3 + 1
    return bp


def analyse(wdir, cut=1.0, discard_ns=9.23):
    box = json.load(open(os.path.join(wdir, "setup.json")))["box_nm"]
    pdb = os.path.join(wdir, "cg_macro.pdb")
    pidx, NP, nuc, cats, csel = _topology(pdb)
    N = len(nuc)
    isp = np.zeros(N, bool); isp[pidx] = True
    didx = np.where(~isp)[0]; ND = len(didx) // 2
    bpd = dna_bp(pdb, didx, ND)
    bp_from_dyad = np.full(N, -1)
    for i, b in bpd.items():
        bp_from_dyad[i] = abs(b - 74)
    tails, patch = tail_index(pidx, NP)
    istail = np.zeros(N, bool)
    ttype = np.full(N, "", dtype=object)
    for (k, name), copies in tails.items():
        for idx in copies:
            istail[idx] = True; ttype[idx] = name
    iscore = isp & ~istail
    cls = np.where(~isp, "DNA", np.where(istail, "tail", "core"))
    X = np.load(os.path.join(wdir, "macro.npy"))
    A, B = np.where(nuc == 0)[0], np.where(nuc == 1)[0]

    rows_cls, rows_tail, rows_bridge = [], [], []
    dens = {(g, n): np.zeros((len(RHO_BINS) - 1, len(Z_BINS) - 1)) for g in ("all",) for n in TAILS}
    psite = {n: np.zeros(75) for n in TAILS}
    osite = {n: np.zeros(75) for n in TAILS}
    for f, x in enumerate(X):
        t = FRAME_NS * (f + 1)
        if t <= discard_ns:
            continue
        x = x * 10.0  # A
        boxA = box * 10.0
        xw = x % boxA
        # contact pairs A-B by class
        pr = cKDTree(xw[A], boxsize=boxA).sparse_distance_matrix(cKDTree(xw[B], boxsize=boxA), cut * 10, output_type="ndarray")
        i, j = A[pr["i"]], B[pr["j"]]
        ci, cj = cls[i], cls[j]
        key = np.array(["-".join(sorted(p)) for p in zip(ci, cj)]) if len(i) else np.array([])
        row = dict(t_ns=t, n_all=len(i))
        for c in ("DNA-tail", "DNA-core", "DNA-DNA", "tail-tail", "core-tail", "core-core"):
            row[c] = int(np.sum(key == c)) if len(i) else 0
        rows_cls.append(row)
        # tail-DNA' pairs land where on the partner DNA
        for a_, b_ in ((i, j), (j, i)):
            m = istail[a_] & ~isp[b_]
            for tt, bb in zip(ttype[a_[m]], bp_from_dyad[b_[m]]):
                psite[tt][bb] += 1
        # frames and per-tail quantities
        xp = [None, None]; fr = [None, None]
        for k in (0, 1):
            pk = pidx[k * NP:(k + 1) * NP]
            ref = x[pk[0]]
            xp[k] = ref + mi(x[pk] - ref, boxA)
            fr[k] = core_frame(xp[k])
        dna_tree = {k: cKDTree(xw[np.where((nuc == k) & ~isp)[0]], boxsize=boxA) for k in (0, 1)}
        dna_ids = {k: np.where((nuc == k) & ~isp)[0] for k in (0, 1)}
        for k in (0, 1):
            o = 1 - k
            c, u, v, w = fr[k]
            for name in TAILS:
                for cp, idx in enumerate(tails[(k, name)]):
                    p = c + mi(x[idx] - c, boxA)
                    d = p - c
                    z = d @ w; rho = np.sqrt(np.maximum((d ** 2).sum(1) - z ** 2, 0))
                    h, _, _ = np.histogram2d(rho, z, bins=(RHO_BINS, Z_BINS))
                    dens[("all", name)] += h
                    dd, ii = dna_tree[k].query(xw[idx], distance_upper_bound=cut * 10)
                    own = dd < cut * 10
                    for jj in ii[own]:
                        osite[name][bp_from_dyad[dna_ids[k][jj]]] += 1
                    oth = dna_tree[o].query(xw[idx], distance_upper_bound=cut * 10)[0] < cut * 10
                    rows_tail.append(dict(t_ns=t, nuc=k, tail=name, copy=cp, own_dna=own.any(), oth_dna=oth.any(),
                                          bridge=bool(own.any() and oth.any()),
                                          own_beads=int(own.sum()), oth_beads=int(oth.sum()),
                                          absz_A=float(np.abs(z).mean()), rho_A=float(rho.mean())))
                    if own.any() and oth.any():
                        rows_bridge.append(dict(frame=f, t_ns=t, nuc=k, tail=name, copy=cp,
                                                own_beads=int(own.sum()), oth_beads=int(oth.sum())))
    return pd.DataFrame(rows_cls), pd.DataFrame(rows_tail), pd.DataFrame(rows_bridge), dens, psite, osite


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "p601_150Na_2Mg", "tails"))
    p.add_argument("--cut", type=float, default=1.0)
    p.add_argument("--discard-ns", type=float, default=9.23)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C, T, Bt, PS, OS = [], [], [], [], []
    dens_near = {n: 0 for n in TAILS}; dens_far = {n: 0 for n in TAILS}
    for d in sorted(glob.glob(os.path.join(a.data, "r*_t*"))):
        prog = os.path.join(d, "progress.json")
        if not (os.path.isfile(os.path.join(d, "macro.npy")) and os.path.isfile(prog)):
            continue
        if json.load(open(prog))["steps"] < 4000000:
            continue
        w = os.path.basename(d)
        cv = pd.read_csv(os.path.join(d, "cv.csv")); cv = cv[cv.time_ps > a.discard_ns * 1000]
        rm = 10 * cv.r_nm.mean()
        cl, tl, br, dens, psite, osite = analyse(d, a.cut, a.discard_ns)
        blocks = [cl.iloc[s] for s in np.array_split(np.arange(len(cl)), 3)]
        row = dict(window=w, r_mean_A=rm, theta_mean_deg=cv.theta_deg.mean(), frames=len(cl))
        for c in ("n_all", "DNA-tail", "DNA-core", "DNA-DNA", "tail-tail", "core-tail", "core-core"):
            row[c] = cl[c].mean(); row[c + "_sd"] = np.std([b[c].mean() for b in blocks], ddof=1)
            row[c + "_frac"] = (cl[c] > 0).mean()
        C.append(row)
        g = tl.groupby("tail")
        s = g[["own_dna", "oth_dna", "bridge", "own_beads", "oth_beads", "absz_A", "rho_A"]].mean()
        s.insert(0, "window", w); s.insert(1, "r_mean_A", rm)
        T.append(s.reset_index())
        if len(br):
            br.insert(0, "window", w); Bt.append(br)
        for n in TAILS:
            PS.append(dict(window=w, tail=n, **{f"bp{b}": psite[n][b] / len(cl) for b in range(75)}))
            OS.append(dict(window=w, tail=n, **{f"bp{b}": osite[n][b] / len(cl) for b in range(75)}))
            if rm < 80:
                dens_near[n] = dens_near[n] + dens[("all", n)]
            elif rm > 115:
                dens_far[n] = dens_far[n] + dens[("all", n)]
        print(f"{w}: <r> {rm:.0f} A, {len(cl)} frames", flush=True)
    pd.DataFrame(C).to_csv(os.path.join(a.out, "contact_classes.csv"), index=False, float_format="%.3f")
    pd.concat(T).to_csv(os.path.join(a.out, "tail_detail.csv"), index=False, float_format="%.3f")
    (pd.concat(Bt) if Bt else pd.DataFrame()).to_csv(os.path.join(a.out, "bridges.csv"), index=False)
    pd.DataFrame(PS).to_csv(os.path.join(a.out, "partner_dna_site.csv"), index=False, float_format="%.4f")
    pd.DataFrame(OS).to_csv(os.path.join(a.out, "own_dna_site.csv"), index=False, float_format="%.4f")
    np.savez(os.path.join(a.out, "tail_density.npz"), rho_bins=RHO_BINS, z_bins=Z_BINS,
             **{f"near_{n}": dens_near[n] for n in TAILS}, **{f"far_{n}": dens_far[n] for n in TAILS})


if __name__ == "__main__":
    main()
