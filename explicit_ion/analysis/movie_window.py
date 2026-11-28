"""Render one umbrella window's macro.npy as an MP4 (two nucleosomes, contacts highlighted).

    python movie_window.py <window dir> <out.mp4> [--fps 8] [--cut 1.0]

View: every frame is superposed on nucleosome A's histone core (Kabsch on the core residues
used for the CV), and the mean A->B centre vector is laid along screen x. So A stays still
and you watch B move relative to it. Particles of both nucleosomes are min-image unwrapped
around their own first particle; B is placed by the min-image A->B centre vector.

Camera is fixed, looking perpendicular to the mean A->B vector (A left, B right).
Colours: A histones slate, B histones amber (tails lighter); DNA grey; particles in an
inter-nucleosome contact (< cut nm) red, DNA-end (10 bp) particles touching the other core dark red.
Bottom strip: r(t) and contact pairs, with a cursor.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from contacts_table import _topology, FRAME_NS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402


def kabsch(P, Q):
    """rotation R with (P - p0) @ R ~ (Q - q0)"""
    H = (P - P.mean(0)).T @ (Q - Q.mean(0))
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def prepare(window, cut=1.0):
    """Unwrapped, superposed (A core fixed, mean A->B along x) coordinates in A plus per-frame contacts."""
    box = json.load(open(os.path.join(window, "setup.json")))["box_nm"]
    pidx, NP, nuc, cats, csel = _topology(os.path.join(window, "cg_macro.pdb"))
    X = np.load(os.path.join(window, "macro.npy")).astype(float)
    A, B = np.where(nuc == 0)[0], np.where(nuc == 1)[0]
    coreA, coreB = pidx[:NP][csel], pidx[NP:][csel]
    isp = np.zeros(len(nuc), bool); isp[pidx] = True
    tail = np.array([c is not None and c.endswith("tail") for c in cats])
    dnaend = cats == "DNAend"
    is_core = cats == "core"

    # unwrap and superpose
    Y = np.empty_like(X)
    for f, x in enumerate(X):
        y = x.copy()
        for idx in (A, B):
            ref = x[idx[0]]
            d = x[idx] - ref; d -= box * np.round(d / box); y[idx] = ref + d
        cA, cB = y[coreA].mean(0), y[coreB].mean(0)
        dv = cB - cA; dv -= box * np.round(dv / box)
        y[B] += (cA + dv) - cB
        Y[f] = y
    ref = Y[0][coreA] - Y[0][coreA].mean(0)
    for f in range(len(Y)):
        R = kabsch(Y[f][coreA], Y[0][coreA])
        Y[f] = (Y[f] - Y[f][coreA].mean(0)) @ R
    # lay frame-0 A->B vector along x
    v = np.mean([y[coreB].mean(0) for y in Y], axis=0); v /= np.linalg.norm(v)
    e1 = v; tmp = np.array([0, 0, 1.0]) if abs(v[2]) < 0.9 else np.array([0, 1.0, 0])
    e2 = np.cross(tmp, e1); e2 /= np.linalg.norm(e2); e3 = np.cross(e1, e2)
    Y = Y @ np.stack([e1, e2, e3], 1)
    Y *= 10.0  # nm -> A

    # per-frame contacts, r
    t = FRAME_NS * (np.arange(len(Y)) + 1)
    r = np.array([np.linalg.norm(y[coreB].mean(0) - y[coreA].mean(0)) for y in Y])
    pairs, npairs, nendcore = [], [], []
    for y in Y:
        pr = cKDTree(y[A]).sparse_distance_matrix(cKDTree(y[B]), cut * 10, output_type="ndarray")
        i, j = A[pr["i"]], B[pr["j"]]
        pairs.append((i, j)); npairs.append(len(i))
        nendcore.append(int(np.sum((dnaend[i] & is_core[j]) | (is_core[i] & dnaend[j]))))
    npairs, nendcore = np.array(npairs), np.array(nendcore)

    return dict(Y=Y, t=t, r=r, pairs=pairs, npairs=npairs, nendcore=nendcore, nuc=nuc, cats=cats,
                pidx=pidx, NP=NP, A=A, B=B, isp=isp, tail=tail, dnaend=dnaend, is_core=is_core)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=8); ap.add_argument("--cut", type=float, default=1.0)
    a = ap.parse_args()

    D = prepare(a.window, a.cut)
    Y, t, r, pairs, npairs, nendcore = D["Y"], D["t"], D["r"], D["pairs"], D["npairs"], D["nendcore"]
    nuc, A, B, isp, tail, dnaend, is_core = D["nuc"], D["A"], D["B"], D["isp"], D["tail"], D["dnaend"], D["is_core"]

    # fixed limits from all frames
    P = Y.reshape(-1, 3)
    lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
    mid = (lo + hi) / 2; half = (hi - lo).max() / 2 * 0.95

    col = np.empty((len(nuc), 4))
    slate, slate_t = (0.30, 0.42, 0.56, 0.9), (0.55, 0.66, 0.78, 0.8)
    amber, amber_t = (0.85, 0.55, 0.15, 0.9), (0.95, 0.75, 0.45, 0.8)
    for idx, cc, ct in ((A, slate, slate_t), (B, amber, amber_t)):
        for k in idx:
            col[k] = (ct if tail[k] else cc) if isp[k] else (0.35, 0.35, 0.38, 0.55)
    size = np.where(isp, 8.0, 4.0)

    name = os.path.basename(os.path.normpath(a.window))
    fig = plt.figure(figsize=(7.2, 7.6), dpi=110)
    ax = fig.add_axes([-0.06, 0.20, 1.12, 0.74], projection="3d")
    ttl = fig.text(0.5, 0.965, "", ha="center", fontsize=9.5)
    axr = fig.add_axes([0.10, 0.06, 0.38, 0.14]); axc = fig.add_axes([0.58, 0.06, 0.38, 0.14])
    axr.plot(t, r, lw=1, color="0.3"); axr.set_xlabel("time (ns)", fontsize=8); axr.set_ylabel("r (Å)", fontsize=8)
    axc.plot(t, npairs, lw=1, color="0.3", label="all pairs")
    axc.plot(t, nendcore, lw=1, color=(0.65, 0.05, 0.05), label="DNA end–core")
    axc.set_xlabel("time (ns)", fontsize=8); axc.set_ylabel("contact pairs", fontsize=8); axc.legend(fontsize=6, frameon=False)
    for a_ in (axr, axc):
        a_.tick_params(labelsize=7)
    curs = [axr.axvline(t[0], color="r", lw=0.8), axc.axvline(t[0], color="r", lw=0.8)]

    writer = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])
    with writer.saving(fig, a.out, dpi=110):
        for f, y in enumerate(Y):
            ax.cla()
            c = col.copy(); s = size.copy()
            i, j = pairs[f]
            touch = np.unique(np.concatenate([i, j]))
            c[touch] = (0.90, 0.15, 0.15, 1.0); s[touch] = 12
            ec = np.unique(np.concatenate([i[dnaend[i] & is_core[j]], j[dnaend[j] & is_core[i]]]))
            c[ec] = (0.50, 0.0, 0.0, 1.0); s[ec] = 22
            order = np.argsort(y[:, 1])  # crude depth sort
            ax.scatter(y[order, 0], y[order, 1], y[order, 2], c=c[order], s=s[order], depthshade=False, linewidths=0)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
            ax.set_zlim(mid[2] - half, mid[2] + half)
            ax.view_init(elev=15, azim=-90)  # A->B along screen x, fixed camera
            ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=1.15)
            ttl.set_text(f"{name}   t = {t[f]:4.1f} ns   r = {r[f]:5.1f} Å   contacts {npairs[f]}   end–core {nendcore[f]}")
            for cu in curs:
                cu.set_xdata([t[f], t[f]])
            writer.grab_frame()
    plt.close(fig)
    print(f"{a.out}: {len(Y)} frames, r {r.min():.0f}-{r.max():.0f} A")


if __name__ == "__main__":
    main()
