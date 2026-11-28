"""Nucleosome-array geometry with the definitions of Portillo-Ledesma, Li, Franowicz & Schlick, NAR 2026
(doi 10.1093/nar/gkag983), applied to the CG 12x167 array runs.

    python array_geometry.py --run ../array/n12_l20_Mg1mM/run1 --out out/geom_run1 --discard-ns 50 [--t-end 182]

Per macro frame (every 0.5 ns) and per nucleosome k (bp k*167 ... k*167+146 of strand I):
  bp centre    midpoint of the two base sites of a pair (strand I nt b, strand J nt NBP-1-b)
  core CoM     mean of the non-tail Calpha of octamer k (OpenABC tail list; the paper uses all CA in the PDB,
               where tails are mostly unresolved)
  disc normal  third principal axis (smallest variance) of the 147 nucleosomal bp centres
  dyad         plane through the midpoint of the two H3 core centroids, normal to the H3-H3 vector; bp centres
               within 0.3 nm of it are candidates and the one closest in index to bp 73 is the dyad bp.
               Dyad vector = core CoM -> dyad bp.
Pair (i, j) with j = i+1 or i+2:
  distance     |c_j - c_i|
  rise, shift  out-of-plane / in-plane parts of c_j - c_i in the disc frame of i
  dyad-dyad    angle between dyad vectors, 0-180 deg
  plane-plane  acute angle between disc normals, 0-90 deg
Linker:
  inter-linker distance  between centroids of the bp centres of consecutive linkers (20 bp each)
  alpha, beta  10 linker bp next to the core edge on the entry/exit side, best-fit line pointing away from the
               core; alpha = acute angle to the in-plane dyad after projection on the disc plane, beta = the same
               after projection on the axial plane (spanned by the in-plane dyad and the normal).
Outputs: frames.npz (all per-frame values), summary.json (mean, sd, percentiles after discard; thirds of the
kept time; i,i+2 values split into stacked (< 8 nm) and not), start.json (values of the built structure
from cg_macro.pdb).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_flex"))

N, NRL, NP, NC = 12, 167, 974, 147
NBP = N * NC + (N - 1) * (NRL - NC)
NI = 3 * NBP - 1
LINK = NRL - NC
CHAIN_LEN = [135, 102, 128, 122, 135, 102, 128, 122]
CH0 = np.cumsum([0] + CHAIN_LEN)
H3A = np.arange(CH0[0], CH0[1]); H3E = np.arange(CH0[4], CH0[5])
STACK = 8.0


def tail_mask():
    try:
        import flex_model as fm
        return fm.tail_mask(None)
    except Exception:  # fall back to the OpenABC list written out
        t = np.zeros(NP, bool)
        for c, rngs in ((0, [(1, 43)]), (4, [(1, 43)]), (1, [(1, 24)]), (5, [(1, 24)]),
                        (2, [(1, 20), (116, 128)]), (6, [(1, 20), (116, 128)]), (3, [(1, 35)]), (7, [(1, 35)])):
            for lo, hi in rngs:
                t[CH0[c] + lo - 1: CH0[c] + hi] = True
        return t


TAIL = tail_mask()
CORE = np.where(~TAIL)[0]
H3A_c = np.intersect1d(H3A, CORE); H3E_c = np.intersect1d(H3E, CORE)


def bp_centres(X):
    """X: (n_macro, 3) one frame. Returns (NBP, 3)."""
    bI = X[N * NP + 3 * np.arange(NBP) + 1]
    bJ = X[N * NP + NI + 3 * np.arange(NBP) + 1]
    return 0.5 * (bI + bJ[::-1])


def frame_geometry(X):
    bp = bp_centres(X)
    c = np.zeros((N, 3)); nrm = np.zeros((N, 3)); dy = np.zeros((N, 3)); dyad_bp = np.zeros(N, int)
    radius = np.zeros(N)
    for k in range(N):
        P = X[k * NP: (k + 1) * NP]
        c[k] = P[CORE].mean(0)
        B = bp[k * NRL: k * NRL + NC]
        Bc = B - B.mean(0)
        _, _, vt = np.linalg.svd(Bc, full_matrices=False)
        nrm[k] = vt[2]
        radius[k] = np.sqrt((((B - c[k]) - ((B - c[k]) @ nrm[k])[:, None] * nrm[k]) ** 2).sum(1)).mean()
        a, b = P[H3A_c].mean(0), P[H3E_c].mean(0)
        m, u = 0.5 * (a + b), (b - a) / np.linalg.norm(b - a)
        dist = np.abs((B - m) @ u)
        cand = np.where(dist < 0.3)[0]
        j = cand[np.argmin(np.abs(cand - 73))] if len(cand) else int(np.argmin(dist + 0.01 * np.abs(np.arange(NC) - 73)))
        dyad_bp[k] = j
        v = B[j] - c[k]; dy[k] = v / np.linalg.norm(v)
    # in-plane dyad
    dip = dy - (dy * nrm).sum(1)[:, None] * nrm
    dip /= np.linalg.norm(dip, axis=1)[:, None]
    out = {"radius": radius, "dyad_bp": dyad_bp}
    for s in (1, 2):
        i = np.arange(N - s); j = i + s
        d = c[j] - c[i]
        rise = np.abs((d * nrm[i]).sum(1))
        shift = np.linalg.norm(d - (d * nrm[i]).sum(1)[:, None] * nrm[i], axis=1)
        out[f"d{s}"] = np.linalg.norm(d, axis=1)
        out[f"rise{s}"] = rise; out[f"shift{s}"] = shift
        out[f"dyad{s}"] = np.degrees(np.arccos(np.clip((dy[i] * dy[j]).sum(1), -1, 1)))
        out[f"plane{s}"] = np.degrees(np.arccos(np.clip(np.abs((nrm[i] * nrm[j]).sum(1)), 0, 1)))
    # linkers
    lc = np.array([bp[k * NRL + NC: (k + 1) * NRL].mean(0) for k in range(N - 1)])
    out["dlink"] = np.linalg.norm(np.diff(lc, axis=0), axis=1)
    alpha, beta = [], []
    for k in range(N):
        segs = []
        if k > 0:
            segs.append(bp[k * NRL - 10: k * NRL])            # entry side
        if k < N - 1:
            segs.append(bp[k * NRL + NC: k * NRL + NC + 10])  # exit side
        for S in segs:
            g = S.mean(0); _, _, vt = np.linalg.svd(S - g, full_matrices=False)
            v = vt[0] if vt[0] @ (g - c[k]) > 0 else -vt[0]
            vp = v - (v @ nrm[k]) * nrm[k]                     # on the disc plane
            ax = np.cross(dip[k], nrm[k])                      # normal of the axial plane
            va = v - (v @ ax) * ax                             # on the axial plane
            ang = lambda w: np.degrees(np.arccos(np.clip(abs(w @ dip[k]) / np.linalg.norm(w), 0, 1)))
            alpha.append(ang(vp)); beta.append(ang(va))
    out["alpha"] = np.array(alpha); out["beta"] = np.array(beta)
    return out


def load_macro(path):
    per = (N * NP + 2 * NI) * 3
    a = np.fromfile(path, "<f4"); nf = a.size // per
    return a[: nf * per].reshape(nf, -1, 3)


def read_pdb_xyz(path):
    xyz = []
    for ln in open(path):
        if ln.startswith(("ATOM", "HETATM")):
            xyz.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return np.array(xyz) / 10.0  # nm


def stats(v):
    v = np.asarray(v, float).ravel(); v = v[np.isfinite(v)]
    if not len(v):
        return None
    p = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std()), p5=p[0], p25=p[1], median=p[2], p75=p[3], p95=p[4])


KEYS = ["d1", "d2", "rise2", "shift2", "dyad1", "dyad2", "plane1", "plane2", "dlink", "alpha", "beta", "radius"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--discard-ns", type=float, default=50); ap.add_argument("--t-end", type=float, default=1e9)
    ap.add_argument("--no-start", action="store_true", help="cg_macro.pdb is not the real start")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = load_macro(os.path.join(a.run, "macro.f32"))
    t = 0.5 * (np.arange(len(M)) + 1)
    M, t = M[t <= a.t_end + 1e-6], t[t <= a.t_end + 1e-6]
    F = [frame_geometry(X.astype(np.float64)) for X in M]
    A = {k: np.array([f[k] for f in F]) for k in F[0]}
    np.savez_compressed(os.path.join(a.out, "frames.npz"), t=t, **A)
    keep = t > a.discard_ns
    summ = dict(run=a.run, t_end_ns=float(t[-1]), discard_ns=a.discard_ns, n_frames=int(keep.sum()), all={}, thirds=[])
    for k in KEYS:
        summ["all"][k] = stats(A[k][keep])
    st = A["d2"][keep] < STACK
    for k in ("d2", "rise2", "shift2", "dyad2", "plane2"):
        summ["all"][k + "_stacked"] = stats(A[k][keep][st])
        summ["all"][k + "_open"] = stats(A[k][keep][~st])
    summ["p_stacked_i2"] = float(st.mean())
    summ["dyad_bp"] = stats(A["dyad_bp"][keep])
    edges = np.linspace(a.discard_ns, t[-1], 4)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t > lo) & (t <= hi)
        summ["thirds"].append(dict(t0=float(lo), t1=float(hi), **{k: float(np.nanmean(A[k][m])) for k in KEYS},
                                   p_stacked_i2=float((A["d2"][m] < STACK).mean())))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if not a.no_start:
        g = frame_geometry(read_pdb_xyz(os.path.join(a.run, "cg_macro.pdb")))
        json.dump({k: np.asarray(v).tolist() for k, v in g.items()}, open(os.path.join(a.out, "start.json"), "w"), indent=1)
    print(os.path.basename(a.out), f"{keep.sum()} frames", " ".join(
        f"{k}={summ['all'][k]['mean']:.1f}" for k in KEYS), f"P_stack={summ['p_stacked_i2']:.2f}",
        f"dyad_bp median={summ['dyad_bp']['median']:.0f}")


if __name__ == "__main__":
    main()
