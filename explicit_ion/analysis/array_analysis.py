"""Analysis of the unrestrained 12-nucleosome array run (NRL 167 = 147 + 20 bp linker, 1 mM MgCl2).

    python array_analysis.py [--run ../array/n12_l20_Mg1mM/run1] [--out out/array_n12_l20_Mg1mM] [--discard-ns 50]

Inputs (written by model/run_array.py, see its docstring):
  centres.f32  float32 (frames, 12, 3) nm, every 10 ps, unwrapped; time 0 = restraint release
  macro.f32    float32 (frames, 23590, 3) nm, every 500 ps; order = cg_macro.pdb
               [protein 12 x 974][DNA strand I 3*1984-1][strand J 3*1984-1]
  Only whole frames are used (the Dropbox copy may be mid-write).

Outputs:
  timeseries.csv  t, Rg, pairs < 8 nm by |i-j|, Kirkwood sedimentation estimate (every 10 ps)
  pairs.csv       per pair (i, j): mean distance, P(d < 8 nm), and for frames in contact the
                  mean |cos| between disk normals and the fraction face-to-face (angle < 30 deg)
  summary.json    block averages (discard, then thirds of the rest)
  array_timeseries.png, array_contacts.png, array_distmap.png

Sedimentation: Kirkwood-Bloomfield bead estimate s_N = s_1 (1 + (R/N) sum_{i!=j} 1/r_ij) with
s_1 = 11.1 S and R = 5.5 nm per nucleosome (linker DNA ignored). This is NOT the paper's HullRad value;
use it for trends only.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, NRL, NP = 12, 167, 974
NBP = N * 147 + (N - 1) * (NRL - 147)
NI = 3 * NBP - 1
CUT = 8.0        # nm, centre-centre contact (same as obs.csv)
FACE_DEG = 30.0  # disk normals within this angle -> face-to-face
S1, RH = 11.1, 5.5


def load(path, per_frame):
    a = np.fromfile(path, "<f4")
    nf = a.size // per_frame
    return a[: nf * per_frame].reshape(nf, -1, 3)


def kirkwood(C):
    d = np.linalg.norm(C[:, :, None] - C[:, None], axis=-1)
    iu = np.triu_indices(N, 1)
    return S1 * (1 + (RH / N) * 2 * (1.0 / d[:, iu[0], iu[1]]).sum(1))


def normals(M):
    """Disk normal of each nucleosome: smallest principal axis of its 147 bp of strand-I sugars."""
    nf = len(M)
    out = np.zeros((nf, N, 3))
    for k in range(N):
        res = np.arange(k * NRL, k * NRL + 147)
        idx = N * NP + 3 * res  # S bead of residue n in strand I is at 3n
        X = M[:, idx] - M[:, idx].mean(1, keepdims=True)
        cov = np.einsum("fni,fnj->fij", X, X)
        w, v = np.linalg.eigh(cov)
        out[:, k] = v[:, :, 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "array_n12_l20_Mg1mM"))
    ap.add_argument("--discard-ns", type=float, default=50.0)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--t-end", type=float, default=1e9, help="ignore frames after this time (ns)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    C = load(os.path.join(a.run, "centres.f32"), N * 3).astype(np.float64)
    tc = 0.01 * (np.arange(len(C)) + 1)  # ns; obs.csv starts at 10 ps
    M = load(os.path.join(a.run, "macro.f32"), (N * NP + 2 * NI) * 3)
    tm = 0.5 * (np.arange(len(M)) + 1)   # ns; frame k = (k+1)*0.5 ns after release (eq coordinates not saved)
    C, tc = C[tc <= a.t_end + 1e-6], tc[tc <= a.t_end + 1e-6]
    M, tm = M[tm <= a.t_end + 1e-6], tm[tm <= a.t_end + 1e-6]
    print(f"centres: {len(C)} frames ({tc[-1]:.1f} ns); macro: {len(M)} frames ({tm[-1]:.1f} ns)")

    iu = np.triu_indices(N, 1)
    sep = iu[1] - iu[0]
    D = np.linalg.norm(C[:, :, None] - C[:, None], axis=-1)[:, iu[0], iu[1]]  # (f, 66)
    con = D < CUT
    rg = np.sqrt(((C - C.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))
    sk = kirkwood(C)
    ts = {"t_ns": tc, "rg_nm": rg, "pairs_lt8": con.sum(1), "s_kirkwood_S": sk}
    for s in (1, 2, 3):
        ts[f"pairs_i_i{s}"] = con[:, sep == s].sum(1)
    ts["pairs_far"] = con[:, sep >= 4].sum(1)
    hdr = list(ts)
    np.savetxt(os.path.join(a.out, "timeseries.csv"), np.column_stack([ts[k] for k in hdr]),
               delimiter=",", header=",".join(hdr), comments="", fmt="%.4g")

    # blocks after discard
    keep = tc > a.discard_ns
    edges = np.linspace(a.discard_ns, tc[-1], 4)
    blocks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (tc > lo) & (tc <= hi)
        blocks.append(dict(t0=round(lo, 1), t1=round(hi, 1), rg=float(rg[m].mean()), s=float(sk[m].mean()),
                           pairs=float(con[m].sum(1).mean()), i2=float(con[m][:, sep == 2].sum(1).mean()),
                           i1=float(con[m][:, sep == 1].sum(1).mean())))
    pc_sep = {int(s): float(con[keep][:, sep == s].mean()) for s in range(1, N)}

    # orientation from macro frames
    Nm = normals(M)
    ci = np.clip(np.abs(np.einsum("fki,fki->fk", Nm[:, iu[0]], Nm[:, iu[1]])), 0, 1)  # (fm, 66)
    Cm = M[:, : N * NP].reshape(len(M), N, NP, 3).mean(2)  # protein centroid, only to match frames
    jm = np.clip(np.round(tm / 0.01).astype(int) - 1, 0, len(C) - 1)
    Dm = D[jm]
    conm = Dm < CUT
    keepm = tm > a.discard_ns
    face = np.degrees(np.arccos(ci)) < FACE_DEG
    rows = []
    for p in range(len(sep)):
        cm = conm[keepm, p]
        rows.append((iu[0][p], iu[1][p], sep[p], D[keep, p].mean(), con[keep, p].mean(),
                     ci[keepm, p][cm].mean() if cm.any() else np.nan,
                     face[keepm, p][cm].mean() if cm.any() else np.nan, int(cm.sum())))
    np.savetxt(os.path.join(a.out, "pairs.csv"), np.array(rows, float), delimiter=",", fmt="%.4g",
               header="i,j,sep,mean_d_nm,p_contact,mean_abscos_in_contact,frac_face_in_contact,n_macro_frames_in_contact",
               comments="")
    allc = conm[keepm]
    face_frac = float(face[keepm][allc].mean()) if allc.any() else float("nan")
    face_i2 = conm[keepm][:, sep == 2]
    face_frac_i2 = float(face[keepm][:, sep == 2][face_i2].mean()) if face_i2.any() else float("nan")
    ang_c = np.degrees(np.arccos(ci[keepm][allc]))

    # per-nucleosome: how often each one is in any contact
    part = np.zeros(N)
    for p in range(len(sep)):
        part[iu[0][p]] += con[keep, p].mean(); part[iu[1][p]] += con[keep, p].mean()

    summ = dict(t_end_ns=float(tc[-1]), macro_t_end_ns=float(tm[-1]), discard_ns=a.discard_ns, blocks=blocks,
                p_contact_by_sep=pc_sep, face_frac_all_contacts=face_frac, face_frac_i2=face_frac_i2,
                n_contact_frames_macro=int(allc.sum()), angle_median_deg=float(np.median(ang_c)) if len(ang_c) else None,
                rg_start=float(rg[:10].mean()), s_start=float(sk[:10].mean()),
                start_d_i1=float(D[0, sep == 1].mean()), start_d_i2=float(D[0, sep == 2].mean()),
                contacts_per_nucleosome=part.tolist(), paper_s_1mM_Mg=48.5, kirkwood=dict(s1=S1, R_nm=RH))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("blocks", "p_contact_by_sep", "face_frac_all_contacts", "face_frac_i2", "angle_median_deg")}, indent=1))

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    def smooth(y, w=100):
        k = np.ones(w) / w
        return np.convolve(y, k, mode="valid"), tc[w // 2: w // 2 + len(y) - w + 1]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    ax[0].plot(tc, rg, color="0.8", lw=0.5); ys, tt = smooth(rg); ax[0].plot(tt, ys, color="0.15", lw=1.3); ax[0].set_ylabel("Rg of centres (nm)")
    hr = os.path.join(a.out, "hullrad.csv")   # written by array_hullrad.py (HullRad equations, all CG beads)
    if os.path.exists(hr):
        H = np.genfromtxt(hr, delimiter=",", names=True)
        ax[1].plot(H["t_ns"], H["s_S"], color="0.15", lw=1.2, marker="o", ms=2)
        ax[1].set_ylabel("s (S), HullRad")
    else:
        ax[1].plot(tc, sk, color="0.8", lw=0.5); ys, tt = smooth(sk); ax[1].plot(tt, ys, color="0.15", lw=1.3)
        ax[1].set_ylabel("s (S), Kirkwood est.")
    ax[1].axhline(48.5, color=(0.85, 0.35, 0.05), ls="--", lw=1); ax[1].text(tc[-1], 48.5, " paper 48.5 S (HullRad)", va="center", ha="right", fontsize=8, color=(0.85, 0.35, 0.05), backgroundcolor="white")
    cols = {"pairs_i_i1": ("i, i±1", (0.30, 0.42, 0.56)), "pairs_i_i2": ("i, i±2", (0.85, 0.35, 0.05)),
            "pairs_i_i3": ("i, i±3", (0.45, 0.62, 0.35)), "pairs_far": ("|i−j| ≥ 4", "0.5")}
    for k, (lab, c) in cols.items():
        ys, tt = smooth(ts[k].astype(float)); ax[2].plot(tt, ys, color=c, lw=1.3, label=lab)
    ax[2].set_ylabel("pairs < 8 nm"); ax[2].set_xlabel("time (ns)"); ax[2].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    for x in ax:
        x.axvspan(0, a.discard_ns, color="0.94", lw=0)
    ax[0].text(a.discard_ns / 2, ax[0].get_ylim()[1], "discarded", ha="center", va="top", fontsize=8, color="0.45")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "array_timeseries.png"), dpi=a.dpi); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ss = np.arange(1, 7)
    ax[0].bar(ss, [pc_sep[int(s)] for s in ss], color=[(0.30, 0.42, 0.56), (0.85, 0.35, 0.05)] + ["0.6"] * 4)
    ax[0].set_xlabel("|i − j|"); ax[0].set_ylabel("P(centre distance < 8 nm)"); ax[0].set_xticks(ss)
    if len(ang_c):
        ax[1].hist(ang_c, bins=np.arange(0, 91, 7.5), color="0.45")
        ax[1].axvline(FACE_DEG, color=(0.85, 0.35, 0.05), ls="--", lw=1)
    ax[1].set_xlabel("angle between disk normals (deg)\nfor pairs < 8 nm"); ax[1].set_ylabel("count (pair-frames)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "array_contacts.png"), dpi=a.dpi); plt.close(fig)

    Dfull = np.zeros((N, N)); Dfull[iu] = D[keep].mean(0); Dfull += Dfull.T
    Pfull = np.zeros((N, N)); Pfull[iu] = con[keep].mean(0); Pfull += Pfull.T
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for x, (Z, lab, cm) in zip(ax, [(Dfull, "mean distance (nm)", "viridis_r"), (Pfull, "P(< 8 nm)", "Greys")]):
        im = x.imshow(Z, cmap=cm, origin="upper"); x.set_xticks(range(N)); x.set_yticks(range(N))
        x.set_xticklabels(range(1, N + 1), fontsize=7); x.set_yticklabels(range(1, N + 1), fontsize=7)
        fig.colorbar(im, ax=x, fraction=0.046, label=lab)
    ax[0].set_title(f"t > {a.discard_ns:g} ns", fontsize=9); ax[1].set_title("contact probability", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "array_distmap.png"), dpi=a.dpi); plt.close(fig)


if __name__ == "__main__":
    main()
