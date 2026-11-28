"""Independent persistence-length check for the free bare-DNA runs (stiffness_1123).

Written separately from the MD PC's lp_robust.py / dna_stiffness.py so the two can be compared.

Steps:
  1. Base-pair centres c_i = mean of the paired base beads (strand I residue i, strand J residue N-1-i).
  2. Helical axis a_j = running mean of c over W bp (W ~ one helical turn, removes the helical wobble).
  3. Three estimators on the axis, ends trimmed:
       tangent   <u_j . u_{j+k}> = exp(-s/Lp), with u the unit vector a_{j+m} - a_j (non-overlapping, k >= m)
       theta2    <theta^2(s)> = 2 s / Lp   (small-angle form of the same thing, fit only where <theta^2> < 0.3)
       R2        <R^2(s)> = 2 Lp s - 2 Lp^2 (1 - exp(-s/Lp)) + c, fit over s >= smin  (WLC with offset)
  4. Errors from time blocks after a skip.

Usage: python lp_independent.py <run_dir> [--skip-ns 5] [--blocks 5] [--W 10] [--trim 10]
"""
import argparse, json, os
import numpy as np
from scipy.optimize import curve_fit


def read_pdb(path):
    rows = []
    for ln in open(path):
        if ln.startswith("ATOM"):
            rows.append((ln[12:16].strip(), ln[21], int(ln[22:26])))
    return rows


def bp_centres(X, atoms):
    base = {}
    for i, (name, ch, res) in enumerate(atoms):
        if name not in ("P", "S"):
            base[res] = i
    res = sorted(base)
    n = len(res) // 2
    s1, s2 = res[:n], res[n:]
    idx1 = np.array([base[r] for r in s1]); idx2 = np.array([base[r] for r in s2[::-1]])
    return 0.5 * (X[:, idx1] + X[:, idx2])  # frames x n x 3


def axis(c, W):
    k = np.ones(W) / W
    return np.stack([np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, c[..., d]) for d in range(3)], -1)


def estimators(a, rise, m, kmax):
    nb = a.shape[1]
    u = a[:, m:] - a[:, :-m]; u /= np.linalg.norm(u, axis=-1, keepdims=True)
    ks = np.arange(m, kmax + 1)
    cos = np.array([np.mean(np.sum(u[:, :-k] * u[:, k:], -1)) for k in ks])
    r2 = np.array([np.mean(np.sum((a[:, k:] - a[:, :-k]) ** 2, -1)) for k in range(1, kmax + 1)])
    return ks * rise, cos, np.arange(1, kmax + 1) * rise, r2


def fit_all(s, cos, sr, r2, smin_r2):
    out = {}
    ok = cos > 0.2
    out["tangent"] = -1.0 / np.polyfit(s[ok], np.log(cos[ok]), 1)[0]
    th2 = np.arccos(np.clip(cos, -1, 1)) ** 2  # <theta>^2 proxy is biased; use 2(1-<cos>) ~ <theta^2>
    th2 = 2 * (1 - cos)
    ok = th2 < 0.3
    out["theta2"] = 2.0 / np.polyfit(np.r_[0, s[ok]], np.r_[0, th2[ok]], 1, w=np.r_[1e3, np.ones(ok.sum())])[0]
    f = lambda x, lp, c0: 2 * lp * x - 2 * lp ** 2 * (1 - np.exp(-x / lp)) + c0
    m = sr >= smin_r2
    out["R2"] = curve_fit(f, sr[m], r2[m], p0=(50, 0))[0][0]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--skip-ns", type=float, default=5)
    p.add_argument("--dt-ns", type=float, default=0.1)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--W", type=int, default=10)
    p.add_argument("--m", type=int, default=10, help="segment length (bp) for tangent vectors")
    p.add_argument("--trim", type=int, default=10)
    p.add_argument("--kmax", type=int, default=80)
    p.add_argument("--smin-r2", type=float, default=3.4)
    p.add_argument("--rise", type=float, default=None, help="fix rise per bp (nm) instead of measuring it")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    atoms = read_pdb(os.path.join(a.run, "cg_macro.pdb"))
    X = np.fromfile(os.path.join(a.run, "macro.f32"), dtype=np.float32).reshape(-1, len(atoms), 3).astype(np.float64)
    X = X[int(round(a.skip_ns / a.dt_ns)):]
    c = bp_centres(X, atoms)[:, a.trim:-a.trim]
    ax = axis(c, a.W)
    # rise from the smoothed axis; raw bp centres (W=1) wobble sideways and overstate it
    rise = a.rise if a.rise else np.mean(np.linalg.norm(np.diff(ax, axis=1), axis=-1))
    kmax = min(a.kmax, ax.shape[1] - 1)
    res = {"frames": len(X), "bp_used": c.shape[1], "axis_pts": ax.shape[1], "rise_nm": rise, "W": a.W, "m": a.m}
    s, cos, sr, r2 = estimators(ax, rise, a.m, kmax)
    res["all"] = fit_all(s, cos, sr, r2, a.smin_r2)
    blk = []
    for b in np.array_split(np.arange(len(ax)), a.blocks):
        blk.append(fit_all(*estimators(ax[b], rise, a.m, kmax), a.smin_r2))
    res["blocks"] = blk
    res["sem"] = {k: float(np.std([x[k] for x in blk], ddof=1) / np.sqrt(len(blk))) for k in blk[0]}
    halves = [fit_all(*estimators(ax[b], rise, a.m, kmax), a.smin_r2) for b in np.array_split(np.arange(len(ax)), 2)]
    res["halves"] = halves
    res["curve"] = {"s_nm": s.tolist(), "cos": cos.tolist()}
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1, default=float))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
