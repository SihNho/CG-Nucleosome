"""Persistence length of free bare DNA from internal-distance statistics (less noisy than the tangent fit).

  python lp_robust.py <free run> [--skip-ns 5] [--trim 5] [--kmin 10] [--blocks 5] [--out lp_robust.json]

For every pair of base-pair centres i < j inside the trimmed chain (all pairs, all frames), <R^2> is averaged per
separation k = j - i and fitted with the exact WLC result plus an offset for the off-axis wobble of bp centres:
    <R^2>(k) = 2 Lp b k - 2 Lp^2 (1 - exp(-b k / Lp)) + c
with Lp, b (rise per bp along the contour) and c free, for k >= kmin. Block errors: the fit repeated on
--blocks consecutive blocks of frames. Also reports the 10-bp smoothed-axis tangent fit restricted to s <= 15 nm
(where many pairs contribute) for comparison with dna_stiffness.py.
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import curve_fit


def wlc_r2(k, Lp, b, c):
    s = b * k
    return 2 * Lp * s - 2 * Lp ** 2 * (1 - np.exp(-s / Lp)) + c


def r2_profile(C, kmax):
    n = C.shape[1]
    out = np.zeros(kmax + 1)
    for k in range(1, kmax + 1):
        d = C[:, k:] - C[:, :n - k]
        out[k] = (d ** 2).sum(-1).mean()
    return out


def fit(r2, kmin):
    k = np.arange(len(r2)); m = k >= kmin
    p, cov = curve_fit(wlc_r2, k[m], r2[m], p0=(50, 0.33, 0.0), bounds=([5, 0.25, -50], [1000, 0.4, 50]))
    return p, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    import flex_model as fm, nucl_geom as ng
    from openabc.utils.helper_functions import parse_pdb
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--skip-ns", type=float, default=5.0)
    ap.add_argument("--trim", type=int, default=5); ap.add_argument("--kmin", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=5); ap.add_argument("--out", default="")
    a = ap.parse_args()
    st = json.load(open(f"{a.run}/setup.json"))
    idx = ng.NuclIndex(parse_pdb(f"{a.run}/cg_macro.pdb"), fm.tail_mask())
    X = np.fromfile(f"{a.run}/macro.f32", np.float32)
    X = X[: len(X) // (st["n_macro"] * 3) * st["n_macro"] * 3].reshape(-1, st["n_macro"], 3).astype(float)
    t_frame = st["frame_every"] * st["dt"] * 1e-6
    X = X[int(a.skip_ns / t_frame):]
    C = np.stack([ng.bp_centres(x, idx) for x in X])[:, a.trim:-a.trim]       # (frames, nbp', 3)
    kmax = C.shape[1] - 1
    r2 = r2_profile(C, kmax)
    (Lp, b, c), (eLp, eb, ec) = fit(r2, a.kmin)
    blk = []
    for B in np.array_split(np.arange(len(C)), a.blocks):
        blk.append(float(fit(r2_profile(C[B], kmax), a.kmin)[0][0]))
    # tangent fit at short s on the 10-bp axis
    A = np.stack([ng.axis_points(x, idx, 10) for x in X])[:, a.trim:-a.trim]
    u = np.diff(A, axis=1); rise = np.linalg.norm(u, axis=-1).mean(); u /= np.linalg.norm(u, axis=-1, keepdims=True)
    n = u.shape[1]; cc = np.array([(u[:, :n - k] * u[:, k:]).sum(-1).mean() for k in range(n)])
    s = np.arange(n) * rise; m = (s > 0) & (s <= 15)
    Lp_t15 = float(-1 / np.polyfit(s[m], np.log(cc[m]), 1)[0])
    res = dict(run=a.run, frames=len(C), span_ns=len(C) * t_frame, nbp_used=C.shape[1],
               Lp_R2=float(Lp), Lp_R2_err=float(eLp), Lp_R2_blocks=blk, Lp_R2_block_sem=float(np.std(blk, ddof=1) / np.sqrt(len(blk))),
               b_nm=float(b), c_nm2=float(c), Lp_tangent_s15=Lp_t15, axis_rise_nm=float(rise),
               end_to_end_over_contour=float(np.sqrt(r2[kmax]) / (b * kmax)))
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
