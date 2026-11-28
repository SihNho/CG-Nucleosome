"""OpenABC-rules condition, 2D WHAM with the jammed r60_t0 replaced by the 80-A rerun (numpy, CPU)."""
import sys, os, json, glob
import numpy as np
KT = 0.0019872041 * 300.0
base = sys.argv[1]


def one(d, t0, t1):
    s = json.load(open(f"{d}/setup.json"))
    a = np.genfromtxt(f"{d}/cv.csv", delimiter=",", skip_header=1)
    a = a[(a[:, 0] > t0 * 1000.0) & (a[:, 0] <= t1 * 1000.0)]
    return dict(key=(int(round(s["r0_A"])), int(round(s["theta0_deg"]))), r0=s["r0_A"] / 10.0, th0=s["theta0_deg"],
                kr=s["k_r"] * 100.0 / KT, kth=s["k_theta"] / KT, r=a[:, 1], th=a[:, 2], e=a[:, 3])


def load(t0, t1, mode):
    W = [one(d, t0, t1) for d in sorted(glob.glob(os.path.join(base, "p601_150Na_2Mg", "r*_t*")))]
    if mode != "jammed":
        W = [w for w in W if w["key"] != (60, 0)]
    if mode == "redo":
        W.append(one(os.path.join(base, "p601_150Na_2Mg_redo", "r60_t0"), t0, t1))
    return W


def wham(W, re, te, tol=1e-6):
    rc = 0.5 * (re[1:] + re[:-1]); tc = 0.5 * (te[1:] + te[:-1])
    H = np.array([np.histogram2d(w["r"], w["th"], [re, te])[0].ravel() for w in W]); N = H.sum(1)
    R, T = np.meshgrid(rc, tc, indexing="ij")
    eb = np.exp(-np.array([(0.5 * w["kr"] * (R - w["r0"]) ** 2 + 0.5 * w["kth"] * (T - w["th0"]) ** 2).ravel() for w in W]))
    f = np.zeros(len(W)); Hs = H.sum(0)
    for it in range(100000):
        p = Hs / (N[:, None] * np.exp(f)[:, None] * eb).sum(0)
        fn = -np.log((p[None, :] * eb).sum(1)); fn -= fn[0]
        if np.abs(fn - f).max() < tol:
            break
        f = fn
    return rc, p.reshape(len(rc), len(tc)).sum(1), Hs.reshape(len(rc), len(tc)).sum(1)


def run(label, t0, t1, mode, jac=True):
    W = load(t0, t1, mode)
    lo = min(w["r"].min() for w in W); hi = max(w["r"].max() for w in W)
    re = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1); te = np.arange(0, 181, 5.0)
    rc, pr, n = wham(W, re, te); ok = n >= 30
    with np.errstate(divide="ignore"):
        G = -np.log(pr) + (2 * np.log(rc) if jac else 0.0)
    far = ok & (rc >= 12.0) & (rc <= 14.0); G = G - G[far].mean()
    i = np.where(ok)[0][np.argmin(G[ok])]; basin = rc[ok & (G < G[i] + 0.5)]
    print(f"{label:44s} windows {len(W):2d}  min {G[i]:6.2f} kT at {rc[i]:.2f} nm; within 0.5 kT: {basin.min():.2f}-{basin.max():.2f} nm; "
          f"G(5.25) {G[np.argmin(abs(rc-5.25))]:6.2f} G(6.25) {G[np.argmin(abs(rc-6.25))]:6.2f}")


for lab, d in (("redo", "p601_150Na_2Mg_redo/r60_t0"), ("jammed", "p601_150Na_2Mg/r60_t0")):
    s = json.load(open(os.path.join(base, d, "setup.json"))); print(lab, "rstart", s["rstart_A"], "E0 %.0f" % s["E_before_min"], "seed", s["seed"])
    for t0, t1 in ((0, 2), (2, 5), (5, 20), (20, 40)):
        w = one(os.path.join(base, d), t0, t1)
        print(f"   {t0:2d}-{t1:2d} ns  r {w['r'].mean():.2f} nm  theta {w['th'].mean():5.1f}  Epot {w['e'].mean():9.1f}")
print("zero = mean over r 12-14 nm; 2D WHAM, theta summed; OpenABC rules")
for t0, t1 in ((5, 40), (20, 40)):
    for mode in ("jammed", "none", "redo"):
        run(f"{t0}-{t1} ns, r60_t0 {mode}, r^2 removed", t0, t1, mode)
    run(f"{t0}-{t1} ns, r60_t0 redo, r^2 NOT removed", t0, t1, "redo", jac=False)
