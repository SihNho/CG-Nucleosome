"""Both DNA-rule conditions, 56 windows x 40 ns, jammed r60_t0 replaced by the 80-A rerun. 2D WHAM (numpy, CPU)."""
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


def load(cond, t0, t1):
    W = [one(d, t0, t1) for d in sorted(glob.glob(os.path.join(base, cond, "r*_t*")))]
    W = [w for w in W if w["key"] != (60, 0)]
    W.append(one(os.path.join(base, cond + "_redo", "r60_t0"), t0, t1))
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


def run(cond, t0, t1, jac):
    W = load(cond, t0, t1)
    lo = min(w["r"].min() for w in W); hi = max(w["r"].max() for w in W)
    re = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1); te = np.arange(0, 181, 5.0)
    rc, pr, n = wham(W, re, te); ok = n >= 30
    with np.errstate(divide="ignore"):
        G = -np.log(pr) + (2 * np.log(rc) if jac else 0.0)
    far = ok & (rc >= 12.0) & (rc <= 14.0); G = G - G[far].mean()
    i = np.where(ok)[0][np.argmin(G[ok])]; basin = rc[ok & (G < G[i] + 0.5)]
    g = lambda x: G[np.argmin(abs(rc - x))]
    print(f"  {t0:2d}-{t1:2d} ns  r^2 {'removed' if jac else 'kept   '}  windows {len(W)}  min {G[i]:6.2f} kT at {rc[i]:.2f} nm; within 0.5 kT: {basin.min():.2f}-{basin.max():.2f}; "
          f"G(5.25) {g(5.25):6.2f} G(6.25) {g(6.25):6.2f} G(7.25) {g(7.25):6.2f} G(8.5) {g(8.5):6.2f} G(10) {g(10.0):6.2f}")


for cond in ("p601_150Na_2Mg_lammpsrules", "p601_150Na_2Mg"):
    ds = sorted(glob.glob(os.path.join(base, cond, "r*_t*")))
    st = [json.load(open(f"{d}/progress.json"))["steps"] for d in ds]
    e0 = {os.path.basename(d): json.load(open(f"{d}/setup.json"))["E_before_min"] for d in ds}
    print(cond, "windows", len(ds), "min steps", min(st), "windows with E0 > 2e4:", {k: f"{v:.3g}" for k, v in e0.items() if v > 2e4})
    for t0, t1 in ((5, 40), (5, 20), (20, 40)):
        for jac in (True, False):
            run(cond, t0, t1, jac)
    W = load(cond, 20, 40)
    print("  mean Epot 20-40 ns over windows %.1f; highest three:" % np.mean([w["e"].mean() for w in W]),
          sorted([(round(w["e"].mean(), 0), w["key"]) for w in W])[-3:])
