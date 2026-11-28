"""Check of the reviewer's WHAM claims on the finished OpenABC-rules condition (numpy only, CPU)."""
import sys, os, json, glob
import numpy as np
KT = 0.0019872041 * 300.0
base = sys.argv[1]


def load(cond, t0, t1, drop=()):
    W = []
    for d in sorted(glob.glob(os.path.join(base, cond, "r*_t*"))):
        s = json.load(open(f"{d}/setup.json")); key = (int(round(s["r0_A"])), int(round(s["theta0_deg"])))
        if key in drop:
            continue
        a = np.genfromtxt(f"{d}/cv.csv", delimiter=",", skip_header=1)
        a = a[(a[:, 0] > t0 * 1000.0) & (a[:, 0] <= t1 * 1000.0)]
        W.append(dict(key=key, r0=s["r0_A"] / 10.0, th0=s["theta0_deg"], kr=s["k_r"] * 100.0 / KT, kth=s["k_theta"] / KT, r=a[:, 1], th=a[:, 2], e=a[:, 3]))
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


def run(label, t0, t1, drop=(), jac=True):
    W = load("p601_150Na_2Mg", t0, t1, drop)
    lo = min(w["r"].min() for w in W); hi = max(w["r"].max() for w in W)
    re = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1); te = np.arange(0, 181, 5.0)
    rc, pr, n = wham(W, re, te); ok = n >= 30
    with np.errstate(divide="ignore"):
        G = -np.log(pr) + (2 * np.log(rc) if jac else 0.0)
    far = ok & (rc >= 12.0) & (rc <= 14.0)
    G = G - G[far].mean()
    i = np.where(ok)[0][np.argmin(G[ok])]
    basin = rc[ok & (G < G[i] + 0.5)]
    print(f"{label:46s} windows {len(W):2d}  min {G[i]:6.2f} kT at {rc[i]:.2f} nm; within 0.5 kT of min: r {basin.min():.2f}-{basin.max():.2f} nm; G(5.25) {G[np.argmin(abs(rc-5.25))]:6.2f} G(6.25) {G[np.argmin(abs(rc-6.25))]:6.2f} G(7.25) {G[np.argmin(abs(rc-7.25))]:6.2f}")


print("zero = mean over r 12-14 nm; 2D WHAM, theta summed")
run("all, 5-40 ns, r^2 removed", 5, 40)
run("all, 5-40 ns, r^2 NOT removed", 5, 40, jac=False)
run("without r60_t0, 5-40 ns", 5, 40, drop={(60, 0)})
run("all, 5-20 ns", 5, 20)
run("all, 20-40 ns", 20, 40)
run("without r60_t0, 20-40 ns", 20, 40, drop={(60, 0)})
run("without r60_t0, 20-40 ns, r^2 NOT removed", 20, 40, drop={(60, 0)}, jac=False)
print("\nmean Epot over all windows (kcal/mol) by time slice:")
for t0, t1 in ((1, 5), (5, 17), (17, 28), (28, 40)):
    W = load("p601_150Na_2Mg", t0, t1)
    print(f"  {t0:2d}-{t1:2d} ns  {np.mean([w['e'].mean() for w in W]):9.1f}")
