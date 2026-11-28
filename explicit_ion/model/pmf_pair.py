"""1D WHAM for the two-nucleosome umbrella windows (run_pair.py output).

  python pmf_pair.py <condition dir> [discard ns] [n blocks]

Reads r<r0>/cv.csv and setup.json, removes the first <discard> ns of each window, and solves the WHAM equations
on a grid in r. Prints the PMF with and without the Jacobian term (+2 kT ln r, which removes the trivial
r^2 volume factor) and a block estimate of the spread. Energies in kT (T = 300 K).
"""
import sys, os, json, glob
import numpy as np

KT = 0.0019872041 * 300.0          # kcal/mol
cond = sys.argv[1]; discard = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
nblock = int(sys.argv[3]) if len(sys.argv) > 3 else 3


def load():
    W = []
    for d in sorted(glob.glob(os.path.join(cond, "r*")), key=lambda p: float(os.path.basename(p)[1:])):
        if not os.path.exists(f"{d}/cv.csv"):
            continue
        s = json.load(open(f"{d}/setup.json"))
        a = np.genfromtxt(f"{d}/cv.csv", delimiter=",", skip_header=1)
        if a.ndim != 2 or len(a) < 10:
            continue
        a = a[a[:, 0] >= discard * 1000.0]
        if len(a) < 10:
            continue
        W.append(dict(r0=s["r0_A"] / 10.0, k=s["k"] * 100.0 / KT, r=a[:, 1], ang=a[:, 2], t=a[:, 0]))   # k in kT/nm^2
    return W


def wham(W, edges, tol=1e-7):
    c = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(w["r"], edges)[0] for w in W], float)
    N = H.sum(1)
    bias = np.array([0.5 * w["k"] * (c - w["r0"]) ** 2 for w in W])
    f = np.zeros(len(W))
    for _ in range(200000):
        den = (N[:, None] * np.exp(f[:, None] - bias)).sum(0)
        p = H.sum(0) / den
        fn = -np.log((p[None, :] * np.exp(-bias)).sum(1))
        fn -= fn[0]
        if np.abs(fn - f).max() < tol:
            f = fn; break
        f = fn
    with np.errstate(divide="ignore"):
        F = -np.log(p)
    return c, F, H


W = load()
if not W:
    sys.exit("no usable windows")
lo = min(w["r"].min() for w in W); hi = max(w["r"].max() for w in W)
edges = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1)
print(f"{cond}: {len(W)} windows, discard {discard} ns, kT = {KT:.4f} kcal/mol")
for w in W:
    print(f"  r0 {w['r0']:5.1f} nm: {len(w['r']):6d} samples ({w['t'][0] / 1000:.1f}-{w['t'][-1] / 1000:.1f} ns), "
          f"<r> {w['r'].mean():5.2f} +- {w['r'].std():4.2f} nm, range {w['r'].min():.2f}-{w['r'].max():.2f}, "
          f"<plane angle> {w['ang'].mean():4.0f} deg")
c, F, H = wham(W, edges)
ok = H.sum(0) > 20
# block estimates
Fb = []
for b in range(nblock):
    Wb = [dict(w, r=np.array_split(w["r"], nblock)[b]) for w in W]
    Fb.append(wham(Wb, edges)[1])
Fb = np.array(Fb)
G = F + 2 * np.log(c)                         # remove the r^2 volume factor
Gb = Fb + 2 * np.log(c)[None, :]
far = ok & (c >= c[ok].max() - 1.0)           # reference: last 1 nm with data
ref = G[far].mean(); refb = np.array([g[far & np.isfinite(g)].mean() for g in Gb])
print("\n   r (nm)   counts   PMF-2kT ln r removed (kT)   block spread")
for i in np.where(ok)[0]:
    sp = np.nanstd(Gb[:, i] - refb) if np.isfinite(Gb[:, i]).all() else float("nan")
    print(f"  {c[i]:6.2f} {int(H[:, i].sum()):8d}   {G[i] - ref:10.2f}              {sp:6.2f}")
i0 = np.where(ok)[0][np.argmin(G[ok])]
mins = [g[ok].min() - rb for g, rb in zip(Gb, refb)]
print(f"\nminimum at r = {c[i0]:.2f} nm: {G[i0] - ref:.2f} kT relative to r > {c[ok].max() - 1.0:.1f} nm "
      f"(blocks: {', '.join(f'{m:.2f}' for m in mins)})")
gaps = [c[i] for i in range(len(c)) if c[i] > lo and c[i] < hi and not ok[i]]
if gaps:
    print("WARNING: bins with too few counts (poor window overlap) at r =", ", ".join(f"{g:.1f}" for g in gaps))
