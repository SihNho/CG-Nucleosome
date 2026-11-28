"""2D WHAM in (r, theta) for run_pair2d.py windows; comparison of the two DNA rule sets.

  python sens2d.py <stage2 dir> [discard ns] [tmax ns] [n blocks]

Part A: the four windows (theta0 0, r0 60-90 A) run with both rule sets: window statistics and a local WHAM.
Part B: all windows of p601_150Na_2Mg up to tmax: PMF along r (theta summed out, +2 kT ln r removed).
Bias: 0.5*k_r*(r-r0)^2 with k_r in kcal/mol/A^2, 0.5*k_theta*(theta-theta0)^2 with k_theta in kcal/mol/deg^2.
"""
import sys, os, json, glob
import numpy as np
KT = 0.0019872041 * 300.0
base = sys.argv[1]; discard = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0; nblock = int(sys.argv[4]) if len(sys.argv) > 4 else 3


def load(cond, only=None):
    W = []
    for d in sorted(glob.glob(os.path.join(base, cond, "r*_t*"))):
        if not os.path.exists(f"{d}/cv.csv") or not os.path.exists(f"{d}/setup.json"):
            continue
        s = json.load(open(f"{d}/setup.json"))
        key = (int(round(s["r0_A"])), int(round(s["theta0_deg"])))
        if only is not None and key not in only:
            continue
        a = np.genfromtxt(f"{d}/cv.csv", delimiter=",", skip_header=1)
        if a.ndim != 2:
            continue
        full = a[:, 0].max() / 1000.0
        a = a[(a[:, 0] > discard * 1000.0) & (a[:, 0] <= tmax * 1000.0)]
        if len(a) < 100:
            continue
        W.append(dict(key=key, r0=s["r0_A"] / 10.0, th0=s["theta0_deg"], kr=s["k_r"] * 100.0 / KT, kth=s["k_theta"] / KT,
                      t=a[:, 0], r=a[:, 1], th=a[:, 2], e=a[:, 3], full=full, rules=s.get("dna_rules", "openabc")))
    return sorted(W, key=lambda w: (w["key"][1], w["key"][0]))


def wham(W, re, te, sel=None, tol=1e-6):
    rc = 0.5 * (re[1:] + re[:-1]); tc = 0.5 * (te[1:] + te[:-1])
    H = np.array([np.histogram2d(w["r"][sel(w)] if sel else w["r"], w["th"][sel(w)] if sel else w["th"], [re, te])[0].ravel() for w in W])
    N = H.sum(1); R, T = np.meshgrid(rc, tc, indexing="ij")
    bias = np.array([(0.5 * w["kr"] * (R - w["r0"]) ** 2 + 0.5 * w["kth"] * (T - w["th0"]) ** 2).ravel() for w in W])
    eb = np.exp(-bias); f = np.zeros(len(W)); Hs = H.sum(0)
    for it in range(100000):
        den = (N[:, None] * np.exp(f)[:, None] * eb).sum(0)
        p = Hs / den
        fn = -np.log((p[None, :] * eb).sum(1)); fn -= fn[0]
        if np.abs(fn - f).max() < tol:
            f = fn; break
        f = fn
    return rc, tc, p.reshape(len(rc), len(tc)), Hs.reshape(len(rc), len(tc)), f, it


def along_r(rc, p, Hs, mincount=30):
    pr = p.sum(1); n = Hs.sum(1); ok = n >= mincount
    with np.errstate(divide="ignore"):
        G = -np.log(pr) + 2 * np.log(rc)
    return G, ok


def blocks(w, b):
    edges = np.linspace(discard * 1000.0, tmax * 1000.0, nblock + 1)
    return (w["t"] > edges[b]) & (w["t"] <= edges[b + 1])


def stat(x, t):
    edges = np.linspace(discard * 1000.0, tmax * 1000.0, 5)
    m = [x[(t > edges[i]) & (t <= edges[i + 1])].mean() for i in range(4)]
    return x.mean(), x.std(), np.std(m, ddof=1) / 2.0        # mean, sd, standard error from 4 blocks


print(f"discard {discard} ns, use up to {tmax} ns, kT = {KT:.4f} kcal/mol\n")
print("=== A. four windows, theta0 = 0: OpenABC rules vs authors' (LAMMPS) rules ===")
only = {(60, 0), (70, 0), (80, 0), (90, 0)}
A = {"openabc": load("p601_150Na_2Mg", only), "lammps": load("p601_150Na_2Mg_lammpsrules", only)}
print("window   rules     samples   <r> nm (sd; se)        <theta> deg (sd; se)     <Epot> kcal/mol (se)")
for i in range(4):
    for k in ("openabc", "lammps"):
        w = A[k][i]; assert w["rules"] == k, (w["key"], w["rules"])
        r = stat(w["r"], w["t"]); th = stat(w["th"], w["t"]); e = stat(w["e"], w["t"])
        print(f"r{w['key'][0]} t0   {k:8s} {len(w['r']):7d}   {r[0]:.3f} ({r[1]:.3f}; {r[2]:.3f})   {th[0]:6.2f} ({th[1]:5.2f}; {th[2]:4.2f})   {e[0]:9.1f} ({e[2]:.1f})")
    a, b = A["openabc"][i], A["lammps"][i]
    ra, rb = stat(a["r"], a["t"]), stat(b["r"], b["t"]); ta, tb = stat(a["th"], a["t"]), stat(b["th"], b["t"]); ea, eb_ = stat(a["e"], a["t"]), stat(b["e"], b["t"])
    z = lambda x, y: (y[0] - x[0]) / np.hypot(x[2], y[2])
    print(f"         lammps - openabc: dr {rb[0] - ra[0]:+.3f} nm (z {z(ra, rb):+.1f}), dtheta {tb[0] - ta[0]:+.2f} deg (z {z(ta, tb):+.1f}), dE {eb_[0] - ea[0]:+.1f} kcal/mol (z {z(ea, eb_):+.1f})")
lo = min(w["r"].min() for k in A for w in A[k]); hi = max(w["r"].max() for k in A for w in A[k])
re = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1); te = np.arange(0, 181, 5.0)
loc = {}
for k in A:
    rc, tc, p, Hs, f, it = wham(A[k], re, te); G, ok = along_r(rc, p, Hs)
    Gb = []
    for b in range(nblock):
        _, _, pb, Hb, _, _ = wham(A[k], re, te, sel=lambda w, b=b: blocks(w, b)); Gb.append(along_r(rc, pb, Hb, 1)[0])
    loc[k] = (G, ok, np.array(Gb), f)
    print(f"\nlocal WHAM {k}: window free energies f (kT) = {np.round(f, 2)}, iterations {it}")
ok = loc["openabc"][1] & loc["lammps"][1]
i_ref = np.where(ok)[0][-10:]                     # reference: the outermost 1 nm covered by both
print(f"\nlocal PMF along r (theta summed, r^2 factor removed), zero = mean over r {rc[i_ref[0]]:.2f}-{rc[i_ref[-1]]:.2f} nm; kT; +- = spread of {nblock} time blocks")
print("  r nm    openabc          lammps           lammps - openabc")
for i in np.where(ok)[0]:
    v = {}
    for k in loc:
        G, _, Gb, _ = loc[k]
        gb = np.array([g[i] - g[i_ref][np.isfinite(g[i_ref])].mean() for g in Gb]); gb = gb[np.isfinite(gb)]
        v[k] = (G[i] - G[i_ref].mean(), gb.std() if len(gb) > 1 else float("nan"))
    if i % 2 == 0:
        print(f"  {rc[i]:5.2f}  {v['openabc'][0]:6.2f} +- {v['openabc'][1]:4.2f}   {v['lammps'][0]:6.2f} +- {v['lammps'][1]:4.2f}   {v['lammps'][0] - v['openabc'][0]:+6.2f}")

print(f"\n=== B. all windows of p601_150Na_2Mg (OpenABC rules), {discard}-{tmax} ns ===")
W = load("p601_150Na_2Mg")
print(f"{len(W)} windows; shortest {min(w['full'] for w in W):.0f} ns, longest {max(w['full'] for w in W):.0f} ns of data on disk")
lo = min(w["r"].min() for w in W); hi = max(w["r"].max() for w in W)
re = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.1)
rc, tc, p, Hs, f, it = wham(W, re, te); G, ok = along_r(rc, p, Hs)
Gb = []
for b in range(nblock):
    _, _, pb, Hb, _, _ = wham(W, re, te, sel=lambda w, b=b: blocks(w, b)); Gb.append(along_r(rc, pb, Hb, 1)[0])
Gb = np.array(Gb)
far = ok & (rc >= rc[ok].max() - 1.0)
ref = G[far].mean(); refb = np.array([g[far][np.isfinite(g[far])].mean() for g in Gb])
print(f"WHAM iterations {it}; zero = mean over r >= {rc[far].min():.2f} nm")
print("  r nm   counts   PMF kT   block values")
for i in np.where(ok)[0]:
    if i % 2 == 0:
        print(f"  {rc[i]:5.2f} {int(Hs[i].sum()):8d} {G[i] - ref:7.2f}   " + " ".join(f"{g[i] - rb:6.2f}" for g, rb in zip(Gb, refb)))
i0 = np.where(ok)[0][np.argmin(G[ok])]
mins = [(rc[ok][np.nanargmin(np.where(np.isfinite(g[ok]), g[ok], np.nan))], np.nanmin(np.where(np.isfinite(g[ok]), g[ok], np.nan)) - rb) for g, rb in zip(Gb, refb)]
print(f"minimum: r = {rc[i0]:.2f} nm, {G[i0] - ref:.2f} kT = {(G[i0] - ref) * KT:.2f} kcal/mol; blocks: " + ", ".join(f"{m:.2f} kT at {r:.2f}" for r, m in mins))
empty = [f"{rc[i]:.1f}" for i in range(len(rc)) if not ok[i] and rc[ok].min() < rc[i] < rc[ok].max()]
if empty:
    print("bins with < 30 counts inside the range:", ", ".join(empty))
# theta of the minimum region
j = np.unravel_index(np.argmax(p), p.shape)
print(f"most probable (r, theta) bin of the unbiased distribution: r {rc[j[0]]:.2f} nm, theta {tc[j[1]]:.1f} deg")
np.savez(os.path.join(base, f"pmf2d_openabc_{int(tmax)}ns.npz"), rc=rc, tc=tc, p=p, H=Hs, G=G - ref, Gb=Gb - refb[:, None], f=f)
