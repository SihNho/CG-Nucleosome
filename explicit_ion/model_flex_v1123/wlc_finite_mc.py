"""Finite-length discrete WLC reference curve for the bare-DNA clamps (DNA stiffness).

  python wlc_finite_mc.py [--L 67.66] [--lp 40 50 60 80] [--forces 0.5 1 2 5 10] [--out wlc_finite.json]

Kratky-Porod chain of N = round(L / b) inextensible segments (b = 1 nm), free ends, constant force along z.
E/kT = -(Lp/b) sum t_i.t_{i+1} - (F b / kT) sum t_i.z. Only tangents enter, so single-tangent Metropolis
updates (checkerboard, vectorised over many independent chains) sample it exactly. Returns <z_end - z_start>/L,
the same observable as pull_mono's "ext" (z projection of the end-to-end vector), to compare with
simulation instead of the Marko-Siggia interpolation (which assumes L >> Lp).
Convergence (Lp 50, 0.5 pN, straight start): 3000 sweeps 0.793, 12000 0.744, 30000 0.737, 60000 0.737.
"""
import json, argparse
import numpy as np

KT = 4.142  # pN nm, 300 K


def sample(L, lp, F, b=1.0, chains=256, sweeps=30000, burn=15000, seed=0):
    rng = np.random.default_rng(seed)
    n = int(round(L / b)); k = lp / b; h = F * b / KT
    t = np.zeros((chains, n, 3)); t[:, :, 2] = 1.0
    acc = []
    for s in range(sweeps):
        for par in (0, 1):
            idx = np.arange(par, n, 2)
            old = t[:, idx]
            # proposal: small random rotation, step size scaled to stiffness
            new = old + rng.normal(scale=min(0.6, 1.2 / np.sqrt(k + 1)), size=old.shape)
            new /= np.linalg.norm(new, axis=-1, keepdims=True)
            nb = np.zeros_like(old)
            left = idx - 1; right = idx + 1
            ml = left >= 0; mr = right < n
            nb[:, ml] += t[:, left[ml]]; nb[:, mr] += t[:, right[mr]]
            dE = -k * np.sum((new - old) * nb, -1) - h * (new[..., 2] - old[..., 2])
            ok = rng.random(dE.shape) < np.exp(-np.clip(dE, -50, 50))
            old[ok] = new[ok]; t[:, idx] = old
        if s >= burn and s % 10 == 0:
            acc.append(t[:, :, 2].sum(1) * b / (n * b))
    a = np.array(acc)                      # (samples, chains)
    m = a.mean(0)                          # per-chain means are independent
    return float(m.mean()), float(m.std(ddof=1) / np.sqrt(len(m)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=67.66)
    ap.add_argument("--lp", type=float, nargs="+", default=[40, 50, 60, 80, 120, 160])
    ap.add_argument("--forces", type=float, nargs="+", default=[0.5, 1, 2, 5, 10])
    ap.add_argument("--out", default="wlc_finite.json")
    a = ap.parse_args()
    res = {}
    for lp in a.lp:
        res[str(lp)] = {}
        for F in a.forces:
            x, e = sample(a.L, lp, F)
            res[str(lp)][str(F)] = [x, e]
            print(f"Lp {lp:5.1f}  F {F:5.2f} pN  <z>/L {x:.4f} +- {e:.4f}", flush=True)
    json.dump(dict(L=a.L, kT=KT, b=1.0, curves=res), open(a.out, "w"), indent=1)
