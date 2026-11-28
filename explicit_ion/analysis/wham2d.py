"""2D WHAM over (r, theta) for the nucleosome-pair umbrella windows.

Reproduces the analysis of Lin & Zhang, eLife 2024, Fig. 5 (nucleosome-pair PMF).

Bias per window (assumed form, PLUMED RESTRAINT convention; the paper does not state it):
    U_i(r, theta) = 0.5 * k_r * (r - r0_i)^2 + 0.5 * k_theta * (theta - theta0_i)^2
    r in Angstrom, theta in degrees, k_r in kcal/mol/A^2, k_theta in kcal/mol/deg^2.
Window parameters are read from each window's setup.json (r0_A, theta0_deg, k_r, k_theta).
cv.csv columns: time_ps, r_nm, theta_deg, epot_kcal, T_K  (r is converted nm -> A here).

Outputs (in --out):
    pmf2d.csv            F(r, theta) in kT (raw, and with the 2 ln r + ln sin(theta) Jacobian removed)
    pmf1d.csv            W(r) in kT, raw and with 2 kT ln r removed, block mean and SEM
    discard_sensitivity.csv
    windows.csv          per-window counts, means, 3-block drift of <r>, <theta>
    *.png                figures

Usage:
    python wham2d.py --data ../stage2/p601_150Na_2Mg --out out/p601_150Na_2Mg
    python wham2d.py --selftest          # synthetic-data check of the WHAM solver
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

# all-NaN columns (bins no block sampled) are expected and handled
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
import pandas as pd

KT = 0.0019872041 * 300.0  # kcal/mol at 300 K (= 0.5962)


# ----------------------------------------------------------------------------- data
def load_windows(data_dir, min_steps=0):
    wins = []
    for d in sorted(glob.glob(os.path.join(data_dir, "r*_t*"))):
        sj, cv = os.path.join(d, "setup.json"), os.path.join(d, "cv.csv")
        if not (os.path.isfile(sj) and os.path.isfile(cv)):
            continue
        s = json.load(open(sj))
        steps = None
        pj = os.path.join(d, "progress.json")
        if os.path.isfile(pj):
            try:
                steps = json.load(open(pj)).get("steps")
            except Exception:
                pass
        if steps is not None and steps < min_steps:
            continue
        # a file that is mid-sync may end in a partial line
        df = pd.read_csv(cv, on_bad_lines="skip").apply(pd.to_numeric, errors="coerce").dropna()
        wins.append(dict(
            name=os.path.basename(d), r0=float(s["r0_A"]), t0=float(s["theta0_deg"]),
            kr=float(s["k_r"]), kt=float(s["k_theta"]), steps=steps,
            time=df["time_ps"].to_numpy(), r=df["r_nm"].to_numpy() * 10.0,
            theta=df["theta_deg"].to_numpy(),
        ))
    return wins


def slice_window(w, t_lo, t_hi):
    m = (w["time"] > t_lo) & (w["time"] <= t_hi)
    return w["r"][m], w["theta"][m]


# ----------------------------------------------------------------------------- WHAM
def bias(w, rc, tc):
    """bias (kcal/mol) of window w on grid (rc[:,None], tc[None,:])."""
    return 0.5 * w["kr"] * (rc[:, None] - w["r0"]) ** 2 + 0.5 * w["kt"] * (tc[None, :] - w["t0"]) ** 2


def wham(samples, wins, redges, tedges, tol=1e-8, maxiter=200000):
    """samples: list of (r, theta) arrays, one per window. Returns ln P on grid (nan where empty), f_i."""
    rc = 0.5 * (redges[1:] + redges[:-1])
    tc = 0.5 * (tedges[1:] + tedges[:-1])
    H = np.zeros((len(rc), len(tc)))
    N = np.zeros(len(wins))
    for i, (r, t) in enumerate(samples):
        h, _, _ = np.histogram2d(r, t, bins=[redges, tedges])
        H += h
        N[i] = h.sum()
    use = N > 0
    bU = np.stack([bias(w, rc, tc) / KT for w, u in zip(wins, use) if u])  # (nwin, nr, nt)
    lnN = np.log(N[use])
    occ = H > 0
    lnH = np.where(occ, np.log(np.where(occ, H, 1.0)), -np.inf)
    f = np.zeros(len(lnN))
    for it in range(maxiter):
        # ln P(x) = ln H(x) - logsumexp_j( ln N_j + f_j - bU_j(x) )
        a = lnN[:, None, None] + f[:, None, None] - bU
        amax = a.max(0)
        lnden = amax + np.log(np.exp(a - amax).sum(0))
        lnP = np.where(occ, lnH - lnden, -np.inf)
        # f_j = -ln sum_x P(x) exp(-bU_j(x))
        b = lnP[None] - bU
        bmax = np.max(b.reshape(len(f), -1), axis=1)
        fnew = -(bmax + np.log(np.exp(b - bmax[:, None, None]).sum((1, 2))))
        fnew -= fnew[0]
        if np.max(np.abs(fnew - f)) < tol:
            f = fnew
            break
        f = fnew
    else:
        print(f"WARNING: WHAM did not converge in {maxiter} iterations", file=sys.stderr)
    lnP = lnP - np.log(np.exp(lnP[occ]).sum())
    return np.where(occ, lnP, np.nan), f, it + 1


def pmfs_from_lnP(lnP, rc, tc):
    """2D and 1D free energies in kT. 1D: marginal over theta (sin(theta) volume is part of P)."""
    F2 = -lnP
    F2j = F2 + 2 * np.log(rc)[:, None] + np.log(np.sin(np.radians(tc)))[None, :]
    P = np.exp(np.nan_to_num(lnP, nan=-np.inf))
    Pr = P.sum(1)
    with np.errstate(divide="ignore"):
        W = -np.log(Pr)
    W[~np.isfinite(W)] = np.nan
    Wj = W + 2 * np.log(rc)
    return F2, F2j, W, Wj


def shift_min(x):
    return x - np.nanmin(x)


# ----------------------------------------------------------------------------- analysis
def run(args):
    wins = load_windows(args.data, args.min_steps)
    if not wins:
        sys.exit(f"no windows found in {args.data}")
    os.makedirs(args.out, exist_ok=True)
    tmax = min(w["time"][-1] for w in wins)
    disc = args.discard_ns * 1000.0 if args.discard_ns is not None else args.discard_frac * tmax
    print(f"{len(wins)} windows, shortest {tmax/1000:.1f} ns; discarding first {disc/1000:.2f} ns")

    redges = np.arange(args.rmin, args.rmax + 1e-9, args.dr)
    tedges = np.arange(0.0, 180.0 + 1e-9, args.dtheta)
    rc, tc = 0.5 * (redges[1:] + redges[:-1]), 0.5 * (tedges[1:] + tedges[:-1])
    clip = [(w["r"].min() < redges[0]) | (w["r"].max() > redges[-1]) for w in wins]
    if any(clip):
        print(f"WARNING: samples outside r range [{args.rmin},{args.rmax}] A are dropped "
              f"({sum(clip)} windows affected)")

    # per-window diagnostics: counts, means, 3-block drift
    rows = []
    for w in wins:
        r, t = slice_window(w, disc, np.inf)
        tt = w["time"][(w["time"] > disc)]
        blocks = np.array_split(np.arange(len(r)), 3)
        rows.append(dict(
            window=w["name"], r0_A=w["r0"], theta0_deg=w["t0"], steps=w["steps"],
            n_used=len(r), t_end_ns=w["time"][-1] / 1000,
            r_mean=r.mean(), r_sd=r.std(), theta_mean=t.mean(), theta_sd=t.std(),
            **{f"r_block{k+1}": r[b].mean() for k, b in enumerate(blocks)},
            **{f"theta_block{k+1}": t[b].mean() for k, b in enumerate(blocks)},
        ))
    wdf = pd.DataFrame(rows)
    wdf["r_drift_A"] = wdf["r_block3"] - wdf["r_block1"]
    if not args.no_contacts:
        from contacts_table import summarize
        cs = []
        for w in wins:
            wd = os.path.join(args.data, w["name"])
            cs.append(summarize(wd, args.contact_cut, disc / 1000) if os.path.isfile(os.path.join(wd, "macro.npy")) else {})
        wdf = pd.concat([wdf, pd.DataFrame(cs).drop(columns="n_frames", errors="ignore")], axis=1)
    wdf.to_csv(os.path.join(args.out, "windows.csv"), index=False, float_format="%.3f")
    print(wdf[["window", "r0_A", "theta0_deg", "n_used", "r_mean", "r_sd", "theta_mean",
               "r_block1", "r_block2", "r_block3", "r_drift_A"]].to_string(index=False, float_format="%.2f"))

    # full-data WHAM
    full = [slice_window(w, disc, np.inf) for w in wins]
    lnP, f, nit = wham(full, wins, redges, tedges)
    F2, F2j, W, Wj = pmfs_from_lnP(lnP, rc, tc)
    print(f"WHAM converged in {nit} iterations")

    # 3-block errors (blocks are equal thirds of each window's production part)
    Wb, Wjb = [], []
    for k in range(3):
        samp = []
        for w in wins:
            t0 = disc + k * (w["time"][-1] - disc) / 3
            t1 = disc + (k + 1) * (w["time"][-1] - disc) / 3
            samp.append(slice_window(w, t0, t1))
        lp, _, _ = wham(samp, wins, redges, tedges)
        _, _, wb, wjb = pmfs_from_lnP(lp, rc, tc)
        Wb.append(shift_min(wb)); Wjb.append(shift_min(wjb))
    Wb, Wjb = np.array(Wb), np.array(Wjb)
    sem = lambda a: np.nanstd(a, axis=0, ddof=1) / np.sqrt(a.shape[0])

    n_r = np.histogram(np.concatenate([s[0] for s in full]), bins=redges)[0]
    sparse = n_r < args.min_count  # too few samples to trust; masked everywhere below
    for a in (W, Wj):
        a[sparse] = np.nan
    Wb[:, sparse] = np.nan; Wjb[:, sparse] = np.nan
    Wb = Wb - np.nanmin(Wb, axis=1, keepdims=True); Wjb = Wjb - np.nanmin(Wjb, axis=1, keepdims=True)
    W0, Wj0 = shift_min(W), shift_min(Wj)
    pd.DataFrame(dict(
        r_A=rc, samples=n_r,
        W_raw_kT=W0, W_raw_block_mean=np.nanmean(Wb, 0), W_raw_sem=sem(Wb),
        W_jac_kT=Wj0, W_jac_block_mean=np.nanmean(Wjb, 0), W_jac_sem=sem(Wjb),
    )).to_csv(os.path.join(args.out, "pmf1d.csv"), index=False, float_format="%.4f")

    RR, TT = np.meshgrid(rc, tc, indexing="ij")
    pd.DataFrame(dict(r_A=RR.ravel(), theta_deg=TT.ravel(),
                      F_raw_kT=shift_min(F2).ravel(), F_jac_kT=shift_min(F2j).ravel())
                 ).to_csv(os.path.join(args.out, "pmf2d.csv"), index=False, float_format="%.4f")

    # discard sensitivity
    sens = []
    for dns in args.sens_ns:
        if dns * 1000 >= tmax:
            continue
        lp, _, _ = wham([slice_window(w, dns * 1000, np.inf) for w in wins], wins, redges, tedges)
        _, _, w_, wj_ = pmfs_from_lnP(lp, rc, tc)
        w_[sparse] = np.nan; wj_[sparse] = np.nan
        sens.append(pd.DataFrame({"r_A": rc, f"W_raw_discard{dns:g}ns": shift_min(w_),
                                  f"W_jac_discard{dns:g}ns": shift_min(wj_)}).set_index("r_A"))
    if sens:
        pd.concat(sens, axis=1).reset_index().to_csv(
            os.path.join(args.out, "discard_sensitivity.csv"), index=False, float_format="%.4f")

    # well depth: plateau (r >= plateau_A) minus minimum
    pl = rc >= args.plateau_A
    for lab, x, xb in (("raw", W0, Wb), ("2kT ln r removed", Wj0, Wjb)):
        if np.any(np.isfinite(x[pl])):
            depth = np.nanmean(x[pl]); bd = np.nanmean(xb[:, pl], axis=1)
            print(f"well depth ({lab}): {depth:.2f} kT  (blocks {np.round(bd, 2)}, "
                  f"SEM {np.std(bd, ddof=1)/np.sqrt(3):.2f}); min at r = {rc[np.nanargmin(x)]:.0f} A")
        else:
            print(f"well depth ({lab}): no samples beyond {args.plateau_A} A")

    if not args.no_plots:
        plots(args, wins, disc, rc, tc, redges, tedges, F2, F2j, W0, Wj0, Wb, Wjb, sem, sens)
    print(f"written to {os.path.abspath(args.out)}")


def plots(args, wins, disc, rc, tc, redges, tedges, F2, F2j, W0, Wj0, Wb, Wjb, sem, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

    # overlap: per-window r histograms and (r, theta) scatter
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap = plt.get_cmap("viridis")
    for i, w in enumerate(wins):
        r, t = slice_window(w, disc, np.inf)
        c = cmap(i / max(1, len(wins) - 1))
        ax[0].hist(r, bins=redges, histtype="step", color=c, label=w["name"])
        ax[1].scatter(r[::10], t[::10], s=2, color=c)
        ax[1].plot(w["r0"], w["t0"], "x", color=c, ms=8, mew=2)
    ax[0].set_xlabel("r (Å)"); ax[0].set_ylabel("count"); ax[0].legend(fontsize=6, ncol=2)
    ax[0].set_title("per-window r histograms")
    ax[1].set_xlabel("r (Å)"); ax[1].set_ylabel("θ (deg)"); ax[1].set_ylim(0, 180)
    ax[1].set_title("samples (dots) and window centres (x)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "overlap.png"), dpi=args.dpi); plt.close(fig)

    # time series of r
    n = len(wins); nc = 4; nr = int(np.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.2 * nr), sharex=True, squeeze=False)
    for a, w in zip(ax.ravel(), wins):
        a.plot(w["time"] / 1000, w["r"], lw=0.3)
        a.axhline(w["r0"], color="k", ls="--", lw=0.8); a.axvline(disc / 1000, color="r", lw=0.8)
        a.set_title(w["name"], fontsize=8); a.tick_params(labelsize=7)
    for a in ax.ravel()[n:]:
        a.axis("off")
    fig.supxlabel("time (ns)"); fig.supylabel("r (Å)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "r_timeseries.png"), dpi=args.dpi); plt.close(fig)

    # 2D surfaces
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, F, ttl in ((ax[0], F2, "F(r,θ) raw"), (ax[1], F2j, "F(r,θ), 2 ln r + ln sinθ removed")):
        F = F - np.nanmin(F)
        m = a.pcolormesh(redges, tedges, F.T, cmap="viridis", vmax=np.nanpercentile(F, 98), shading="flat")
        fig.colorbar(m, ax=a, label="자유에너지 F(r, θ) (kT)"); a.set_xlabel("r (Å)"); a.set_ylabel("θ (deg)"); a.set_title(ttl)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "pmf2d.png"), dpi=args.dpi); plt.close(fig)

    # 1D curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, x, xb, ttl in ((ax[0], W0, Wb, "W(r) raw"), (ax[1], Wj0, Wjb, "W(r), 2 kT ln r removed")):
        a.errorbar(rc, x, yerr=sem(xb), fmt="o-", ms=3, capsize=2, label="all data ± block SEM")
        for col in sens:
            key = [c for c in col.columns if ("jac" in c) == ("removed" in ttl)][0]
            a.plot(col.index, col[key], lw=0.8, label=key.split("_")[-1])
        a.axhline(0, color="k", lw=0.5); a.set_xlabel("r (Å)"); a.set_ylabel("자유에너지 W(r) (kT)"); a.set_title(ttl)
        a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "pmf1d.png"), dpi=args.dpi); plt.close(fig)


# ----------------------------------------------------------------------------- self-test
def selftest():
    """Sample biased distributions of a known F(r,theta) exactly on a fine grid, run WHAM, compare."""
    rng = np.random.default_rng(1)
    rf = np.linspace(40, 160, 1201); tf = np.linspace(0, 180, 721)
    R, T = np.meshgrid(rf, tf, indexing="ij")
    # true intrinsic PMF (kT): 9 kT well at ~60 A, theta-dependent, flat beyond ~100 A
    F_int = -9.0 / (1 + np.exp((R - 85) / 6)) * (1 - 0.3 * np.cos(np.radians(T)) ** 2)
    lnJ = 2 * np.log(R) + np.log(np.sin(np.radians(T)) + 1e-300)  # sampled density includes Jacobian
    wins = [dict(name=f"r{r0}_t{t0}", r0=r0, t0=t0, kr=0.01, kt=0.001)
            for r0 in range(60, 131, 10) for t0 in range(0, 181, 30)]
    samples = []
    for w in wins:
        lp = -F_int + lnJ - (0.5 * w["kr"] * (R - w["r0"]) ** 2 + 0.5 * w["kt"] * (T - w["t0"]) ** 2) / KT
        p = np.exp(lp - lp.max()).ravel(); p /= p.sum()
        idx = rng.choice(p.size, size=6000, p=p)
        i, j = np.unravel_index(idx, R.shape)
        samples.append((rf[i] + rng.uniform(-0.05, 0.05, i.size), tf[j] + rng.uniform(-0.125, 0.125, j.size)))
    redges = np.arange(40, 160.01, 2.0); tedges = np.arange(0, 180.01, 5.0)
    rc, tc = 0.5 * (redges[1:] + redges[:-1]), 0.5 * (tedges[1:] + tedges[:-1])
    lnP, f, nit = wham(samples, wins, redges, tedges)
    _, _, W, Wj = pmfs_from_lnP(lnP, rc, tc)
    # exact marginal of the true distribution, binned identically
    Pt = np.exp(-F_int + lnJ)
    Ptr = np.array([Pt[(rf >= a) & (rf < b)].sum() for a, b in zip(redges[:-1], redges[1:])])
    Wt = shift_min(-np.log(Ptr)); Wtj = shift_min(Wt + 2 * np.log(rc))
    n_r = np.histogram(np.concatenate([s[0] for s in samples]), bins=redges)[0]
    ok = np.isfinite(W) & (n_r >= 200)  # sparse tail bins are noise, as in real data
    dev = np.abs(shift_min(W) - Wt)[ok]; devj = np.abs(shift_min(Wj) - Wtj)[ok]
    print(f"self-test: {len(wins)} windows, WHAM {nit} iterations, {ok.sum()} r bins with >=200 samples")
    print(f"  raw W(r):      max |dev| {dev.max():.3f} kT, rms {np.sqrt((dev**2).mean()):.3f} kT")
    print(f"  jac W(r):      max |dev| {devj.max():.3f} kT, rms {np.sqrt((devj**2).mean()):.3f} kT")
    pl = rc >= 110
    print(f"  well depth (jac): true {np.mean(Wtj[pl]):.2f} kT, WHAM {np.nanmean(shift_min(Wj)[pl]):.2f} kT")
    passed = devj.max() < 0.3
    print("  PASS" if passed else "  FAIL")
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "stage2", "p601_150Na_2Mg"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "p601_150Na_2Mg"))
    p.add_argument("--discard-frac", type=float, default=3 / 13, help="fraction of shortest window discarded (paper: 3M of 13M)")
    p.add_argument("--discard-ns", type=float, default=None, help="overrides --discard-frac")
    p.add_argument("--sens-ns", type=float, nargs="*", default=[0, 5, 10, 15, 20], help="discard values for sensitivity")
    p.add_argument("--min-steps", type=int, default=0, help="skip windows whose progress.json steps is below this")
    p.add_argument("--rmin", type=float, default=30.0); p.add_argument("--rmax", type=float, default=170.0)
    p.add_argument("--dr", type=float, default=2.0); p.add_argument("--dtheta", type=float, default=5.0)
    p.add_argument("--min-count", type=int, default=100, help="1D r bins with fewer samples are masked")
    p.add_argument("--plateau-A", type=float, default=100.0, help="well depth = mean W(r >= this) - min")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--dpi", type=int, default=150, help="figure resolution (300 for slides)")
    p.add_argument("--no-contacts", action="store_true", help="skip the per-window contact columns (macro.npy)")
    p.add_argument("--contact-cut", type=float, default=1.0, help="contact cutoff in nm")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    run(a)


if __name__ == "__main__":
    main()
