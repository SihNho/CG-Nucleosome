"""Stage 2 pair PMF: OpenABC DNA rules vs authors' (LAMMPS) DNA rules.

Data sets (all cut at --tmax-ns so both rules have the same length):
  L  = ../stage2/p601_150Na_2Mg_lammpsrules   (dna_rules="lammps")
  O  = ../stage2/p601_150Na_2Mg               (dna_rules="openabc", 56 windows)
WHAM runs: L (all finished windows), O on the same window set (O_same), O all 56 (O_all).
Uses wham2d.py functions unchanged.

    python compare_rules.py [--tmax-ns 40] [--discard-ns 9.23] [--out out/rules_compare]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import wham2d as W
from contacts_table import window_frames

HERE = os.path.dirname(os.path.abspath(__file__))


def cut(wins, tmax_ps):
    out = []
    for w in wins:
        m = w["time"] <= tmax_ps
        out.append({**w, "time": w["time"][m], "r": w["r"][m], "theta": w["theta"][m]})
    return out


def pmf(wins, disc, redges, tedges, min_count=100):
    rc, tc = 0.5 * (redges[1:] + redges[:-1]), 0.5 * (tedges[1:] + tedges[:-1])
    full = [W.slice_window(w, disc, np.inf) for w in wins]
    lnP, f, nit = W.wham(full, wins, redges, tedges)
    F2, F2j, w0, wj0 = W.pmfs_from_lnP(lnP, rc, tc)
    n_r = np.histogram(np.concatenate([s[0] for s in full]), bins=redges)[0]
    sparse = n_r < min_count
    Wb, Wjb = [], []
    for k in range(3):
        samp = []
        for w in wins:
            t0 = disc + k * (w["time"][-1] - disc) / 3
            t1 = disc + (k + 1) * (w["time"][-1] - disc) / 3
            samp.append(W.slice_window(w, t0, t1))
        lp, _, _ = W.wham(samp, wins, redges, tedges)
        _, _, wb, wjb = W.pmfs_from_lnP(lp, rc, tc)
        wb[sparse] = np.nan; wjb[sparse] = np.nan
        Wb.append(W.shift_min(wb)); Wjb.append(W.shift_min(wjb))
    w0[sparse] = np.nan; wj0[sparse] = np.nan
    return dict(rc=rc, tc=tc, n=n_r, W=W.shift_min(w0), Wj=W.shift_min(wj0), Wb=np.array(Wb), Wjb=np.array(Wjb),
                F2=F2 - np.nanmin(F2), F2j=F2j - np.nanmin(F2j), nit=nit)


def depth(res, key, plateau=100.0):
    pl = res["rc"] >= plateau
    x, xb = res[key], res[key + "b"]
    d = np.nanmean(x[pl]); bd = np.nanmean(xb[:, pl], axis=1)
    return d, np.std(bd, ddof=1) / np.sqrt(3), res["rc"][np.nanargmin(x)]


def win_stats(w, disc):
    r, t = W.slice_window(w, disc, np.inf)
    bl = np.array_split(np.arange(len(r)), 3)
    rb = np.array([r[b].mean() for b in bl]); tb = np.array([t[b].mean() for b in bl])
    return dict(r_mean=r.mean(), r_se=rb.std(ddof=1) / np.sqrt(3), r_sd=r.std(),
                t_mean=t.mean(), t_se=tb.std(ddof=1) / np.sqrt(3), r_b1=rb[0], r_b3=rb[2])


def contacts(data, name, disc_ns, tmax_ns):
    d = os.path.join(data, name)
    if not os.path.isfile(os.path.join(d, "macro.npy")):
        return {}
    fr = window_frames(d)
    m = (fr[:, 0] > disc_ns) & (fr[:, 0] <= tmax_ns)
    return dict(contact=(fr[m, 3] > 0).mean(), endcore=(fr[m, 4] > 0).mean(), pairs=fr[m, 3].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", default=os.path.join(HERE, "..", "stage2", "p601_150Na_2Mg_lammpsrules"))
    p.add_argument("--O", default=os.path.join(HERE, "..", "stage2", "p601_150Na_2Mg"))
    p.add_argument("--out", default=os.path.join(HERE, "out", "rules_compare"))
    p.add_argument("--tmax-ns", type=float, default=40.0)
    p.add_argument("--discard-ns", type=float, default=40.0 * 3 / 13)
    p.add_argument("--sens-ns", type=float, nargs="*", default=[5.0, 15.0])
    p.add_argument("--no-contacts", action="store_true")
    p.add_argument("--names-from", default=None, help="meta.json of an earlier run: use only its L window list")
    p.add_argument("--L-redo", default=None,
                   help="folder of redone L windows; each one replaces the same-named window in --L")
    p.add_argument("--O-exclude", nargs="*", default=[], help="O windows to drop (bad starts)")
    p.add_argument("--O-redo", default=None, help="folder of redone O windows; each replaces the same-named O window")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmax = a.tmax_ns * 1000; disc = a.discard_ns * 1000
    L = cut(W.load_windows(a.L, int(a.tmax_ns * 1e5)), tmax)
    if a.L_redo:
        red = {w["name"]: w for w in cut(W.load_windows(a.L_redo, int(a.tmax_ns * 1e5)), tmax)}
        L = [red.get(w["name"], w) for w in L] + [w for n, w in red.items() if n not in {x["name"] for x in L}]
        a.L_redo_names = sorted(red)
        print("L redo windows:", a.L_redo_names)
    if a.names_from:
        keep = set(json.load(open(a.names_from))["L"]); L = [w for w in L if w["name"] in keep]
    Oall = [w for w in cut(W.load_windows(a.O, int(a.tmax_ns * 1e5)), tmax) if w["name"] not in a.O_exclude]
    a.O_redo_names = []
    if a.O_redo:
        ored = {w["name"]: w for w in cut(W.load_windows(a.O_redo, int(a.tmax_ns * 1e5)), tmax)}
        Oall = [ored.get(w["name"], w) for w in Oall]
        a.O_redo_names = sorted(ored)
        print("O redo windows:", a.O_redo_names)
    names = {w["name"] for w in L}
    Osame = [w for w in Oall if w["name"] in names]
    print(f"L {len(L)} windows, O_same {len(Osame)}, O_all {len(Oall)}; t <= {a.tmax_ns} ns, discard {a.discard_ns:.2f} ns")

    redges = np.arange(30.0, 170.0 + 1e-9, 2.0); tedges = np.arange(0.0, 180.0 + 1e-9, 5.0)
    res = {}
    summ = []
    for lab, ws in (("L", L), ("O_same", Osame), ("O_all", Oall)):
        res[lab] = pmf(ws, disc, redges, tedges)
        row = dict(set=lab, windows=len(ws), iters=res[lab]["nit"])
        for key in ("W", "Wj"):
            d, e, rmin = depth(res[lab], key)
            row[f"depth_{key}"] = d; row[f"depth_{key}_sem"] = e; row[f"rmin_{key}"] = rmin
        for s in a.sens_ns:
            rs = pmf(ws, s * 1000, redges, tedges)
            row[f"depth_W_disc{s:g}"] = depth(rs, "W")[0]; row[f"depth_Wj_disc{s:g}"] = depth(rs, "Wj")[0]
        summ.append(row)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(os.path.join(a.out, "summary.csv"), index=False, float_format="%.3f")
    print(sdf.to_string(index=False, float_format="%.2f"))

    rc = res["L"]["rc"]
    one = pd.DataFrame({"r_A": rc, "n_L": res["L"]["n"], "n_O_same": res["O_same"]["n"]})
    for lab in res:
        one[f"W_{lab}"] = res[lab]["W"]; one[f"Wsem_{lab}"] = np.nanstd(res[lab]["Wb"], 0, ddof=1) / np.sqrt(3)
        one[f"Wj_{lab}"] = res[lab]["Wj"]
    one.to_csv(os.path.join(a.out, "pmf1d_compare.csv"), index=False, float_format="%.3f")
    print(one[(rc >= 48) & (rc <= 140)][["r_A", "n_L", "W_L", "Wsem_L", "W_O_same", "Wsem_O_same", "W_O_all"]]
          .iloc[::2].to_string(index=False, float_format="%.2f"))

    rows = []
    Od = {w["name"]: w for w in Oall}
    for w in L:
        if w["name"] not in Od:
            continue
        o = Od[w["name"]]
        sl, so = win_stats(w, disc), win_stats(o, disc)
        row = dict(window=w["name"], r0=w["r0"], t0=w["t0"],
                   **{f"{k}_L": v for k, v in sl.items()}, **{f"{k}_O": v for k, v in so.items()})
        row["dr"] = sl["r_mean"] - so["r_mean"]; row["z_r"] = row["dr"] / np.hypot(sl["r_se"], so["r_se"])
        row["dt"] = sl["t_mean"] - so["t_mean"]; row["z_t"] = row["dt"] / np.hypot(sl["t_se"], so["t_se"])
        if not a.no_contacts:
            for lab, d in (("L", a.L_redo if a.L_redo and w["name"] in a.L_redo_names else a.L), ("O", a.O_redo if a.O_redo and w["name"] in a.O_redo_names else a.O)):
                row.update({f"{k}_{lab}": v for k, v in contacts(d, w["name"], a.discard_ns, a.tmax_ns).items()})
        rows.append(row)
    wdf = pd.DataFrame(rows).sort_values(["t0", "r0"])
    wdf.to_csv(os.path.join(a.out, "windows_compare.csv"), index=False, float_format="%.3f")
    cols = ["window", "r_mean_O", "r_mean_L", "dr", "z_r", "t_mean_O", "t_mean_L", "z_t"]
    cols += [c for c in ("contact_O", "contact_L", "endcore_O", "endcore_L") if c in wdf]
    print(wdf[cols].to_string(index=False, float_format="%.2f"))

    figs(a, res, redges, tedges, wdf, L, Od, disc)
    json.dump(dict(tmax_ns=a.tmax_ns, discard_ns=a.discard_ns, L=sorted(names)), open(os.path.join(a.out, "meta.json"), "w"))


def figs(a, res, redges, tedges, wdf, L, Od, disc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    col = {"O_all": "#8a8a8a", "O_same": "#2a6fb0", "L": "#d0632a"}
    lab = {"O_all": "OpenABC rules, 56 windows", "O_same": "OpenABC rules, same 26 windows", "L": "LAMMPS rules, 26 windows"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for i, key in enumerate(("W", "Wj")):
        for s in ("O_all", "O_same", "L"):
            r = res[s]; e = np.nanstd(r[key + "b"], 0, ddof=1) / np.sqrt(3)
            ax[i].plot(r["rc"], r[key], "-", color=col[s], lw=1.8 if s != "O_all" else 1.2,
                       ls="--" if s == "O_all" else "-", label=lab[s])
            if s != "O_all":
                ax[i].fill_between(r["rc"], r[key] - e, r[key] + e, color=col[s], alpha=0.18, lw=0)
        ax[i].set_xlim(45, 145); ax[i].set_xlabel("r (Å)"); ax[i].set_ylabel("자유에너지 W(r) (kT)")
        ax[i].set_title("raw" if key == "W" else "2 kT ln r removed", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "pmf1d_compare.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.0))
    vmax = 12
    for k, s in enumerate(("O_same", "L")):
        F = res[s]["F2"]
        m = ax[k].pcolormesh(redges, tedges, F.T, cmap="viridis", vmin=0, vmax=vmax, shading="flat")
        ax[k].set_title(lab[s], fontsize=10); fig.colorbar(m, ax=ax[k], label="자유에너지 F(r, θ) (kT)")
    D = res["L"]["F2"] - res["O_same"]["F2"]
    m = ax[2].pcolormesh(redges, tedges, D.T, cmap="RdBu_r", vmin=-4, vmax=4, shading="flat")
    ax[2].set_title("LAMMPS - OpenABC (same windows)", fontsize=10); fig.colorbar(m, ax=ax[2], label="자유에너지 차이 ΔF (kT)")
    for x in ax:
        x.set_xlim(40, 150); x.set_ylim(0, 180); x.set_xlabel("r (Å)"); x.set_ylabel("θ (deg)")
        for _, w in wdf.iterrows():
            x.plot(w.r0, w.t0, "+", color="w" if x is not ax[2] else "k", ms=5, mew=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "pmf2d_compare.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for t0, mk in zip(sorted(wdf.t0.unique()), "osD^v"):
        s = wdf[wdf.t0 == t0]
        ax[0].errorbar(s.r_mean_O, s.r_mean_L, xerr=s.r_se_O, yerr=s.r_se_L, fmt=mk, ms=5, capsize=2, label=f"θ0 {t0:.0f}°")
    ax[0].plot([45, 140], [45, 140], "k-", lw=0.6); ax[0].set_xlabel("<r> OpenABC (Å)"); ax[0].set_ylabel("<r> LAMMPS (Å)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].bar(np.arange(len(wdf)), wdf.dr, color=np.where(np.abs(wdf.z_r) > 3, "#d0632a", "#9bb7d4"))
    ax[1].set_xticks(np.arange(len(wdf))); ax[1].set_xticklabels(wdf.window, rotation=90, fontsize=7)
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_ylabel("Δ<r> LAMMPS - OpenABC (Å)")
    ax[1].set_title("orange: |z| > 3 (3-block SE)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "windows_compare.png"), dpi=200); plt.close(fig)

    n = len(L); nc = 6; nr = int(np.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 1.9 * nr), sharex=True, squeeze=False)
    order = sorted(L, key=lambda w: (w["t0"], w["r0"]))
    for x, w in zip(ax.ravel(), order):
        if w["name"] in Od:
            o = Od[w["name"]]
            x.plot(o["time"] / 1000, o["r"], lw=0.4, color=col["O_same"])
        x.plot(w["time"] / 1000, w["r"], lw=0.4, color=col["L"])
        x.axhline(w["r0"], color="k", ls="--", lw=0.6); x.axvline(disc / 1000, color="0.5", lw=0.6)
        x.set_title(w["name"], fontsize=8); x.tick_params(labelsize=7)
    for x in ax.ravel()[n:]:
        x.axis("off")
    fig.supxlabel("time (ns)  — blue OpenABC, orange LAMMPS rules"); fig.supylabel("r (Å)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "r_timeseries_compare.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
