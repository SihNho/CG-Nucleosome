"""Analyse pull_mono.py runs: time series, rip detection, tail contact partners.

  python analyze_pull.py <run dir> [<run dir> ...] --out <dir> [--rip-bp 8] [--skip-ns 0] [--tails]

Rip = drop of the wrapped span (outermost supported core contacts, recomputed from bound.u8; 9-row running median) by >= --rip-bp within --rip-window ns,
kept only if it persists for --rip-hold ns. Side: 1 if first_wrapped moved up (end-1 side unwrapped), 2 if
last_wrapped moved down, both if both. Reported force: the set force (clamp/ramp) or the spring force averaged
over 0.2 ns before the rip (velocity).
Outputs: <out>/<run>_timeseries.png, <out>/<run>_rips.csv, <out>/<run>_tails.csv (with --tails), <out>/summary.csv.
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import median_filter


def rips(o, rip_bp, window_ns, hold_ns):
    t = o["time_ps"].to_numpy() / 1000
    nw = median_filter(o["n_wrapped"].to_numpy().astype(float), 9, mode="nearest")
    fw = median_filter(o["first_wrapped"].to_numpy().astype(float), 9, mode="nearest")
    lw = median_filter(o["last_wrapped"].to_numpy().astype(float), 9, mode="nearest")
    dt = np.median(np.diff(t)) if len(t) > 1 else 1
    w = max(1, int(round(window_ns / dt))); hold = max(1, int(round(hold_ns / dt)))
    out, i = [], w
    while i < len(t) - hold:
        drop = nw[i - w] - nw[i]
        if drop >= rip_bp and nw[i:i + hold].max() <= nw[i - w] - rip_bp:
            j0, j1 = i - w, i
            k = j0 + int(np.argmax(nw[j0] - nw[j0:j1 + 1] >= rip_bp / 2))      # first row past half the drop
            side = ("1" if fw[j1] - fw[j0] >= rip_bp / 2 else "") + ("2" if lw[j0] - lw[j1] >= rip_bp / 2 else "")
            pre = (t >= t[k] - 0.2) & (t < t[k])
            out.append(dict(t_ns=t[k], F_pN=float(o["F_meas_pN"][pre].mean() if pre.any() else o["F_meas_pN"].iloc[k]),
                            d_bp=float(nw[j0] - nw[min(j1 + hold, len(t) - 1)]),
                            d_ext_nm=float(o["ext_z_nm"].iloc[min(j1 + hold, len(t) - 1)] - o["ext_z_nm"].iloc[j0]),
                            wrapped_before=float(nw[j0]), wrapped_after=float(nw[min(j1 + hold, len(t) - 1)]),
                            side=side or "?"))
            i = j1 + hold
        else:
            i += 1
    return pd.DataFrame(out)


def tails(run, rows_per_frame, setup):
    import flex_model as fm, nucl_geom as ng
    from openabc.utils.helper_functions import parse_pdb
    atoms = parse_pdb(f"{run}/cg_macro.pdb")
    idx = ng.NuclIndex(atoms, fm.tail_mask(setup.get("rigid_file") or None))
    nm, nbp = setup["n_macro"], setup["nbp"]
    X = np.fromfile(f"{run}/macro.f32", np.float32).reshape(-1, nm, 3)
    B = np.fromfile(f"{run}/bound.u8", np.uint8).reshape(-1, nbp).astype(bool)
    recs = []
    for f in range(len(X)):
        r = (f + 1) * rows_per_frame - 1
        if r >= len(B):
            break
        b = B[r]
        for nmn, v in idx.tail_partners(X[f].astype(float), b).items():
            recs.append(dict(frame=f, row=r, tail=nmn, wrappedDNA=v[0], freeDNA=v[1], core=v[2], none=v[3]))
    return pd.DataFrame(recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", default="pull_analysis")
    ap.add_argument("--rip-bp", type=float, default=8); ap.add_argument("--rip-window", type=float, default=1.0)
    ap.add_argument("--rip-hold", type=float, default=0.5); ap.add_argument("--skip-ns", type=float, default=0.0)
    ap.add_argument("--tails", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        setup = json.load(open(f"{run}/setup.json"))
        o = pd.read_csv(f"{run}/obs.csv")
        # recompute the wrapped span from the saved per-bp contact flags with the current definition
        import nucl_geom as ng
        B = np.fromfile(f"{run}/bound.u8", np.uint8).reshape(-1, setup["nbp"]).astype(bool)[:len(o)]
        o = o.iloc[:len(B)].copy()
        W = np.array([ng.wrapped_summary(b) for b in B])
        o["n_bound"], o["n_wrapped"], o["first_wrapped"], o["last_wrapped"] = W.T
        o = o[o["time_ps"] >= a.skip_ns * 1000].reset_index(drop=True)
        R = rips(o, a.rip_bp, a.rip_window, a.rip_hold)
        R.to_csv(f"{a.out}/{name}_rips.csv", index=False)
        t = o["time_ps"] / 1000
        fig, ax = plt.subplots(5, 1, figsize=(8, 11), sharex=True)
        ax[0].plot(t, o["F_meas_pN"], lw=0.6); ax[0].set_ylabel("force (pN)")
        ax[1].plot(t, o["ext_z_nm"], lw=0.6, label="z extension"); ax[1].plot(t, o["d_ee_nm"], lw=0.6, label="end-end")
        ax[1].axhline(setup["contour_nm"], ls=":", c="k"); ax[1].legend(fontsize=8); ax[1].set_ylabel("nm")
        ax[2].plot(t, o["n_wrapped"], lw=0.6, label="wrapped span")
        ax[2].plot(t, o["n_bound"], lw=0.6, label="bp within 1 nm of core"); ax[2].legend(fontsize=8); ax[2].set_ylabel("bp")
        ax[3].plot(t, o["first_wrapped"], lw=0.6, label="first wrapped bp")
        ax[3].plot(t, setup["nbp"] - 1 - o["last_wrapped"], lw=0.6, label="bp from end 2 to last wrapped")
        ax[3].legend(fontsize=8); ax[3].set_ylabel("bp")
        ax[4].plot(t, o["d_D1_T_nm"], lw=0.6, label="dimer 1 - tetramer"); ax[4].plot(t, o["d_D2_T_nm"], lw=0.6, label="dimer 2 - tetramer")
        ax[4].legend(fontsize=8); ax[4].set_ylabel("nm"); ax[4].set_xlabel("time (ns)")
        for r in R.itertuples():
            for x_ in ax:
                x_.axvline(r.t_ns, c="r", lw=0.5, alpha=0.6)
        ttl = f"{name}: {setup['mode']}"
        ttl += {"clamp": f" {setup['force']} pN", "ramp": f" {setup['force']} + {setup['rate']} pN/ns",
                "velocity": f" {setup['v']} nm/ns, k {setup['kv']} pN/nm", "free": ""}[setup["mode"]]
        ax[0].set_title(ttl + f"; {len(R)} rips (>= {a.rip_bp:g} bp)")
        fig.tight_layout(); fig.savefig(f"{a.out}/{name}_timeseries.png", dpi=130); plt.close(fig)
        half = o["time_ps"] >= o["time_ps"].iloc[-1] / 2
        row = dict(run=name, mode=setup["mode"], F_set=setup["force"], rate=setup["rate"], v=setup["v"],
                   t_end_ns=float(t.iloc[-1]), wrapped_start=float(o["n_wrapped"].iloc[:10].mean()),
                   wrapped_last_half=float(o.loc[half, "n_wrapped"].mean()),
                   ext_last_half=float(o.loc[half, "ext_z_nm"].mean()),
                   dDT_max=float(o[["d_D1_T_nm", "d_D2_T_nm"]].max().max()), n_rips=len(R),
                   rip_forces=";".join(f"{v:.1f}" for v in R["F_pN"]) if len(R) else "",
                   rip_sides=";".join(R["side"]) if len(R) else "", first_rip_ns=float(R["t_ns"].iloc[0]) if len(R) else np.nan)
        if a.tails and os.path.getsize(f"{run}/macro.f32"):
            T = tails(run, setup["frame_every"] // setup["obs_every"], setup)
            T.to_csv(f"{a.out}/{name}_tails.csv", index=False)
            m = T.groupby("tail")[["wrappedDNA", "freeDNA", "core", "none"]].mean()
            for tl, r in m.iterrows():
                row[f"{tl}_wrapped"] = round(r.wrappedDNA, 3); row[f"{tl}_free"] = round(r.freeDNA, 3)
                row[f"{tl}_core"] = round(r.core, 3)
        summ.append(row)
        print(f"{name}: {row['t_end_ns']:.1f} ns, wrapped {row['wrapped_start']:.0f} -> {row['wrapped_last_half']:.0f} bp, "
              f"{len(R)} rips {row['rip_forces']} pN sides {row['rip_sides']}, D-T max {row['dDT_max']:.2f} nm")
    pd.DataFrame(summ).to_csv(f"{a.out}/summary.csv", index=False)
