"""Bare-DNA stiffness of the ported 3SPN.2C + explicit-ion model.

  python dna_stiffness.py --free <bare free run> [--clamp <run> ...] [--mt <csv> --mt-bp <N>] --out <dir>

1. Persistence length from the tangent correlation of the helical axis (running mean of bp centres over 10 bp)
   in a force-free run:  <t(0).t(s)> = exp(-s/Lp), fitted for s <= --smax nm, 10 bp trimmed at each end.
2. Force-extension from force-clamp runs (mean z extension over the second half of each run), fitted with the
   Marko-Siggia WLC (Lp free, contour fixed to rise x (nbp - 1) unless --fit-L). Short DNA (L ~ Lp) makes
   Marko-Siggia approximate; quote Lp from (1) as the primary number.
3. MT comparison (optional): a CSV with columns F_pN, ext_nm (e.g. a DNA-only force-extension curve exported
   from the MT analysis), fitted the same way (extensible WLC, Odijk, valid above ~0.5 pN) with --mt-bp as the
   contour in bp. The comparison is on Lp (and normalised extension vs force), since lengths differ.
Literature anchor: 3SPN.2C gives Lp ~ 50 nm at 150 mM NaCl in Debye-Hueckel (Freeman 2014); experiment ~50 nm.
Outputs: <out>/dna_stiffness.json, <out>/tangent_corr.png, <out>/force_extension.png
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy.optimize import curve_fit, brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

KT = 4.114   # pN nm at 298 K; 300 K -> 4.142
KT300 = 4.142


def ms_force(x_rel, Lp, kT=KT300):
    """Marko-Siggia force (pN) for relative extension x/L."""
    x = np.clip(x_rel, 0, 0.999)
    return kT / Lp * (0.25 / (1 - x) ** 2 - 0.25 + x)


def ms_ext(F, Lp, kT=KT300):
    return np.array([brentq(lambda x: ms_force(x, Lp, kT) - f, 0, 0.999) for f in np.atleast_1d(F)])


def odijk_ext(F, Lp, L, S=1000.0, kT=KT300):
    return L * (1 - 0.5 * np.sqrt(kT / (F * Lp)) + F / S)


def tangent_lp(run, skip_ns, smax, trim=10, w=10):
    import flex_model as fm, nucl_geom as ng
    from openabc.utils.helper_functions import parse_pdb
    setup = json.load(open(f"{run}/setup.json"))
    idx = ng.NuclIndex(parse_pdb(f"{run}/cg_macro.pdb"), fm.tail_mask())
    X = np.fromfile(f"{run}/macro.f32", np.float32).reshape(-1, setup["n_macro"], 3).astype(float)
    t_frame = setup["frame_every"] * setup["dt"] * 1e-6        # ns
    X = X[int(skip_ns / t_frame):]
    acc = None; cnt = None; rise = []
    for x in X:
        ax = ng.axis_points(x, idx, w)[trim:-trim]
        seg = np.diff(ax, axis=0); ln = np.linalg.norm(seg, axis=1); rise.append(ln.mean()); u = seg / ln[:, None]
        n = len(u)
        c = np.array([(u[:n - k] * u[k:]).sum(1).mean() for k in range(n)])
        acc = c if acc is None else acc + c; cnt = 1 if cnt is None else cnt + 1
    c = acc / cnt; r = float(np.mean(rise)); s = np.arange(len(c)) * r
    m = (s > 0) & (s <= smax) & (c > 0.05)
    p = np.polyfit(s[m], np.log(c[m]), 1, w=np.sqrt(c[m]))
    Lp = -1 / p[0]
    # block error: 3 blocks
    blocks = []
    for B in np.array_split(np.arange(len(X)), 3):
        if len(B) < 3:
            continue
        cc = np.zeros(len(c))
        for x in X[B]:
            ax = ng.axis_points(x, idx, w)[trim:-trim]; seg = np.diff(ax, axis=0)
            u = seg / np.linalg.norm(seg, axis=1)[:, None]; n = len(u)
            cc += np.array([(u[:n - k] * u[k:]).sum(1).mean() for k in range(n)])
        cc /= len(B); mm_ = m & (cc > 0.05)
        blocks.append(-1 / np.polyfit(s[mm_], np.log(cc[mm_]), 1)[0])
    return dict(Lp_nm=float(Lp), Lp_blocks=[float(b) for b in blocks], rise_nm=r, n_frames=len(X)), s, c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", default=""); ap.add_argument("--clamp", nargs="*", default=[])
    ap.add_argument("--skip-ns", type=float, default=2.0); ap.add_argument("--smax", type=float, default=30.0)
    ap.add_argument("--fit-L", action="store_true")
    ap.add_argument("--mt", default=""); ap.add_argument("--mt-bp", type=int, default=0)
    ap.add_argument("--out", default="dna_stiffness")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    if a.free:
        r, s, c = tangent_lp(a.free, a.skip_ns, a.smax)
        res["tangent"] = r
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.semilogy(s, np.clip(c, 1e-3, None), ".", ms=3, label="simulation")
        ax.semilogy(s, np.exp(-s / r["Lp_nm"]), "-", label=f"exp(-s/{r['Lp_nm']:.0f} nm)")
        ax.semilogy(s, np.exp(-s / 50), ":", c="k", label="Lp = 50 nm")
        ax.set_xlabel("s (nm)"); ax.set_ylabel("<t(0).t(s)>"); ax.legend(); fig.tight_layout()
        fig.savefig(f"{a.out}/tangent_corr.png", dpi=130); plt.close(fig)
        print(f"tangent-correlation Lp = {r['Lp_nm']:.1f} nm (blocks {', '.join(f'{b:.0f}' for b in r['Lp_blocks'])}), "
              f"axis rise {r['rise_nm']:.3f} nm/bp, {r['n_frames']} frames")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    if a.clamp:
        rows = []
        for run in a.clamp:
            st = json.load(open(f"{run}/setup.json")); o = pd.read_csv(f"{run}/obs.csv")
            o = o[o["time_ps"] >= o["time_ps"].iloc[-1] / 2]
            rows.append(dict(run=run, F=st["force"], ext=o["ext_z_nm"].mean(), sem=o["ext_z_nm"].std() / np.sqrt(len(o) / 20),
                             nbp=st["nbp"]))
        D = pd.DataFrame(rows).sort_values("F")
        L = 0.34 * (D["nbp"].iloc[0] - 1)
        if a.fit_L:
            (Lp, L), _ = curve_fit(lambda F, Lp, L: L * ms_ext(F, Lp), D["F"], D["ext"], p0=(50, L))
        else:
            (Lp,), _ = curve_fit(lambda F, Lp: L * ms_ext(F, Lp), D["F"], D["ext"], p0=(50,), bounds=(1, 1000))
        res["force_extension"] = dict(Lp_nm=float(Lp), L_nm=float(L), points=D.to_dict("records"))
        ff = np.linspace(D["F"].min() * 0.8, D["F"].max() * 1.1, 100)
        ax.errorbar(D["ext"] / L, D["F"], xerr=D["sem"] / L, fmt="o", label=f"sim ({D['nbp'].iloc[0]} bp)")
        ax.plot(ms_ext(ff, Lp), ff, "-", label=f"MS fit Lp {Lp:.0f} nm")
        print(f"force-extension (Marko-Siggia, L {L:.1f} nm): Lp = {Lp:.1f} nm")
    if a.mt:
        M = pd.read_csv(a.mt); M = M[M["F_pN"] > 0.5]
        L = 0.34 * a.mt_bp
        (Lp, S), _ = curve_fit(lambda F, Lp, S: odijk_ext(F, Lp, L, S), M["F_pN"], M["ext_nm"], p0=(50, 1000))
        res["mt"] = dict(Lp_nm=float(Lp), S_pN=float(S), L_nm=L, n=len(M))
        ax.plot(M["ext_nm"] / L, M["F_pN"], ".", ms=2, alpha=0.4, label=f"MT DNA-only (Lp {Lp:.0f} nm)")
        print(f"MT DNA-only (extensible WLC, L {L:.0f} nm): Lp = {Lp:.1f} nm, S = {S:.0f} pN")
    ff = np.linspace(0.05, 20, 200)
    ax.plot(ms_ext(ff, 50), ff, ":", c="k", label="WLC Lp 50 nm")
    ax.set_xlabel("extension / contour"); ax.set_ylabel("force (pN)"); ax.set_yscale("log"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.out}/force_extension.png", dpi=130); plt.close(fig)
    json.dump(res, open(f"{a.out}/dna_stiffness.json", "w"), indent=1)
