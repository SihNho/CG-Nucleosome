"""Ions around the 12-mer array over time, from all.f32 (all particles every 0.5 ns, frame k = (k+1)*0.5 ns).
    python array_ions_series.py --run ../array/n12_l20_Na150Mg2_box75/run1 --out out/array_n12_l20_Na150Mg2_box75/ions
                                [--t0 50 --t1 100 --every 2.5] [--pairs 1-3,...] [--render-at 100 --zoom 6-8,9-11 --img ...]
For each selected frame a snapshot npz (keys as array_ions.py expects) is written to <out>/snap and
array_ions.py is run on it; per-frame summaries go to <out>/t<time>/ and the frame means to
<out>/series_summary.json, series_pairs.csv, series_patches.csv.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=50.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--every", type=float, default=2.5)
    ap.add_argument("--pairs", default="1-3,2-4,3-5,4-6,5-7,6-8,7-9,8-10,9-11,10-12")
    ap.add_argument("--render-at", type=float, default=None)
    ap.add_argument("--zoom", default="6-8,9-11")
    ap.add_argument("--img", default=None)
    a = ap.parse_args()
    setup = json.load(open(os.path.join(a.run, "setup.json")))
    npart, box = setup["particles"], float(setup["box_nm"])
    sp = pd.read_csv(os.path.join(a.run, "particles.csv"))["species"].values
    species = np.where(np.isin(sp, ["Na", "Mg", "Cl"]), sp, "macro")
    q = pd.read_csv(os.path.join(a.run, "particles.csv"))["charge_e"].values
    A = np.memmap(os.path.join(a.run, "all.f32"), "<f4", "r")
    nfr = A.size // (npart * 3)
    A = A[: nfr * npart * 3].reshape(nfr, npart, 3)
    t = 0.5 * (np.arange(nfr) + 1)
    sel = [k for k in range(nfr) if a.t0 - 1e-6 <= t[k] <= a.t1 + 1e-6 and abs((t[k] - a.t0) / a.every - round((t[k] - a.t0) / a.every)) < 1e-6]
    if a.render_at is not None:
        kr = int(round(a.render_at / 0.5)) - 1
        if kr not in sel and 0 <= kr < nfr:
            sel.append(kr)
    snapd = os.path.join(a.out, "snap"); os.makedirs(snapd, exist_ok=True)
    shutil.copy(os.path.join(a.run, "cg_macro.pdb"), snapd)
    S, P, N = [], [], []
    for k in sorted(sel):
        tk = float(t[k])
        f = os.path.join(snapd, f"snapshot_{tk:05.1f}ns.npz")
        np.savez(f, pos=np.asarray(A[k]), species=species, charge=q, box=np.array([box] * 3), step=int(round(tk * 1e5)),
                 time_ns=tk, macro_f32_frame=k, macro_whole=True)
        od = os.path.join(a.out, f"t{tk:05.1f}")
        cmd = [sys.executable, os.path.join(HERE, "array_ions.py"), f, "--out", od, "--pairs", a.pairs]
        if a.render_at is not None and abs(tk - a.render_at) < 1e-6:
            cmd += ["--render", "--zoom", a.zoom] + (["--img", a.img] if a.img else [])
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout, r.stderr); raise SystemExit(1)
        js = json.load(open(os.path.join(od, "summary.json")))
        S.append({k2: js[k2] for k2 in js if not isinstance(js[k2], list)})
        P.append(pd.read_csv(os.path.join(od, "interfaces.csv")).assign(t=tk))
        N.append(pd.read_csv(os.path.join(od, "patches.csv")).assign(t=tk))
        if abs(tk - (a.render_at or -1)) > 1e-6:
            os.remove(f)
        print(f"t {tk:6.1f} ns  Mg@P {js['mg_within_1nm_of_P']}  Na@P {js['na_within_1nm_of_P']}")
    S = pd.DataFrame(S); P = pd.concat(P); N = pd.concat(N)
    S.to_csv(os.path.join(a.out, "series_global.csv"), index=False)
    P.to_csv(os.path.join(a.out, "series_pairs.csv"), index=False)
    N.to_csv(os.path.join(a.out, "series_patches.csv"), index=False)
    win = S[(S.time_ns >= a.t0) & (S.time_ns <= a.t1)]
    out = dict(frames=len(win), t0=float(win.time_ns.min()), t1=float(win.time_ns.max()),
               mean={c: float(win[c].mean()) for c in win.columns if c not in ("step", "time_ns")},
               pairs=P.groupby(["i", "j"])[["patch_patch_nm", "H4_partner_patch_nm", "mg_between", "na_between", "cl_between"]].mean().round(2).reset_index().to_dict("records"),
               patches=N.groupby("nuc")[["mg_patch", "na_patch", "cl_patch", "other_tail_beads_patch", "other_H4_beads_patch"]].mean().round(2).reset_index().to_dict("records"))
    json.dump(out, open(os.path.join(a.out, "series_summary.json"), "w"), indent=1)
    print(json.dumps(out["mean"], indent=1))
    print(pd.DataFrame(out["pairs"]).to_string(index=False)); print(pd.DataFrame(out["patches"]).to_string(index=False))


if __name__ == "__main__":
    main()
