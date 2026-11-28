"""Sedimentation coefficient of the 12-mer array with the HullRad method (Fleming & Fleming, BPJ 2018).

    python array_hullrad.py [--run ../array/n12_l20_Mg1mM/run1] [--t0 50] [--every 2]

Lin & Zhang (eLife 2024, Fig. 3) report s from HullRad (1 mM MgCl2: 48.5 S). This applies the same
equations as HullRad v7 Sved() (third_party/HullRad.py, from jscatter 1.9.0.5) to the coarse-grained frames:
  M, vbar   from the residue composition (HullRad tables: amino acids; deoxynucleosides + 62.97 per P),
            vbar corrected -0.0025 to 20 C; Mg2+ not added
  hull      scipy ConvexHull of the CG beads (protein CA, DNA P/S/base), + 2.8 A hydration shell (area x 2.8)
  shape     prolate ellipsoid from Dmax and hull volume, Ft = sqrt(Perrin factor), Rh = R(hyd. volume) * Ft
  s         M (1 - vbar rho) / (N_A 6 pi eta Rh), water at 20 C
HullRad builds its hull from a reduced all-atom model (backbone + displaced CB, nucleic N/O/P). CG beads sit
inside that envelope, so the hull is a little small; the hull is also offset outward by delta = 2 and 4 A
(V + A delta + 4/3 pi delta^3, A + 4 pi delta^2 approx., Dmax + 2 delta) to bracket the effect.
Output: out/array_n12_l20_Mg1mM/hullrad.csv
"""
import argparse
import ast
import math
import os
import re
import sys

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from array_tails import N, NP, NI  # noqa: E402


def tables():
    src = open(os.path.join(HERE, "third_party", "HullRad.py"), encoding="utf-8").read()
    out = {}
    for name in ("AA_data", "NA_data"):
        m = re.search(name + r" = (\{.*?\n\})", src, re.S)
        txt = re.sub(r"#[^\n]*", "", m.group(1))
        out[name] = ast.literal_eval(txt)
    return out["AA_data"], out["NA_data"]


def sved(coords, M, vbar, delta=0.0):
    h = ConvexHull(coords)
    A, V = h.area, h.volume
    v = coords[h.vertices]
    D = np.sqrt(((v[:, None] - v[None]) ** 2).sum(-1)).max()
    if delta:
        V = V + A * delta + 4 / 3 * math.pi * delta ** 3
        A = A + 4 * math.pi * delta ** 2 + A * 0.0
        D = D + 2 * delta
    Vh = V + A * 2.8
    a = D / 2 - 3.0
    b = math.sqrt(3 * V / (4 * math.pi * a))
    if a > b:
        e = math.sqrt(1 - (b / a) ** 2)
        Ft = e / ((b / a) ** (2 / 3) * math.log((1 + e) / (b / a)))
    else:
        Ft = 1.0
    Ft = math.sqrt(Ft)
    Rh = (3 / (4 * math.pi) * Vh) ** (1 / 3) * Ft          # A
    eta, rho = 0.0100194, 0.998234
    fT = 6 * math.pi * eta * Rh * 1e-8
    s = M * (1 - vbar * rho) / (6.02214e23 * fT) * 1e13      # Svedberg
    return s, Rh, D, a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--t0", type=float, default=50.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "array_n12_l20_Mg1mM", "hullrad.csv"))
    a = ap.parse_args()
    AA, NA = tables()
    recs = [l for l in open(os.path.join(a.run, "cg_macro.pdb")) if l.startswith("ATOM")]
    num = mass = 0.0
    for l in recs:
        rn, nm = l[17:20], l[12:16].strip()
        if nm == "CA":
            m, _, vb, _ = AA[rn]; num += m * vb; mass += m
        elif nm == "S":                       # one sugar bead per nucleotide
            m, _, vb, _ = NA[rn.strip().rjust(3)]; num += m * vb; mass += m
        elif nm == "P":
            num += 62.97 * 0.501; mass += 62.97
    mass += 18.0
    vbar = num / mass - 0.0025
    NM = N * NP + 2 * NI
    X = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    X = X[: X.size // (NM * 3) * NM * 3].reshape(-1, NM, 3) * 10.0
    t = 0.5 * (np.arange(len(X)) + 1)
    rows = []
    fr = [0] + [f for f in range(len(X)) if a.t0 < t[f] <= a.t1][:: a.every]
    for f in fr:
        r = [t[f]]
        for d in (0.0, 2.0, 4.0):
            s, Rh, D, ab = sved(X[f].astype(float), mass, vbar, d)
            r += [s, Rh / 10]
        r += [D / 10, ab]
        rows.append(r)
    R = np.array(rows)
    hdr = "t_ns,s_S,Rh_nm,s_S_d2,Rh_nm_d2,s_S_d4,Rh_nm_d4,Dmax_nm,axial_ratio"
    np.savetxt(a.out, R, delimiter=",", header=hdr, comments="", fmt="%.4g")
    print(f"M = {mass / 1e6:.3f} MDa, vbar = {vbar:.4f} ml/g")
    print(f"t=0: s {R[0,1]:.1f} S (d2 {R[0,3]:.1f}, d4 {R[0,5]:.1f}), Rh {R[0,2]:.1f} nm, Dmax {R[0,7]:.1f} nm")
    S = R[1:]
    for lo, hi in ((a.t0, 100), (100, 1e9)):
        m = (S[:, 0] > lo) & (S[:, 0] <= hi)
        if m.any():
            print(f"{lo:g}-{min(hi, S[m,0].max()):g} ns ({m.sum()} frames): s {S[m,1].mean():.1f} ± {S[m,1].std():.1f} S "
                  f"(d2 {S[m,3].mean():.1f}, d4 {S[m,5].mean():.1f}); Rh {S[m,2].mean():.1f} nm; axial ratio {S[m,8].mean():.2f}")
    print("paper (HullRad, 1 mM MgCl2): 48.5 S; experiment ~52 S")


if __name__ == "__main__":
    main()
