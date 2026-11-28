"""H4 tail conformation and position in the 12-mer array (macro.f32, frames after --t0).

    python array_h4.py [--t0 50]

Per H4 tail copy (2 per nucleosome, 24 in all) and frame, in the frame of its own nucleosome
(centre = core-residue geometric centre as in the pair CV; z along the disk normal = smallest
principal axis of its 147 bp strand-I sugars, sign chosen so the tail's face is +z):
  rg, ee            radius of gyration / first-last bead distance (Å)
  z, rho            tail-bead mean height above the disk mid-plane and distance from the disk axis (Å)
  own_dna, own_core residues (of 23) within 1 nm of own DNA / own non-tail histone beads
  partner           residues within 1 nm of another nucleosome (any part); patch: of its acidic patch
  face_partner      is there a stacked nucleosome on this tail's face (other core centre with
                    |z| > 40 Å on that side and lateral offset < 60 Å)
Same numbers as the "tails" tab of the pair runs, so the two can be put side by side.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from array_tails import topology, N, NP, NI, NRL  # noqa: E402

CEN = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--t0", type=float, default=50.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "array_n12_l20_Mg1mM"))
    a = ap.parse_args()
    NM = N * NP + 2 * NI
    M = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    M = M[: M.size // (NM * 3) * NM * 3].reshape(-1, NM, 3) * 10.0  # Å
    t = 0.5 * (np.arange(len(M)) + 1); fr = np.where((t > a.t0) & (t <= a.t1))[0]
    owner, kind, patch, copy, ncopy, link_of = topology()
    ci = np.concatenate([np.arange(s - 1, e) for s, e in CEN])
    h4c = sorted({copy[i] for i in np.where(kind == "H4")[0]})
    idx = {c: np.where(copy == c)[0] for c in h4c}
    rows = []
    for f in fr:
        X = M[f]
        C = np.stack([X[k * NP + ci].mean(0) for k in range(N)])
        nrm = []
        for k in range(N):
            S = X[N * NP + 3 * np.arange(k * NRL, k * NRL + 147)]
            w, v = np.linalg.eigh(np.cov((S - S.mean(0)).T)); nrm.append(v[:, 0])
        T_all = cKDTree(X)
        for c in h4c:
            ii = idx[c]; k = owner[ii[0]]; P = X[ii]
            n = nrm[k] * np.sign(((P.mean(0) - C[k]) @ nrm[k]) or 1.0)
            rel = P - C[k]; z = rel @ n; rho = np.linalg.norm(rel - np.outer(z, n), axis=1)
            g = P.mean(0)
            near = T_all.query_ball_point(P, 10.0)
            own_dna = own_core = partner = pat = 0
            for lst in near:
                lst = np.array(lst)
                o, kd = owner[lst], kind[lst]
                own_dna += np.any((o == k) & (kd == "dna"))
                own_core += np.any((o == k) & (kd == "core"))
                partner += np.any((o >= 0) & (o != k))
                pat += np.any(patch[lst] & (o != k))
            # stacked partner on this face?
            d = C - C[k]; dz = d @ n; lat = np.linalg.norm(d - np.outer(dz, n), axis=1)
            cand = [m for m in range(N) if m != k and dz[m] > 40 and lat[m] < 60]
            rows.append(dict(t=t[f], nuc=k + 1, copy=c, rg=np.sqrt(((P - g) ** 2).sum(1).mean()),
                             ee=np.linalg.norm(P[0] - P[-1]), z=z.mean(), rho=rho.mean(), own_dna=own_dna,
                             own_core=own_core, partner=partner, patch=pat,
                             face_partner=cand[0] + 1 if cand else 0,
                             face_partner_dz=dz[cand[0]] if cand else np.nan))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "h4_tails_frames.csv"), index=False, float_format="%.2f")
    D["faced"] = D.face_partner > 0
    g = D.groupby("faced")[["rg", "ee", "z", "rho", "own_dna", "own_core", "partner", "patch"]].mean()
    print("by whether the tail's face has a stacked partner:\n", g.round(1).to_string())
    print("\nfraction of frames with any partner contact / patch contact, by faced:")
    print(D.groupby("faced").apply(lambda x: pd.Series(dict(any_partner=(x.partner > 0).mean(), patch=(x.patch > 0).mean(),
                                                          n=len(x), dz=x.face_partner_dz.median()))).round(2).to_string())
    per = D.groupby(["nuc", "copy"]).agg(faced=("faced", "mean"), partner=("face_partner", lambda s: s.mode().iat[0]),
                                         z=("z", "mean"), rho=("rho", "mean"), own_dna=("own_dna", "mean"),
                                         contact=("partner", "mean")).round(1)
    print(per.to_string())


if __name__ == "__main__":
    main()
