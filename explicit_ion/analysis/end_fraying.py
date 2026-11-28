"""DNA end fraying per window: distance of the outermost base pairs (bp 1..3 from each of the 4 DNA ends).

Strand layout in cg_macro.pdb: DNA particles after the histone CA, 2 nucleosomes x 2 strands x 440 particles
(first residue S,B; then P,S,B), so the base of residue n (0-based) is particle 3n+1 within its strand.
Strand 1 residue n pairs with strand 2 residue 146-n.  A pair counts as open when the base-base distance
exceeds the frame-0 value + 0.2 nm.

    python end_fraying.py DATA_DIR [DATA_DIR ...] [--discard-ns 9.23] [--tmax-ns 40]
"""
import argparse
import glob
import os

import numpy as np

NB = 147


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="+")
    p.add_argument("--discard-ns", type=float, default=40 * 3 / 13)
    p.add_argument("--tmax-ns", type=float, default=40)
    p.add_argument("--nbp", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rows = []
    for data in a.data:
        tag = os.path.basename(os.path.normpath(data))
        for d in sorted(glob.glob(os.path.join(data, "r*_t*"))):
            mp = os.path.join(d, "macro.npy")
            if not os.path.isfile(mp):
                continue
            names = [l[12:16].strip() for l in open(os.path.join(d, "cg_macro.pdb")) if l.startswith("ATOM")]
            dna0 = names.index("S")
            X = np.load(mp, mmap_mode="r")
            t = 0.5 * (np.arange(len(X)) + 1)
            m = (t > a.discard_ns) & (t <= a.tmax_ns)
            st = [dna0 + 440 * k for k in range(4)]  # nuc1 s1, nuc1 s2, nuc2 s1, nuc2 s2
            pairs = []
            for n1, (s1, s2) in enumerate(((st[0], st[1]), (st[2], st[3]))):
                for n in range(a.nbp):
                    pairs.append((s1 + 3 * n + 1, s2 + 3 * (NB - 1 - n) + 1))          # end A of this DNA
                    pairs.append((s1 + 3 * (NB - 1 - n) + 1, s2 + 3 * n + 1))          # end B
            i, j = np.array(pairs).T
            D = np.linalg.norm(X[:, i] - X[:, j], axis=2)
            ref = D[0]
            op = D[m] > ref + 0.2
            # outermost pair only (n = 0): first 4 entries are n=0 of nuc1 ends A,B ... reorder via index
            outer = np.array([k for k, (_) in enumerate(pairs) if (k % (2 * a.nbp)) < 2])
            rows.append((tag, os.path.basename(d), op.mean(), op[:, outer].mean(), D[m].mean(), ref.mean()))
    print(f"{'set':28s} {'window':10s} {'open(1-%d bp)':>12s} {'open(bp1)':>9s} {'<d> nm':>7s} {'d0 nm':>6s}" % a.nbp)
    for r in rows:
        print(f"{r[0]:28s} {r[1]:10s} {r[2]:12.3f} {r[3]:9.3f} {r[4]:7.3f} {r[5]:6.3f}")
    for tag in dict.fromkeys(r[0] for r in rows):
        s = np.array([r[2:4] for r in rows if r[0] == tag])
        print(f"{tag}: mean open fraction bp1-{a.nbp} {s[:,0].mean():.3f}, bp1 {s[:,1].mean():.3f} ({len(s)} windows)")
    if a.out:
        import pandas as pd
        pd.DataFrame(rows, columns=["set", "window", f"open_bp1to{a.nbp}", "open_bp1", "d_mean_nm", "d0_nm"]).to_csv(a.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
