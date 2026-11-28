"""Ions around the 12-mer array from one checkpoint snapshot (snapshot_<step>.npz written on the MD PC).

    python array_ions.py <snapshot.npz> [--out out/array_n12_l20_Mg1mM/ions] [--render]

npz keys: pos (all particles, nm), species ('macro' / 'Mg' / 'Cl' / 'Na'), box, step, time_ns.
The macromolecule (first 23,590 particles, cg_macro.pdb order) is made whole by minimum-image steps
between consecutive beads; each ion is put in the periodic image nearest the macromolecule centroid
(the array is ~40 nm across, the box 150 nm).

Reports (summary.json, interfaces.csv):
  Mg within 1 nm of DNA P (compare obs.csv mg_within_1nm_of_P)
  per nucleosome: Mg / Cl within 1 nm of its acidic-patch beads, and H4 / other tail beads within 1 nm
  per stacked pair (i, j): ions within 1.2 nm of the patch beads of BOTH partners ("between the patches"),
  minimum patch-patch distance, minimum H4 tail - partner patch distance
--render: ChimeraX stills (whole array with Mg near the macromolecule; zoom on each stacked interface).
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from array_tails import topology, N, NP, NI, NRL, TAILS  # noqa: E402

NM = N * NP + 2 * NI
PAIRS = [(2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9), (10, 12), (1, 2), (9, 10)]
CHIMERAX = r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe"


def whole(X, L):
    Y = X.copy()
    for i in range(1, len(Y)):
        d = Y[i] - Y[i - 1]
        Y[i] -= L * np.round(d / L)
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snap")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "array_n12_l20_Mg1mM", "ions"))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--img", default=os.path.join(HERE, "report", "ppt_assets", "array"))
    ap.add_argument("--pairs", default=None, help="stacked pairs, e.g. 1-3,2-4 (1-based); default run1 list")
    ap.add_argument("--zoom", default="4-6,6-8,3-5", help="pairs rendered as interface close-ups")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pairs = [tuple(int(x) for x in q.split("-")) for q in a.pairs.split(",")] if a.pairs else PAIRS
    zoom = [tuple(int(x) for x in q.split("-")) for q in a.zoom.split(",")]
    S = np.load(a.snap, allow_pickle=True)
    pos = S["pos"].astype(float).reshape(-1, 3)
    sp = np.array([str(x) for x in S["species"]])
    box = np.array(S["box"], float)
    L = np.diag(box) if box.ndim == 2 else box
    assert (sp[:NM] == "macro").all() and len(sp) - NM == (sp != "macro").sum(), "macro must come first"
    if "pos_centred" in S.files:   # macro unwrapped, ions minimum-imaged around the macro centre (MD PC export)
        pc = S["pos_centred"].astype(float).reshape(-1, 3)
        X, ions = pc[:NM], pc[NM:]
    else:
        # macro_whole: the export already keeps the macromolecule whole (e.g. all.f32); whole() would break it
        # wherever consecutive beads of different chains are legitimately > L/2 apart
        X = pos[:NM].copy() if ("macro_whole" in S.files and bool(S["macro_whole"])) else whole(pos[:NM], L)
        # each ion goes to the periodic image nearest to the closest nucleosome (the array can be wider than half a
        # small box, so imaging around the overall centroid misplaces ions near the array ends)
        C = np.stack([X[k * NP:(k + 1) * NP].mean(0) for k in range(N)])
        I = pos[NM:]
        best = np.full(len(I), np.inf); ions = I.copy()
        for c in C:
            d = I - c; d -= L * np.round(d / L)
            r = (d ** 2).sum(1); m = r < best
            best[m] = r[m]; ions[m] = c + d[m]
    isp = sp[NM:]
    owner, kind, patch, copy, ncopy, link_of = topology()
    recs = [l for l in open(os.path.join(os.path.dirname(a.snap), "cg_macro.pdb")) if l.startswith("ATOM")]
    names = np.array([l[12:16].strip() for l in recs])
    isP = (np.arange(NM) >= N * NP) & (names == "P")
    mg, cl, na = ions[isp == "Mg"], ions[isp == "Cl"], ions[isp == "Na"]
    Tm, Tc = cKDTree(mg), cKDTree(cl)
    Tn = cKDTree(na) if len(na) else None
    def near(tree, pts, r):
        hit = set()
        if tree is None:
            return hit
        for l in tree.query_ball_point(pts, r):
            hit.update(l)
        return hit
    out = dict(step=int(S["step"]), time_ns=float(S["time_ns"]), n_Mg=len(mg), n_Cl=len(cl),
               mg_within_1nm_of_P=len(near(Tm, X[isP], 1.0)), n_Na=len(na), na_within_1nm_of_P=len(near(Tn, X[isP], 1.0)),
               cl_within_1nm_of_P=len(near(Tc, X[isP], 1.0)))
    nuc_rows = []
    for k in range(N):
        pk = X[patch & (owner == k)]
        h4 = X[(kind == "H4") & (owner == k)]
        mg_p = near(Tm, pk, 1.0); cl_p = near(Tc, pk, 1.0)
        # positive tail beads of OTHER nucleosomes and H4 near this patch
        Tk = cKDTree(pk)
        other_tail = np.isin(kind, TAILS) & (owner != k) & (owner >= 0)
        d, _ = Tk.query(X[other_tail], distance_upper_bound=1.0)
        oth_h4 = ((kind[other_tail] == "H4") & np.isfinite(d)).sum()
        nuc_rows.append(dict(nuc=k + 1, mg_patch=len(mg_p), na_patch=len(near(Tn, pk, 1.0)), cl_patch=len(cl_p), other_tail_beads_patch=int(np.isfinite(d).sum()),
                             other_H4_beads_patch=int(oth_h4)))
    pair_rows = []
    for i, j in pairs:
        pa, pb = X[patch & (owner == i - 1)], X[patch & (owner == j - 1)]
        ha, hb = X[(kind == "H4") & (owner == i - 1)], X[(kind == "H4") & (owner == j - 1)]
        dpp = np.linalg.norm(pa[:, None] - pb[None], axis=-1).min()
        dh = min(np.linalg.norm(ha[:, None] - pb[None], axis=-1).min(), np.linalg.norm(hb[:, None] - pa[None], axis=-1).min())
        mg_between = near(Tm, pa, 1.2) & near(Tm, pb, 1.2)
        cl_between = near(Tc, pa, 1.2) & near(Tc, pb, 1.2)
        na_between = near(Tn, pa, 1.2) & near(Tn, pb, 1.2)
        pair_rows.append(dict(i=i, j=j, patch_patch_nm=round(float(dpp), 2), H4_partner_patch_nm=round(float(dh), 2),
                              mg_between=len(mg_between), na_between=len(na_between), cl_between=len(cl_between)))
    out["nucleosomes"] = nuc_rows; out["pairs"] = pair_rows
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    import pandas as pd
    pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, "interfaces.csv"), index=False)
    pd.DataFrame(nuc_rows).to_csv(os.path.join(a.out, "patches.csv"), index=False)
    print({k: out[k] for k in ("step", "time_ns", "n_Mg", "n_Cl", "n_Na", "mg_within_1nm_of_P", "na_within_1nm_of_P")})
    print(pd.DataFrame(pair_rows).to_string(index=False)); print(pd.DataFrame(nuc_rows).to_string(index=False))
    if a.render:
        render(X, mg, cl, kind, owner, patch, recs, out, a.img, zoom, na)


CX = r'''
import json, os, sys, traceback
from chimerax.core.commands import run
work = sys.argv[1]
try:
    J = json.load(open(os.path.join(work, "job.json")))
    run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.5; camera ortho")
    for job in J["jobs"]:
        run(session, "close")
        run(session, f'open "{job["pdb"]}"')
        run(session, "hide #1 atoms; style #1 sphere")
        for n in range(12):
            run(session, f"color #1/{J['pch'][n]} {J['pcol'][n]}; color #1/{J['dch'][n]} {J['dcol'][n]}")
        for cmd in job.get("recolor", []):
            run(session, cmd)
        run(session, "show #1 & nucleic; size #1 & nucleic atomRadius 3.0")
        run(session, "show #1 & protein; size #1 & protein atomRadius 2.4")
        run(session, "color #1 & @@bfactor=2 #c0392b; size #1 & @@bfactor=2 atomRadius 3.0")   # H4 tails
        run(session, "color #1 & @@bfactor=3 #e8c547; size #1 & @@bfactor=3 atomRadius 3.6")   # acidic patch
        run(session, "show #1/Z,Y; color #1/Z #18a558; size #1/Z atomRadius 3.4; color #1/Y #8e44ad; size #1/Y atomRadius 2.6; show #1/X; color #1/X #7f8c8d; size #1/X atomRadius 2.2")
        if job.get("hide"):
            run(session, f"hide #1/{job['hide']}")
            run(session, f"hide #1/{job['hide']} target a")
        run(session, "view")
        run(session, f"zoom {job.get('zoom', 0.95)}")
        run(session, f'save "{job["png"]}" width {J["w"]} height {J["h"]} supersample 3')
except Exception:
    open(os.path.join(work, "cx_error.txt"), "w").write(traceback.format_exc())
run(session, "exit")
'''


def render(X, mg, cl, kind, owner, patch, recs, out, img, zoom=((4, 6), (6, 8), (3, 5)), na=None):
    PCH, DCH = "ABCDEFGHIJKL", "abcdefghijkl"
    chain = []
    for i, l in enumerate(recs):
        if i < N * NP:
            chain.append(PCH[i // NP])
        else:
            st = l[21]; res = int(l[22:26])
            bp = res if st == "I" else (N * 147 + (N - 1) * (NRL - 147)) - 1 - res
            chain.append(DCH[min(N - 1, int((bp + (NRL - 147) / 2) // NRL))])
    flag = np.zeros(NM, int); flag[kind == "H4"] = 2; flag[patch] = 3
    T = cKDTree(X)
    work = tempfile.mkdtemp(prefix="cxions_")
    odd, even = ("#4d6b8f", "#a9bdd4"), ("#d98c26", "#efc68c")
    jobs = []

    def write(path, sel, Xr, ions_r):
        lines = []
        for i in np.where(sel)[0]:
            l = recs[i]; x, y, z = Xr[i]
            lines.append(f"ATOM  {(i % 99999) + 1:5d} {l[12:16]} {l[17:20]} {chain[i]}{int(l[22:26]) % 10000:4d}    {x:8.2f}{y:8.2f}{z:8.2f}  1.00{flag[i]:6.2f}          {'C' if i < N * NP else 'P':>2s}")
        for ch, (P, nm) in zip("ZYX", ions_r):
            for n, (x, y, z) in enumerate(P):
                lines.append(f"HETATM{n % 99999 + 1:5d} {nm:<4s} {nm:>3s} {ch}{n % 10000:4d}    {x:8.2f}{y:8.2f}{z:8.2f}  1.00  0.00          {nm[:2]:>2s}")
        open(path, "w").write("\n".join(lines) + "\nEND\n")

    # whole array: Mg within 1 nm of macro only (bound layer), Cl hidden
    core_idx = np.concatenate([np.arange(a - 1, b) for a, b in [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]])
    C = np.stack([X[k * NP + core_idx].mean(0) for k in range(N)])
    w, v = np.linalg.eigh(np.cov((C - C.mean(0)).T)); R = v[:, ::-1].copy()
    if np.linalg.det(R) < 0: R[:, 2] *= -1
    c0 = X.mean(0)
    rot = lambda P: (P - c0) @ R * 10.0
    mgb = mg[np.isfinite(T.query(mg, distance_upper_bound=1.0)[0])]
    p = os.path.join(work, "all.pdb"); write(p, np.ones(NM, bool), rot(X), [(rot(mgb), "MG")])
    jobs.append(dict(pdb=p.replace("\\", "/"), png=os.path.abspath(os.path.join(img, "array_ions_all.png")).replace("\\", "/")))
    # interface zooms: the two nucleosomes (+ their DNA chains), ions within 2 nm of either, viewed side-on
    for i, j in zoom:
        sel = (owner == i - 1) | (owner == j - 1)
        sel &= kind != "linker"
        ci, cj = C[i - 1], C[j - 1]
        ax = (cj - ci) / np.linalg.norm(cj - ci)
        up = np.cross(ax, [0, 0, 1.0]); up /= np.linalg.norm(up); z = np.cross(ax, up)
        Rz = np.stack([ax, up, z], 1)
        mid = (ci + cj) / 2
        rotz = lambda P: (P - mid) @ Rz * 10.0
        Ts = cKDTree(X[sel])
        mgs = mg[np.isfinite(Ts.query(mg, distance_upper_bound=1.5)[0])]
        cls = cl[np.isfinite(Ts.query(cl, distance_upper_bound=1.5)[0])]
        ion_list = [(rotz(mgs), "MG"), (rotz(cls), "CL")]
        if na is not None and len(na):
            nas = na[np.isfinite(Ts.query(na, distance_upper_bound=1.5)[0])]
            ion_list.append((rotz(nas), "NA"))
        p = os.path.join(work, f"pair{i}_{j}.pdb"); write(p, sel, rotz(X), ion_list)
        jobs.append(dict(pdb=p.replace("\\", "/"), zoom=0.9,
                         recolor=[f"color #1/{PCH[j - 1]} #4d6b8f; color #1/{DCH[j - 1]} #a9bdd4",
                                  f"color #1/{PCH[i - 1]} #d98c26; color #1/{DCH[i - 1]} #efc68c"],
                         png=os.path.abspath(os.path.join(img, f"array_ions_pair{i}_{j}.png")).replace("\\", "/")))
    J = dict(jobs=jobs, pch=list(PCH), dch=list(DCH), w=1600, h=1000,
             pcol=[(odd if n % 2 == 0 else even)[0] for n in range(N)], dcol=[(odd if n % 2 == 0 else even)[1] for n in range(N)])
    json.dump(J, open(os.path.join(work, "job.json"), "w"))
    s = os.path.join(work, "cx.py"); open(s, "w").write(CX)
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{s}" "{work}"'], check=True)
    e = os.path.join(work, "cx_error.txt")
    if os.path.exists(e):
        print(open(e).read()); raise SystemExit(1)
    for jb in jobs: print(jb["png"], os.path.exists(jb["png"]))


if __name__ == "__main__":
    main()
