"""H4 tail conformation: an unstacked vs a stacked nucleosome of the 12-mer array, side view.

    python render_h4.py [--single 11] [--stacked 6] [--t0 50] [--every 2.5]

For each target nucleosome all macro.f32 frames after --t0 (every --every ns) are superposed on its
histone core (Kabsch on core-residue beads). The scene is the last frame; the H4 tails of the earlier
frames are drawn as thin faint traces, so the spread of tail conformations shows. Everything else
(own DNA and histones, partners) is pale and translucent; the acidic patches stay yellow.
View: the disk normal is vertical, the camera looks along the disk plane.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from array_tails import topology, N, NP, NI, NRL  # noqa: E402

CHIMERAX = r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe"
CEN = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]
NM = N * NP + 2 * NI

CX = r'''
import json, os, sys, traceback
from chimerax.core.commands import run
work = sys.argv[1]
try:
    J = json.load(open(os.path.join(work, "job.json")))
    run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.2; camera ortho")
    for job in J["jobs"]:
        run(session, "close")
        run(session, f'open "{job["pdb"]}"')
        m = "#1"
        run(session, f"cartoon hide {m}; hide {m} atoms; hide {m} target p")
        run(session, f"style {m} sphere")
        run(session, f"surface {m}/A resolution 6 gridSpacing 1.5 enclose {m}/A; color {m}/A #b9c3ce target s; transparency {m}/A 55 target s")
        if job.get("partners"):
            for ch in "BC"[: job["partners"]]:
                run(session, f"surface {m}/{ch} resolution 6 gridSpacing 1.5 enclose {m}/{ch}")
            run(session, f"color {m}/B,C #d9c9b2 target s; transparency {m}/B,C 75 target s")
            run(session, f"show {m}/b,c atoms; color {m}/b,c #eee6da; size {m}/b,c atomRadius 1.8; transparency {m}/b,c 80 target a")
        run(session, f"show {m}/a atoms; color {m}/a #c6ccd3; size {m}/a atomRadius 1.8; transparency {m}/a 60 target a")
        run(session, f"show {m}/A,B,C & @@bfactor=3 atoms; color {m}/A,B,C & @@bfactor=3 #e0b400; size {m}/A,B,C & @@bfactor=3 atomRadius 3.2")
        run(session, f"show {m}/E atoms; color {m}/E #e9a39a; size {m}/E atomRadius 1.0; transparency {m}/E 30 target a")
        run(session, f"show {m}/H atoms; color {m}/H #c0392b; size {m}/H atomRadius 2.8; color {m}/H & @@bfactor=5 #6e0f08")
        run(session, "view"); run(session, f"zoom {job.get('zoom', 0.92)}")
        run(session, f'save "{job["png"]}" width {J["w"]} height {J["h"]} supersample 3')
except Exception:
    open(os.path.join(work, "cx_error.txt"), "w").write(traceback.format_exc())
run(session, "exit")
'''


def kabsch(P, Q):
    """rotation R, translation t with P @ R + t ~ Q."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, qc - pc @ R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--single", type=int, default=11)
    ap.add_argument("--stacked", type=int, default=6)
    ap.add_argument("--t0", type=float, default=50.0)
    ap.add_argument("--every", type=float, default=2.5)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "report", "ppt_assets", "array"))
    a = ap.parse_args()
    M = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    M = M[: M.size // (NM * 3) * NM * 3].reshape(-1, NM, 3) * 10.0
    t = 0.5 * (np.arange(len(M)) + 1)
    step = int(round(a.every / 0.5))
    fr = [f for f in range(len(M)) if t[f] > a.t0][::step]
    last = len(M) - 1
    if fr[-1] != last: fr.append(last)
    owner, kind, patch, copy, ncopy, link_of = topology()
    recs = [l for l in open(os.path.join(a.run, "cg_macro.pdb")) if l.startswith("ATOM")]
    ci = np.concatenate([np.arange(s - 1, e) for s, e in CEN])
    work = tempfile.mkdtemp(prefix="cxh4_")
    jobs, info = [], {}
    for label, k1 in (("single", a.single), ("stacked", a.stacked)):
        k = k1 - 1
        core = k * NP + ci
        ref = M[last, core]
        # frame: normal = smallest PCA axis of own 147 bp strand-I sugars (last frame)
        S = M[last, N * NP + 3 * np.arange(k * NRL, k * NRL + 147)]
        w, v = np.linalg.eigh(np.cov((S - S.mean(0)).T)); nrm = v[:, 0]
        C0 = ref.mean(0)
        # in-plane x: toward the partner if stacked, else the largest in-plane PCA axis of the core
        cen = np.stack([M[last, j * NP + ci].mean(0) for j in range(N)])
        partners = []
        for j in range(N):
            if j == k: continue
            d = cen[j] - C0; dz = d @ nrm; lat = np.linalg.norm(d - dz * nrm)
            if abs(dz) > 40 and lat < 70 and np.linalg.norm(d) < 95: partners.append(j)
        xs = (cen[partners[0]] - C0) if partners else v[:, 2]
        x = xs - (xs @ nrm) * nrm; x /= np.linalg.norm(x); y = nrm; z = np.cross(x, y)
        Rv = np.stack([x, y, z], 1)
        tf = lambda P: (P - C0) @ Rv
        lines = []
        def atom(i, ch, xyz, res, bf, het=False):
            l = recs[i] if i is not None else None
            name = l[12:16] if l else " CA "; resn = l[17:20] if l else "GLY"
            lines.append(f"{'HETATM' if het else 'ATOM  '}{len(lines) % 99999 + 1:5d} {name} {resn} {ch}{res % 10000:4d}    {xyz[0]:8.2f}{xyz[1]:8.2f}{xyz[2]:8.2f}  1.00{bf:6.2f}           C")
        X = tf(M[last])
        dna_k = (kind == "dna") & (owner == k)
        prot_k = (owner == k) & np.isin(kind, ["core", "H3", "H2A-N", "H2A-C", "H2B"])
        h4_k = (kind == "H4") & (owner == k)
        for i in np.where(prot_k)[0]:
            atom(i, "A", X[i], int(recs[i][22:26]), 3 if patch[i] else 0)
        for i in np.where(dna_k)[0]:
            atom(i, "a", X[i], int(recs[i][22:26]), 0)
        for n, j in enumerate(partners[:2]):
            ch, dch = "BC"[n], "bc"[n]
            for i in np.where((owner == j) & (kind != "dna") & (kind != "linker"))[0]:
                atom(i, ch, X[i], int(recs[i][22:26]), 3 if patch[i] else 0)
            for i in np.where((kind == "dna") & (owner == j))[0]:
                atom(i, dch, X[i], int(recs[i][22:26]), 0)
        # current H4 tails, basic stretch 16-23 darker (bfactor 5)
        hid = np.where(h4_k)[0]
        for i in hid:
            resi = int(recs[i][22:26])
            atom(i, "H", X[i], resi, 5 if 16 <= resi <= 23 else 0)
        # ensemble: earlier frames superposed on the core
        nfr = 0
        for f in fr[:-1]:
            R, tt = kabsch(M[f, core], ref)
            Y = tf(M[f, hid] @ R + tt)
            for i, xyz in zip(hid, Y):
                atom(i, "E", xyz, int(recs[i][22:26]) + 100 * nfr, 0, het=False)
            nfr += 1
        # CONECT for tail traces so 'stick' draws chains
        txt = "\n".join(lines)
        con = []
        serial = {}
        for s_, l in enumerate(lines, 1):
            pass
        # bonds: consecutive beads within each tail copy (H and E chains)
        idx_h = [n for n, l in enumerate(lines) if l[21] in "HE"]
        for p, q in zip(idx_h[:-1], idx_h[1:]):
            lp, lq = lines[p], lines[q]
            if lp[21] == lq[21] and int(lq[22:26]) == int(lp[22:26]) + 1:
                con.append(f"CONECT{p + 1:5d}{q + 1:5d}")
        pdb = os.path.join(work, f"{label}.pdb")
        open(pdb, "w").write(txt + "\n" + "\n".join(con) + "\nEND\n")
        png = os.path.abspath(os.path.join(a.out, f"h4_{label}_nuc{k1}.png")).replace("\\", "/")
        jobs.append(dict(pdb=pdb.replace("\\", "/"), png=png, partners=min(len(partners), 2)))
        info[label] = dict(nuc=k1, partners=[p + 1 for p in partners], frames=len(fr), t_last=float(t[last]))
    json.dump(dict(jobs=jobs, w=1400, h=1100), open(os.path.join(work, "job.json"), "w"))
    s = os.path.join(work, "cx.py"); open(s, "w").write(CX)
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{s}" "{work}"'], check=True)
    e = os.path.join(work, "cx_error.txt")
    if os.path.exists(e):
        print(open(e).read()); raise SystemExit(1)
    print(json.dumps(info)); print("work:", work)


if __name__ == "__main__":
    main()
