"""ChimeraX stills of the 12-mer array (macro.f32 frames): odd/even nucleosomes in two colours so the
two i,i+2 stacks of a two-start fibre stand out. Histone cores as smooth surfaces, DNA as beads.

    python render_array.py [--run ../../array/n12_l20_Mg1mM/run1] [--times 0,50,100] [--out ../report/ppt_assets/array]

Coordinates are rotated so the longest principal axis of the 12 core centres (last requested frame)
is horizontal and the shortest points at the viewer; the same rotation for every frame unless --per-frame.
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHIMERAX = r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe"
N, NRL, NP = 12, 167, 974
NBP = N * 147 + (N - 1) * (NRL - 147)
NI = 3 * NBP - 1
CORE = [(63, 120), (165, 217), (263, 324), (398, 462), (550, 607), (652, 704), (750, 811), (885, 949)]
PCH = "ABCDEFGHIJKL"
DCH = "abcdefghijkl"

CX = r'''
import json, os, sys, traceback
from chimerax.core.commands import run
work = sys.argv[1] if len(sys.argv) > 1 else os.environ["ARR_WORK"]
try:
    J = json.load(open(os.path.join(work, "job.json")))
    run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.5; camera ortho")
    for k, f in enumerate(J["files"]):
        run(session, "close")
        run(session, f"open {f}")
        run(session, "hide #1 atoms; style #1 sphere")
        for n in range(12):
            pc, dc = J["pcol"][n], J["dcol"][n]
            run(session, f"color #1/{J['pch'][n]} {pc}; color #1/{J['dch'][n]} {dc}")
        run(session, "show #1 & nucleic; size #1 & nucleic atomRadius 3.2")
        for n in range(12):
            ch = J['pch'][n]
            run(session, f"surface #1/{ch}:{J['core']} resolution 8 gridSpacing 1.5 enclose #1/{ch}:{J['core']}")
            run(session, f"color (#1/{ch}:{J['core']}) {J['pcol'][n]} target s")
        run(session, "show #1 & protein & ~(" + " | ".join(f"/{c}:{J['core']}" for c in J['pch']) + ")")
        run(session, "size #1 & protein atomRadius 2.2")
        run(session, "view; view orient" if False else "view")
        run(session, f"zoom {J['zoom']}")
        run(session, f'save "{J["pngs"][k]}" width {J["w"]} height {J["h"]} supersample 3')
except Exception:
    open(os.path.join(work, "cx_error.txt"), "w").write(traceback.format_exc())
run(session, "exit")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "..", "..", "array", "n12_l20_Mg1mM", "run1"))
    ap.add_argument("--times", default="0,50,100")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "report", "ppt_assets", "array"))
    ap.add_argument("--per-frame", action="store_true", help="orient each frame by its own principal axes")
    ap.add_argument("--width", type=int, default=1600); ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    per = (N * NP + 2 * NI) * 3
    M = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    M = M[: M.size // per * per].reshape(-1, N * NP + 2 * NI, 3) * 10.0  # Å
    times = [float(t) for t in a.times.split(",")]
    recs = [l for l in open(os.path.join(a.run, "cg_macro.pdb")) if l.startswith("ATOM")]
    # macro.f32 frame k = (k+1)*0.5 ns after restraint release; prepend the built start structure as t = 0
    S = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in recs], dtype=np.float32)
    M = np.concatenate([S[None], M])
    fr = [min(int(round(t / 0.5)), len(M) - 1) for t in times]
    # chain per nucleosome: protein by index block, DNA by base pair (linker split at its middle)
    chain = []
    for i, l in enumerate(recs):
        if i < N * NP:
            chain.append(PCH[i // NP])
        else:
            st = l[21]; res = int(l[22:26])
            bp = res if st == "I" else NBP - 1 - res
            chain.append(DCH[min(N - 1, int((bp + (NRL - 147) / 2) // NRL))])
    # rotation from the last frame's core centres
    core_idx = np.concatenate([np.arange(a_ - 1, b_) for a_, b_ in CORE])
    C = np.stack([M[fr[-1], k * NP + core_idx].mean(0) for k in range(N)])
    w, v = np.linalg.eigh(np.cov((C - C.mean(0)).T))
    R = v[:, ::-1]  # columns: long, middle, short axis
    if np.linalg.det(R) < 0: R[:, 2] *= -1
    work = tempfile.mkdtemp(prefix="cxarr_")
    files, pngs = [], []
    for t, f in zip(times, fr):
        if a.per_frame:
            C = np.stack([M[f, k * NP + core_idx].mean(0) for k in range(N)])
            w, v = np.linalg.eigh(np.cov((C - C.mean(0)).T))
            R = v[:, ::-1].copy()
            if np.linalg.det(R) < 0: R[:, 2] *= -1
        X = (M[f] - M[f, : N * NP].mean(0)) @ R
        path = os.path.join(work, f"f{f}.pdb"); lines = []
        for i, l in enumerate(recs):
            name, resn, resi = l[12:16], l[17:20], int(l[22:26])
            el = "C" if i < N * NP else "P"
            x, y, z = X[i]
            lines.append(f"ATOM  {(i % 99999) + 1:5d} {name}{'' if len(name) == 4 else ''} {resn:>3s} {chain[i]}{resi % 10000:4d}    {x:8.2f}{y:8.2f}{z:8.2f}  1.00  0.00          {el:>2s}")
        open(path, "w").write("\n".join(lines) + "\nEND\n")
        files.append(path.replace("\\", "/"))
        pngs.append(os.path.abspath(os.path.join(a.out, f"array_t{t:05.1f}ns.png")).replace("\\", "/"))
    odd, even = ("#4d6b8f", "#a9bdd4"), ("#d98c26", "#efc68c")
    J = dict(files=files, pngs=pngs, pch=list(PCH), dch=list(DCH), w=a.width, h=a.height, zoom=0.95,
             core=",".join(f"{a_}-{b_}" for a_, b_ in CORE),
             pcol=[(odd if n % 2 == 0 else even)[0] for n in range(N)], dcol=[(odd if n % 2 == 0 else even)[1] for n in range(N)])
    json.dump(J, open(os.path.join(work, "job.json"), "w"))
    script = os.path.join(work, "cx_array.py"); open(script, "w").write(CX)
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{script}" "{work}"'], check=True)
    err = os.path.join(work, "cx_error.txt")
    if os.path.exists(err):
        print(open(err).read()); raise SystemExit(1)
    for p in pngs: print(p, os.path.exists(p))
    print("work:", work)


if __name__ == "__main__":
    main()
