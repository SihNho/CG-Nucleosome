"""H4 tail of one nucleosome touching the acidic patch of its stacked partner (12-mer array).

    python render_h4patch_pair.py --run <run dir> --nuc 6 --partner 4 --t0 10 --still 27.5 --out <dir>

Every macro.f32 frame after --t0 is superposed on the core of --nuc. View: the disk normal of --nuc
is vertical (partner on top), the camera looks along the disk plane from the side of the partner's
acidic patch. Colours: --nuc core grey-blue, partner core beige (translucent surfaces), DNA pale beads,
acidic patches yellow, --nuc's H4 tails red (residues 16-23 dark red). Per frame, H4 beads within
1 nm of a partner-patch bead are drawn large in bright red and the touched patch beads in orange.
Outputs (no text in stills): h4patch_<run>_nuc<a>-<b>_t<still>.png (side), ..._close.png (contact
close-up), and an mp4 with a time label and a strip of the patch-contact count.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from array_tails import topology, N, NP, NI  # noqa: E402

CHIMERAX = r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe"
NM = N * NP + 2 * NI

CX = r'''
import json, os, sys, traceback
import numpy as np
from chimerax.core.commands import run
from chimerax.geometry import Place
work = sys.argv[1]
try:
    J = json.load(open(os.path.join(work, "job.json")))
    C = np.load(os.path.join(work, "coords.npy"))
    T = np.load(os.path.join(work, "touch.npy"))
    s = session
    run(s, "set bgColor white; lighting soft; graphics silhouettes true width 1.2; camera ortho")
    run(s, f'open "{J["pdb"]}"')
    m = s.models[0]
    atoms = m.atoms
    run(s, "hide #1 atoms; style #1 sphere")
    grp = np.array(J["grp"])            # 0 core A, 1 core B, 2 DNA A, 3 DNA B, 4 patch A, 5 patch B, 6 H4, 7 H4 16-23
    base = np.array([[198,204,211,255],[232,222,206,255],[220,224,229,255],[238,231,220,255],
                     [224,180,0,255],[224,180,0,255],[192,57,43,255],[110,15,8,255]], np.uint8)
    rad0 = np.array([1.8,1.8,1.1,1.1,3.0,3.0,2.6,2.6], np.float32)
    isH = (grp == 6) | (grp == 7)
    isPB = grp == 5
    show = (grp >= 2)
    atoms.displays = show
    run(s, "2dlabels create lab text ' ' xpos 0.03 ypos 0.93 size 26 color black")
    cam = s.main_view.camera
    axes = np.array(J["axes"], float)

    def fit(points, margin):
        pc = points @ axes.T
        lo, hi = pc.min(0), pc.max(0)
        mid = (lo + hi) / 2
        cam.position = Place(axes=axes, origin=axes[0]*mid[0] + axes[1]*mid[1] + axes[2]*(mid[2] + 1000))
        cam.field_width = max(hi[0]-lo[0], (hi[1]-lo[1]) * J["aspect"]) * margin

    def frame(f):
        atoms.coords = C[f].astype(np.float64)
        col = base[grp].copy(); rad = rad0[grp].copy()
        tH = T[f] & isH; tP = T[f] & isPB
        col[tH] = (235, 30, 30, 255); rad[tH] = 3.4
        col[tP] = (245, 130, 20, 255); rad[tP] = 3.6
        col[(grp == 2) | (grp == 3), 3] = 70
        atoms.colors = col; atoms.radii = rad
        run(s, "surface close; surface #1/A resolution 6 gridSpacing 1.5 enclose #1/A; surface #1/B resolution 6 gridSpacing 1.5 enclose #1/B")
        run(s, "color #1/A #b9c3ce target s; color #1/B #d9c9b2 target s; transparency #1/A,B 55 target s")

    W, H = J["w"], J["h"]
    # stills, no text
    f = J["still"]
    frame(f)
    fit(C[f], 1.06)
    run(s, f'save "{J["still_png"]}" width {W} height {H} supersample 4')
    cl = np.array(J["close_idx"])
    fit(C[f][cl], 3.0)
    run(s, f'save "{J["close_png"]}" width {W} height {H} supersample 4')
    # movie frames, fixed framing that holds every frame
    fit(C[:, J["frame_idx"]].reshape(-1, 3), 1.04)
    os.makedirs(os.path.join(work, "img"), exist_ok=True)
    for f in range(len(C)):
        frame(f)
        run(s, f"2dlabels change lab text '{J['labels'][f]}'")
        run(s, f'save "{os.path.join(work, "img", f"f{f:04d}.png")}" width {W} height {H} supersample 2')
except Exception:
    open(os.path.join(work, "cx_error.txt"), "w").write(traceback.format_exc())
run(session, "exit")
'''


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, qc - pc @ R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--nuc", type=int, default=6)
    ap.add_argument("--partner", type=int, default=4)
    ap.add_argument("--t0", type=float, default=10.0)
    ap.add_argument("--still", type=float, default=27.5)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--tag", default="two-start")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = np.fromfile(os.path.join(a.run, "macro.f32"), "<f4")
    M = M[: M.size // (NM * 3) * NM * 3].reshape(-1, NM, 3) * 10.0
    t = 0.5 * (np.arange(len(M)) + 1)
    fr = np.where(t > a.t0)[0]
    owner, kind, patch, copy, ncopy, link_of = topology()
    A, B = a.nuc - 1, a.partner - 1
    coreA = np.where((owner == A) & (kind == "core"))[0]
    coreB = np.where((owner == B) & (kind == "core"))[0]
    protA = np.where((owner == A) & (kind != "dna") & (kind != "linker") & (kind != "H4"))[0]
    protB = np.where((owner == B) & (kind != "dna") & (kind != "linker"))[0]
    dnaA = np.where((owner == A) & (kind == "dna"))[0]
    dnaB = np.where((owner == B) & (kind == "dna"))[0]
    h4 = np.where((owner == A) & (kind == "H4"))[0]
    pB = np.where(patch & (owner == B))[0]
    recs = [l for l in open(os.path.join(a.run, "cg_macro.pdb")) if l.startswith("ATOM")]
    resi = np.array([int(l[22:26]) for l in recs])
    sel = np.concatenate([protA, protB, dnaA, dnaB, h4])
    chain = ["A"] * len(protA) + ["B"] * len(protB) + ["a"] * len(dnaA) + ["b"] * len(dnaB) + ["H"] * len(h4)
    grp = np.concatenate([np.where(patch[protA], 4, 0), np.where(patch[protB], 5, 1), np.full(len(dnaA), 2),
                          np.full(len(dnaB), 3), np.where((resi[h4] >= 16) & (resi[h4] <= 23), 7, 6)])
    # reference frame: still frame; axes from A's DNA plane, normal pointing to B
    fs = int(np.argmin(np.abs(t - a.still)))
    ref = M[fs, coreA]
    C = np.empty((len(fr), len(sel), 3), np.float32)
    touch = np.zeros((len(fr), len(sel)), bool)
    ncont = np.zeros(len(fr), int)
    pos_h4 = len(sel) - len(h4)
    isPBsel = np.isin(sel, pB)
    for n, f in enumerate(fr):
        R, tt = kabsch(M[f, coreA], ref)
        X = M[f, sel] @ R + tt
        C[n] = X
        D = np.linalg.norm(X[pos_h4:, None] - M[f, pB][None] @ R - tt, axis=2) if False else \
            np.linalg.norm(X[pos_h4:, None] - (M[f, pB] @ R + tt)[None], axis=2)
        th = (D < 10.0).any(1); tp = (D < 10.0).any(0)
        touch[n, pos_h4:] = th
        touch[n, np.where(isPBsel)[0]] = tp
        ncont[n] = th.sum()
    nfs = int(np.where(fr == fs)[0][0])
    S = M[fs, dnaA]; S = S - S.mean(0)
    w, v = np.linalg.eigh(np.cov(S.T)); nrm = v[:, 0]
    cA, cB = ref.mean(0), M[fs, coreB].mean(0)
    if (cB - cA) @ nrm < 0: nrm = -nrm
    lat = (cB - cA) - ((cB - cA) @ nrm) * nrm
    y = nrm
    # camera on the side of the contact: z (toward the viewer) = in-plane direction from A's centre
    # to the touched H4 beads, so the contact faces the camera
    tc = C[nfs][touch[nfs]].mean(0) if touch[nfs].any() else cB
    zc = (tc - cA) - ((tc - cA) @ y) * y
    z = zc / np.linalg.norm(zc)
    x = np.cross(y, z)
    # centre on A's core
    C -= cA
    lines, con = [], []
    for n_, i in enumerate(sel):
        l = recs[i]
        xyz = C[nfs, n_]
        lines.append(f"ATOM  {n_ + 1:5d} {l[12:16]} {l[17:20]} {chain[n_]}{resi[i] % 10000:4d}    "
                     f"{xyz[0]:8.2f}{xyz[1]:8.2f}{xyz[2]:8.2f}  1.00  0.00           C")
    for p in range(pos_h4, len(sel) - 1):
        if resi[sel[p + 1]] == resi[sel[p]] + 1:
            con.append(f"CONECT{p + 1:5d}{p + 2:5d}")
    work = tempfile.mkdtemp(prefix="cxh4p_")
    pdb = os.path.join(work, "pair.pdb")
    open(pdb, "w").write("\n".join(lines + con) + "\nEND\n")
    np.save(os.path.join(work, "coords.npy"), C)
    np.save(os.path.join(work, "touch.npy"), touch)
    stem = f"h4patch_{a.tag.replace('-', '')}_nuc{a.nuc}-{a.partner}"
    still_png = os.path.abspath(os.path.join(a.out, f"{stem}_t{t[fs]:.1f}.png")).replace("\\", "/")
    close_png = still_png.replace(".png", "_close.png")
    close_idx = list(map(int, np.where(touch[nfs])[0]))
    labels = [f"{a.tag}: nuc {a.nuc} H4 tail / nuc {a.partner} acidic patch   {t[f]:5.1f} ns"
              for f in fr]
    J = dict(pdb=pdb.replace("\\", "/"), grp=grp.tolist(), axes=[x.tolist(), y.tolist(), z.tolist()], aspect=1400 / 1100,
             w=1400, h=1100, still=nfs, still_png=still_png, close_png=close_png, close_idx=close_idx,
             frame_idx=list(range(len(sel))), labels=labels)
    json.dump(J, open(os.path.join(work, "job.json"), "w"))
    s = os.path.join(work, "cx.py"); open(s, "w").write(CX)
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{s}" "{work}"'], check=True)
    e = os.path.join(work, "cx_error.txt")
    if os.path.exists(e):
        print(open(e).read()); raise SystemExit(1)
    # movie: render + strip of contact count
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    od = os.path.join(work, "out"); os.makedirs(od)
    for n, f in enumerate(fr):
        fig, ax = plt.subplots(figsize=(7, 1.4), dpi=200)
        ax.fill_between(t[fr], ncont, step="mid", color=(0.92, 0.12, 0.12), alpha=0.35, lw=0)
        ax.step(t[fr], ncont, where="mid", color=(0.75, 0.08, 0.08), lw=1)
        ax.axvline(t[f], color="k", lw=1.2)
        ax.set_xlim(t[fr][0], t[fr][-1]); ax.set_ylim(0, max(ncont.max(), 1) + 1)
        ax.set_xlabel("time (ns)", fontsize=8); ax.set_ylabel("H4 beads\non patch", fontsize=8)
        ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(os.path.join(work, "strip.png")); plt.close(fig)
        top = Image.open(os.path.join(work, "img", f"f{n:04d}.png")).convert("RGB")
        bot = Image.open(os.path.join(work, "strip.png")).convert("RGB").resize((top.width, int(top.width * 0.2)))
        cv = Image.new("RGB", (top.width, top.height + bot.height), "white")
        cv.paste(top, (0, 0)); cv.paste(bot, (0, top.height)); cv.save(os.path.join(od, f"f{n:04d}.png"))
    mp4 = os.path.join(a.out, f"{stem}.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i", os.path.join(od, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", mp4],
                   check=True)
    shutil.copy(os.path.join(od, f"f{nfs:04d}.png"), os.path.join(a.out, f"{stem}_movieframe_t{t[fs]:.1f}.png"))
    np.savetxt(os.path.join(a.out, f"{stem}_contacts.csv"), np.c_[t[fr], ncont], fmt="%.1f,%d",
               header="t_ns,h4_beads_within_1nm_of_partner_patch", comments="")
    print(json.dumps(dict(frames=len(fr), t_end=float(t[fr][-1]), still=still_png, mp4=mp4,
                          frac_frames_contact=float((ncont > 0).mean()),
                          frac_10_75=float((ncont[(t[fr] <= 75)] > 0).mean()),
                          frac_75_100=float((ncont[(t[fr] > 75)] > 0).mean()) if (t[fr] > 75).any() else None)))
    print("work:", work)


if __name__ == "__main__":
    main()
