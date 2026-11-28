"""ChimeraX movie of one umbrella window: histone cores as smooth surfaces, DNA and tails as tubes.

    python render_chimerax.py <window dir> <out.mp4> [--frames 0:80] [--fps 8] [--width 1200 --height 760]

Steps: movie_window.prepare() gives unwrapped coordinates superposed on nucleosome A's core
(A fixed, mean A->B along x, z up) and per-frame contacts. This script writes frame0.pdb (with
CONECT bonds) + frames.npz into a work dir, runs ChimeraX (a ChimeraX window opens while it
renders), then stacks each rendered frame on an r(t) / contact strip and encodes H.264.
"""
from __future__ import annotations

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
from movie_window import prepare  # noqa: E402

CHIMERAX = r"C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe"
# nucleosome B gets its own chain letters so ChimeraX keeps the two apart
CHAIN_B = dict(zip("ABCDEFGHIJ", "KLMNOPQRST"))
TAIL_RES = {"A": [(1, 37)], "B": [(1, 23)], "C": [(1, 15), (119, 128)], "D": [(1, 30)]}
TAIL_RES.update({"E": TAIL_RES["A"], "F": TAIL_RES["B"], "G": TAIL_RES["C"], "H": TAIL_RES["D"]})
HIST_LEN = {"A": 135, "B": 102, "C": 128, "D": 122, "E": 135, "F": 102, "G": 128, "H": 122}


def write_pdb(path, pdb_in, Y0, nuc):
    lines, recs = [], []
    k = 0
    for l in open(pdb_in):
        if not l.startswith("ATOM"):
            continue
        name, resn, ch, resi = l[12:16].strip(), l[17:20].strip(), l[21], int(l[22:26])
        if nuc[k] == 1:
            ch = CHAIN_B[ch]
        recs.append((name, resn, ch, resi))
        x, y, z = Y0[k]
        el = "C" if name == "CA" else ("P" if name == "P" else ("O" if name == "S" else "N"))
        lines.append(f"HETATM{k+1:5d} {name:<4s} {resn:>3s} {ch}{resi:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{k:6d}          {el:>2s}")
        k += 1
    # bonds: protein CA(i)-CA(i+1) within a chain; DNA P-S, S-base, S(i)-P(i+1) within a strand
    bonds = []
    for i in range(len(recs) - 1):
        (n1, _, c1, r1), (n2, _, c2, r2) = recs[i], recs[i + 1]
        if c1 != c2:
            continue
        if n1 == "CA" and n2 == "CA" and r2 == r1 + 1:
            bonds.append((i, i + 1))
    last_S = {}
    for i, (n, _, c, ri) in enumerate(recs):
        if n == "CA":
            continue
        if n == "S":
            last_S[c] = (i, ri)
            if i > 0 and recs[i - 1][0] == "P" and recs[i - 1][3] == ri:
                bonds.append((i - 1, i))
        elif n == "P":
            if c in last_S and last_S[c][1] == ri - 1:
                bonds.append((last_S[c][0], i))
        else:  # base
            if c in last_S and last_S[c][1] == ri:
                bonds.append((last_S[c][0], i))
    for a, b in bonds:
        lines.append(f"CONECT{a+1:5d}{b+1:5d}")
    open(path, "w").write("\n".join(lines) + "\nEND\n")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window"); ap.add_argument("out")
    ap.add_argument("--frames", default=None, help="python slice, e.g. 0:5 for a test")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1200); ap.add_argument("--height", type=int, default=760)
    ap.add_argument("--keep", action="store_true", help="keep the work dir")
    ap.add_argument("--view", default=None, help="camera direction x,y,z (default: toward the contact region)")
    ap.add_argument("--stills", default="", help="comma-separated times in ns to save as full-size PNGs")
    ap.add_argument("--stills-dir", default=None)
    a = ap.parse_args()

    D = prepare(a.window)
    Y, nuc, cats = D["Y"], D["nuc"], D["cats"]
    sl = slice(*[int(x) if x else None for x in a.frames.split(":")]) if a.frames else slice(None)
    fr = np.arange(len(Y))[sl]

    work = tempfile.mkdtemp(prefix="cxmovie_")
    recs = write_pdb(os.path.join(work, "frame0.pdb"), os.path.join(a.window, "cg_macro.pdb"), Y[fr[0]], nuc)

    N = len(nuc)
    touch = np.zeros((len(fr), N), bool); endc = np.zeros((len(fr), N), bool)
    for n, f in enumerate(fr):
        i, j = D["pairs"][f]
        touch[n, i] = True; touch[n, j] = True
        dc, isc = D["dnaend"], D["is_core"]
        m1 = dc[i] & isc[j]; m2 = isc[i] & dc[j]
        endc[n, i[m1]] = True; endc[n, j[m1]] = True; endc[n, i[m2]] = True; endc[n, j[m2]] = True
    name = os.path.basename(os.path.normpath(a.window))
    labels = np.array([f"{name}    t = {D['t'][f]:4.1f} ns    r = {D['r'][f]:5.1f} \u00c5" for f in fr])
    np.savez(os.path.join(work, "frames.npz"), coords=Y[fr].astype(np.float32), touch=touch, endcore=endc, labels=labels)

    isp = D["isp"]
    cat = []
    for k in range(N):
        side = "A" if nuc[k] == 0 else "B"
        if not isp[k]:
            cat.append("dna" + side)
        else:
            cat.append(("tail" if cats[k].endswith("tail") else "core") + side)
    is_h3tail = [isp[k] and cats[k] == "H3tail" for k in range(N)]
    is_base = [(not isp[k]) and recs[k][0] not in ("P", "S") for k in range(N)]
    # core spec: histone residues that are not tails, both nucleosomes
    parts = []
    for ch in "ABCDEFGH":
        tails = TAIL_RES[ch]
        lo_r = max(e for s_, e in tails if s_ == 1) + 1
        hi_r = min([s_ for s_, e in tails if s_ > 1] + [HIST_LEN[ch] + 1]) - 1
        parts.append(f"#1/{ch},{CHAIN_B[ch]}:{lo_r}-{hi_r}")
    core_spec = " ".join(parts)
    # camera direction: from the cores' midpoint toward the contact region, made perpendicular to x
    vs = []
    for f in fr:
        i, j = D["pairs"][f]
        if len(i):
            y = Y[f]
            mid = (y[D["pidx"][:D["NP"]]].mean(0) + y[D["pidx"][D["NP"]:]].mean(0)) / 2
            vs.append(y[np.concatenate([i, j])].mean(0) - mid)
    v = np.mean(vs, axis=0) if vs else np.array([0, -1.0, 0])
    v[0] = 0.0
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else np.array([0, -1.0, 0])
    if a.view:
        v = np.array([float(x) for x in a.view.split(",")]); v[0] = 0; v /= np.linalg.norm(v)
    print("camera direction (y, z):", np.round(v[1:], 3))
    still_t = [float(x) for x in a.stills.split(",")] if a.stills else []
    still_frames = sorted({int(np.argmin(np.abs(D["t"][fr] - ts))) for ts in still_t})
    # DNA ends and the last particle of each strand (strand = DNA chain of one nucleosome)
    is_dnaend = [bool(D["dnaend"][k]) for k in range(N)]
    caps = []
    for k_nuc in (0, 1):
        for ch in sorted({recs[k][2] for k in range(N) if not isp[k] and nuc[k] == k_nuc}):
            ids = [k for k in range(N) if not isp[k] and nuc[k] == k_nuc and recs[k][2] == ch and recs[k][0] == "S"]
            caps += [ids[0], ids[-1]]
    json.dump(dict(is_dnaend=is_dnaend, caps=[int(c) for c in caps], view=v.tolist(), still_frames=still_frames, cat=cat, is_h3tail=[bool(x) for x in is_h3tail], is_base=[bool(x) for x in is_base],
                   is_dna=[bool(not x) for x in isp], core_spec=core_spec,
                   width=a.width, height=a.height, aspect=a.width / a.height),
              open(os.path.join(work, "render.json"), "w"))

    script = os.path.join(HERE, "cx_render.py")
    print(f"rendering {len(fr)} frames in ChimeraX (work dir {work}) ...", flush=True)
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{script}" "{work}"'], check=True)

    # strip below each frame
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    t, r, npairs, nec = D["t"], D["r"], D["npairs"], D["nendcore"]
    os.makedirs(os.path.join(work, "out"), exist_ok=True)
    sw, sh = a.width, int(a.width * 0.2)
    for n, f in enumerate(fr):
        fig, ax = plt.subplots(1, 2, figsize=(sw / 100, sh / 100), dpi=100)
        ax[0].plot(t, r, color="0.3", lw=1.2); ax[0].set_ylabel("r (Å)"); ax[0].set_xlabel("time (ns)")
        ax[1].plot(t, npairs, color="0.3", lw=1.2, label="all contact pairs")
        ax[1].plot(t, nec, color=(0.51, 0, 0), lw=1.2, label="DNA end–core")
        ax[1].set_xlabel("time (ns)"); ax[1].legend(fontsize=8, frameon=False, loc="upper left")
        for x in ax:
            x.axvline(t[f], color=(0.88, 0.14, 0.14), lw=1.2); x.tick_params(labelsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(work, "strip.png")); plt.close(fig)
        top = Image.open(os.path.join(work, "img", f"f{n:04d}.png")).convert("RGB")
        bot = Image.open(os.path.join(work, "strip.png")).convert("RGB").resize((top.width, int(top.width * 0.2)))
        canvas = Image.new("RGB", (top.width, top.height + bot.height), "white")
        canvas.paste(top, (0, 0)); canvas.paste(bot, (0, top.height))
        canvas.save(os.path.join(work, "out", f"f{n:04d}.png"))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i",
                    os.path.join(work, "out", "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "22", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", a.out], check=True)
    print(f"{a.out}: {len(fr)} frames")
    if a.stills:
        sd = a.stills_dir or os.path.dirname(os.path.abspath(a.out))
        os.makedirs(sd, exist_ok=True)
        for ts in a.stills.split(","):
            n = int(np.argmin(np.abs(t[fr] - float(ts))))
            dst = os.path.join(sd, f"{name}_t{t[fr][n]:04.1f}ns.png")
            shutil.copy(os.path.join(work, "img", f"still{n:04d}.png"), dst)
            print("still:", dst)
    if a.keep:
        print("work dir kept:", work)
    else:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
