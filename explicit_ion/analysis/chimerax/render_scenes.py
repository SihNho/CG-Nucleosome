"""Still images for the report: starting models and histone-tail scenes (ChimeraX).

    python render_scenes.py <data dir (stage2/p601_150Na_2Mg)> <out dir>

Scenes are listed in SCENES below. For each one this script writes a CG pdb (bonds as CONECT, the
particle index in the B-factor column), per-particle colours/radii and camera axes into a work dir;
cx_scene.py then renders every scene in one ChimeraX session.

Colour schemes
  start : nucleosome A slate / B amber. Rigid body (histone core + central 73 bp DNA) dark, the
          parts that move freely (outer DNA, tails) light. Black sticks: the restraint variables,
          r between the two centres and the plane normals w1, w2 (as in the paper's Fig. 5A).
  tails : cores pale (A blue-grey, B sand), DNA pale grey, tails by type
          (H3 blue, H4 red, H2A-N green, H2A-C purple, H2B orange), acidic patch yellow on the core surface.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from contacts_table import _topology  # noqa: E402
from movie_window import prepare, kabsch  # noqa: E402
from tails import tail_index  # noqa: E402
from tails_detail import GC, GD, GU, dna_bp  # noqa: E402
from render_chimerax import CHIMERAX, CHAIN_B, TAIL_RES, HIST_LEN, write_pdb  # noqa: E402

TCOL = {"H3": "#2B6CB0", "H4": "#C0392B", "H2A-N": "#2D7A46", "H2A-C": "#8E44AD", "H2B": "#D98C26"}

# name, window, frame ('start' = cg_macro.pdb before minimisation), scheme, view, options
SCENES = [
    ("start_r60_t0", "r60_t0", "start", "start", "u", {}),
    ("start_r60_t90", "r60_t90", "start", "start", "u", {}),
    ("start_r130_t0", "r130_t0", "start", "start", "u", {}),
    ("tails_face", "r130_t90", 79, "tails", "w", {"only": 0}),
    ("tails_side", "r130_t90", 79, "tails", "u", {"only": 0, "zoomout": 1.45}),
    ("tails_r60_t0", "r60_t0", 68, "tails", "contact", {}),
    ("tails_r60_t0_open", "r60_t0", 68, "tails", "x", {"open": 1}),
    ("tails_r70_t0", "r70_t0", 66, "tails", "contact", {}),
    ("tails_r130_t0", "r130_t0", 34, "tails", "contact", {}),
    ("dna_r130_t0_40ns", "r130_t0", 79, "start", "contact", {"dnastrong": 1}),
]


def hexrgba(h, a=255):
    h = h.lstrip("#"); return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def lighten(c, f):
    return [int(v + (255 - v) * f) for v in c[:3]] + [c[3]]


def frame_axes(xp):
    c = xp[GC].mean(0); v = xp[GD].mean(0) - c; u = xp[GU].mean(0) - c
    w = np.cross(u, v)
    return c, u / np.linalg.norm(u), v / np.linalg.norm(v), w / np.linalg.norm(w)


def start_coords(wdir):
    """cg_macro.pdb coordinates (A), oriented like prepare(): A core at origin, A->B along x"""
    pdb = os.path.join(wdir, "cg_macro.pdb")
    pidx, NP, nuc, cats, csel = _topology(pdb)
    x = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(pdb) if l.startswith("ATOM")])
    cA, cB = x[pidx[:NP]][csel].mean(0), x[pidx[NP:]][csel].mean(0)
    e1 = (cB - cA) / np.linalg.norm(cB - cA)
    tmp = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([0, 1.0, 0])
    e2 = np.cross(tmp, e1); e2 /= np.linalg.norm(e2); e3 = np.cross(e1, e2)
    return (x - cA) @ np.stack([e1, e2, e3], 1)


def scene_setup(data, name, window, frame, scheme, view, opt, work):
    wdir = os.path.join(data, window)
    pdb_in = os.path.join(wdir, "cg_macro.pdb")
    pidx, NP, nuc, cats, csel = _topology(pdb_in)
    N = len(nuc)
    isp = np.zeros(N, bool); isp[pidx] = True
    if frame == "start":
        Y = start_coords(wdir)
        pairs = (np.array([], int), np.array([], int))
    else:
        D = prepare(wdir)
        Y = D["Y"][frame]; pairs = D["pairs"][frame]
    tails, patch = tail_index(pidx, NP)
    ttype = np.full(N, "", dtype=object)
    for (k, tn), copies in tails.items():
        for idx in copies:
            ttype[idx] = tn
    didx = np.where(~isp)[0]; ND = len(didx) // 2
    bp = dna_bp(pdb_in, didx, ND)
    inner = np.zeros(N, bool); is_end = np.zeros(N, bool)
    for i, b in bp.items():
        inner[i] = 38 <= b <= 110       # central 73 bp, part of the rigid body
        is_end[i] = b <= 10 or b >= 138  # 10 bp at each DNA end (same rule as contacts_table)
    recs = write_pdb(os.path.join(work, f"{name}.pdb"), pdb_in, Y, nuc)
    is_base = np.array([(not isp[k]) and recs[k][0] not in ("P", "S") for k in range(N)])

    col = np.zeros((N, 4), int); rad = np.zeros(N); show = np.ones(N, bool)
    surf_col = np.zeros((N, 4), int)
    arrows, labels = [], []
    if scheme == "start":
        base = {0: hexrgba("#4D6B8F"), 1: hexrgba("#D98C26")}
        for k in range(N):
            b = base[nuc[k]]
            if isp[k]:
                col[k] = lighten(b, 0.45) if ttype[k] else b
                rad[k] = 1.5
            else:
                col[k] = (lighten(b, 0.15) if inner[k] else lighten(b, 0.7)) if "dnastrong" not in opt else lighten(b, 0.25)
                rad[k] = 0.9 if is_base[k] else 2.2
            surf_col[k] = b
        cs = []
        for k in (0, 1):
            xp = Y[pidx[k * NP:(k + 1) * NP]]
            c, u, v, w = frame_axes(xp)
            cs.append((c, u, w))
        (c1, u1, w1), (c2, u2, w2) = cs
        blk = [20, 20, 20, 255]
        arrows.append([c1.tolist(), c2.tolist(), blk, 1.2])
        for c, w in ((c1, w1), (c2, w2)):
            arrows.append([c.tolist(), (c + 55 * w).tolist(), blk, 1.2])
        if "dnastrong" in opt:
            arrows = []
        if view == "contact" and len(pairs[0]):
            i, j = pairs; mid = (c1 + c2) / 2
            cam_z = Y[np.concatenate([i, j])].mean(0) - mid; cam_z[0] = 0
        else:
            cam_z = u1 - (u1 @ (c2 - c1)) / np.linalg.norm(c2 - c1) ** 2 * (c2 - c1)
        if np.linalg.norm(cam_z) < 1e-3:
            cam_z = np.array([0, 0, 1.0])
    else:
        pale = {0: hexrgba("#C7D0DB"), 1: hexrgba("#E3D7C6")}
        dnac = {0: hexrgba("#DCE0E5"), 1: hexrgba("#E8E2D8")}
        engaged = np.zeros(N, bool)          # tail copies with any particle touching the other nucleosome
        touched = np.zeros(N, bool); touched[np.concatenate(pairs)] = True
        for (k_, tn), copies in tails.items():
            for idx in copies:
                if touched[idx].any() or "only" in opt:
                    engaged[idx] = True
        for k in range(N):
            if isp[k]:
                if ttype[k]:
                    c = hexrgba(TCOL[ttype[k]])
                    col[k] = c if engaged[k] else lighten(c, 0.55)
                    rad[k] = 2.6 if engaged[k] else 1.4
                else:
                    col[k] = pale[nuc[k]]; rad[k] = 1.3
                surf_col[k] = pale[nuc[k]]
            else:
                col[k] = dnac[nuc[k]]; rad[k] = 0.6 if is_base[k] else 1.4
        for k in (0, 1):
            surf_col[patch[k]] = hexrgba("#E8C547")
        if "only" in opt:
            show = nuc == opt["only"]
        if "open" in opt:   # nucleosome A whole; of B only the tails that touch A
            show = (nuc == 0) | (engaged & (nuc == 1))
        xp = Y[pidx[:NP]]
        c1, u1, v1, w1 = frame_axes(xp)
        if view == "w":
            cam_z = w1
        elif view == "u":
            cam_z = u1
        elif view == "x":
            cam_z = np.array([1.0, 0, 0])
        else:  # toward the contact region, perpendicular to the A->B axis (x)
            i, j = pairs
            if len(i):
                mid = (Y[pidx[:NP]].mean(0) + Y[pidx[NP:]].mean(0)) / 2
                cam_z = Y[np.concatenate([i, j])].mean(0) - mid
            else:
                cam_z = np.array([0, -1.0, 0])
            cam_z[0] = 0
    END = hexrgba("#2E2E2E")
    col[is_end] = END
    # end caps: the last sugar of every DNA strand
    caps = []
    for k_nuc in (0, 1):
        for ch in sorted({recs[k][2] for k in range(N) if not isp[k] and nuc[k] == k_nuc}):
            ids = [k for k in range(N) if not isp[k] and nuc[k] == k_nuc and recs[k][2] == ch and recs[k][0] == "S"]
            for k in (ids[0], ids[-1]):
                if show[k]:
                    caps.append(Y[k].tolist())
    cam_z = cam_z / np.linalg.norm(cam_z)
    # camera x: A->B (world x) made perpendicular to cam_z, or v1 when only one nucleosome is shown
    xr = np.array([1.0, 0, 0]) if not ("only" in opt or "open" in opt) else frame_axes(Y[pidx[:NP]])[2]
    xr = xr - (xr @ cam_z) * cam_z
    if np.linalg.norm(xr) < 1e-3:
        xr = np.array([0, 1.0, 0]) - cam_z[1] * cam_z
    xr /= np.linalg.norm(xr)
    yr = np.cross(cam_z, xr)
    core_parts = []
    for ch in "ABCDEFGH":
        tl = TAIL_RES[ch]
        lo = max(e for s_, e in tl if s_ == 1) + 1
        hi = min([s_ for s_, e in tl if s_ > 1] + [HIST_LEN[ch] + 1]) - 1
        chains = ch if (opt.get("only") == 0 or "open" in opt) else f"{ch},{CHAIN_B[ch]}"
        core_parts.append(f"#1/{chains}:{lo}-{hi}")
    return dict(name=name, pdb=os.path.join(work, f"{name}.pdb"), col=col.tolist(), rad=rad.tolist(),
                show=show.tolist(), surf_col=surf_col.tolist(), is_dna=(~isp).tolist(), is_base=is_base.tolist(),
                core_spec=" ".join(core_parts), arrows=arrows, caps=caps, axes=[xr.tolist(), yr.tolist(), cam_z.tolist()],
                fit=np.vstack([Y[show]] + [np.array(a[:2]) for a in arrows]).tolist() if arrows else Y[show].tolist())


def main():
    data, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="cxscene_")
    scenes = []
    for s in SCENES:
        if only and s[0] not in only:
            continue
        print("setup", s[0], flush=True)
        d = scene_setup(data, *s, work)
        d["out"] = os.path.join(out, f"{s[0]}.png"); d["zoomout"] = s[5].get("zoomout", 1.0)
        d["width"], d["height"] = (1400, 1100) if s[3] == "tails" and ("only" in s[5] or "open" in s[5]) else (1600, 1100)
        scenes.append(d)
    json.dump(scenes, open(os.path.join(work, "scenes.json"), "w"))
    script = os.path.join(HERE, "cx_scene.py")
    subprocess.run([CHIMERAX, "--exit", "--script", f'"{script}" "{work}"'], check=True)
    err = os.path.join(work, "cx_error.txt")
    if os.path.exists(err):
        print(open(err).read()); sys.exit(1)
    print("work dir", work)


if __name__ == "__main__":
    main()
