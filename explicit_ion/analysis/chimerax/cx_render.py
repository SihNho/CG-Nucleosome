# Runs INSIDE ChimeraX:  ChimeraX.exe --exit --script "cx_render.py <work dir>"
# Reads <work>/frame0.pdb and <work>/frames.npz (written by render_chimerax.py) and saves
# <work>/img/f0000.png ... one image per frame.
import json
import os
import sys

import numpy as np
from chimerax.core.commands import run
from chimerax.geometry import Place, find_closest_points

import traceback


def _main():
    global session
    work = sys.argv[1]
    cfg = json.load(open(os.path.join(work, "render.json")))
    D = np.load(os.path.join(work, "frames.npz"))
    coords, touch, endcore, labels = D["coords"], D["touch"], D["endcore"], D["labels"]
    os.makedirs(os.path.join(work, "img"), exist_ok=True)

    s = session  # noqa: F821  (provided by ChimeraX)
    run(s, "close; set bgColor white; lighting soft; lighting shadows false; lighting depthCue false; graphics silhouettes true width 1.5")
    m = run(s, f'open "{os.path.join(work, "frame0.pdb")}"')[0]
    atoms = m.atoms
    order = np.argsort(atoms.bfactors.astype(int))  # bfactor holds the original particle index
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    idx_of_atom = atoms.bfactors.astype(int)  # atom k <- particle idx_of_atom[k]

    cat = np.array(cfg["cat"])[idx_of_atom]        # per atom: coreA coreB tailA tailB dnaA dnaB
    is_base = np.array(cfg["is_base"])[idx_of_atom]
    base_rgba = {
        "coreA": (77, 107, 143, 255), "coreB": (217, 140, 38, 255),
        "tailA": (110, 150, 200, 255), "tailB": (240, 180, 90, 255),
        "dnaA": (140, 152, 168, 255), "dnaB": (178, 164, 142, 255),
    }
    H3_A = (40, 90, 160, 255); H3_B = (200, 110, 0, 255)
    is_h3tail = np.array(cfg["is_h3tail"])[idx_of_atom]
    col0 = np.array([base_rgba[c] for c in cat], dtype=np.uint8)
    col0[is_h3tail & (cat == "tailA")] = H3_A
    col0[is_h3tail & (cat == "tailB")] = H3_B
    # DNA ends (10 bp at each end of each strand) in charcoal, so the free ends can be followed
    is_end = np.array(cfg.get("is_dnaend", [False] * len(cfg["cat"])))[idx_of_atom]
    col0[is_end] = (46, 46, 46, 255)

    core_mask = (cat == "coreA") | (cat == "coreB")
    run(s, "hide atoms; hide cartoons; style stick")
    atoms.displays = ~core_mask
    # radii: DNA backbone thick tube, bases thinner, tails medium
    bonds = m.bonds
    a1, a2 = bonds.atoms
    ia1, ia2 = idx_of_atom[atoms.indices(a1)], idx_of_atom[atoms.indices(a2)]
    isdna = np.array(cfg["is_dna"])
    isb = np.array(cfg["is_base"])
    rad = np.where(isdna[ia1] & isdna[ia2], np.where(isb[ia1] | isb[ia2], 0.9, 2.2), 1.3)
    bonds.radii = rad.astype(np.float32)
    atoms.radii = np.where(is_base, 0.9, np.where(np.array(cfg["is_dna"])[idx_of_atom], 2.2, 1.3)).astype(np.float32)

    # CA-only chains: ChimeraX joins consecutive CAs with "missing structure" pseudobonds
    # (thin dashed by default); make them solid tubes like the bonds
    run(s, "size #1 pseudobondRadius 1.3; style #1 dashes 0")
    for pb in m.pbg_map.values():
        pbs = pb.pseudobonds
        pa1, pa2 = pbs.atoms
        pbs.colors = col0[atoms.indices(pa1)]
    spec_core = cfg["core_spec"]  # e.g. "#1/A:38-135 ..."
    run(s, f"2dlabels create lab text ' ' xpos 0.03 ypos 0.94 size 22 color black")
    # end caps: a ball on the last particle of every DNA strand (8 balls), moved every frame
    caps = list(cfg.get("caps", []))
    cap_model = None
    if caps:
        for n_, k in enumerate(caps):
            p = coords[0][k]
            run(s, f"marker #5 position {p[0]:.2f},{p[1]:.2f},{p[2]:.2f} color #2e2e2e radius 3.4")
        cap_model = [mm for mm in s.models if mm.id == (5,)][0]

    # camera: look along +y, z up, orthographic; frame fitted on frame 0 then fixed
    run(s, "camera ortho")
    cam = s.main_view.camera
    # Place(axes=...) takes the camera x, y, z axis vectors; the camera looks along -z.
    # cam x = world x (A -> B); cam z = cfg["view"] (unit vector perpendicular to x pointing from the
    # pair's midpoint toward the contact region), so the camera sits on the contact side.
    zc = np.array(cfg["view"], float)
    xc = np.array([1.0, 0, 0])
    yc = np.cross(zc, xc)
    axes = np.array([xc, yc, zc])

    def fit(points, margin=1.06, label_room=0.10):
        """orthographic camera framing `points` (N x 3), with room on top for the label"""
        pc = points @ axes.T
        lo, hi = pc.min(0), pc.max(0)
        hi[1] += label_room * (hi[1] - lo[1])
        mid = (lo + hi) / 2
        cam.position = Place(axes=axes, origin=axes[0] * mid[0] + axes[1] * mid[1] + axes[2] * (mid[2] + 1000))
        cam.field_width = max(hi[0] - lo[0], (hi[1] - lo[1]) * cfg["aspect"]) * margin

    fit(coords.reshape(-1, 3))  # movie: one fixed frame that holds every frame
    still_frames = set(cfg.get("still_frames", []))

    W, H = cfg["width"], cfg["height"]
    for f in range(len(coords)):
        atoms.coords = coords[f][idx_of_atom].astype(np.float64)
        if cap_model is not None:
            cap_model.atoms.coords = coords[f][caps].astype(np.float64)
        col = col0.copy()
        col[touch[f][idx_of_atom]] = (225, 35, 35, 255)
        col[endcore[f][idx_of_atom]] = (130, 0, 0, 255)
        atoms.colors = col
        run(s, f"surface close; surface {spec_core} resolution 7 gridSpacing 1.2 enclose {spec_core}")
        # colour each surface vertex by its nearest atom (core blue/amber, contacts red)
        # (Gaussian "resolution" surfaces have no vertex->atom map, so find the nearest atom)
        for surf in m.surfaces():
            surf.calculate_surface_geometry()
            sat = surf.atoms
            va = surf.vertices
            i1, i2, near = find_closest_points(va, sat.coords, 15.0)
            vc = np.tile(np.array([170, 170, 170, 255], np.uint8), (len(va), 1))
            vc[i1] = col[atoms.indices(sat)][near]
            surf.vertex_colors = vc
        run(s, f"2dlabels change lab text '{labels[f]}'")
        run(s, f'save "{os.path.join(work, "img", f"f{f:04d}.png")}" width {W} height {H} supersample 3')
        if f in still_frames:  # tight framing on this frame alone
            fit(coords[f], margin=1.08)
            run(s, f'save "{os.path.join(work, "img", f"still{f:04d}.png")}" width {W} height {H} supersample 4')
            fit(coords.reshape(-1, 3))


try:
    _main()
except Exception:
    open(os.path.join(sys.argv[1], "cx_error.txt"), "w").write(traceback.format_exc())
    raise
