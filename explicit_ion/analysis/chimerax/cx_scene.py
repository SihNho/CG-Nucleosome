# Runs INSIDE ChimeraX:  ChimeraX.exe --exit --script "cx_scene.py <work dir>"
# Renders every scene in <work>/scenes.json (written by render_scenes.py) to its PNG.
import json
import os
import sys
import traceback

import numpy as np
from chimerax.core.commands import run
from chimerax.geometry import Place, find_closest_points


def render(s, sc):
    run(s, "close; set bgColor white; lighting soft; lighting shadows false; lighting depthCue false; graphics silhouettes true width 1.5")
    m = run(s, f'open "{sc["pdb"]}"')[0]
    atoms = m.atoms
    idx = atoms.bfactors.astype(int)
    col = np.array(sc["col"], np.uint8)[idx]
    rad = np.array(sc["rad"], np.float32)[idx]
    show = np.array(sc["show"], bool)[idx]
    surf_col = np.array(sc["surf_col"], np.uint8)[idx]
    is_dna = np.array(sc["is_dna"], bool)
    is_base = np.array(sc["is_base"], bool)
    run(s, "hide atoms; hide cartoons; style stick")
    atoms.colors = col
    atoms.radii = rad
    # show tails and DNA as tubes; core residues only as a surface
    disp = show.copy()
    atoms.displays = disp
    bonds = m.bonds
    a1, a2 = bonds.atoms
    i1, i2 = idx[atoms.indices(a1)], idx[atoms.indices(a2)]
    br = np.where(is_dna[i1] & is_dna[i2], np.minimum(np.array(sc["rad"])[i1], np.array(sc["rad"])[i2]),
                  np.minimum(np.array(sc["rad"])[i1], np.array(sc["rad"])[i2]))
    bonds.radii = br.astype(np.float32)
    run(s, "size #1 pseudobondRadius 1.5; style #1 dashes 0")
    for pb in m.pbg_map.values():
        pbs = pb.pseudobonds
        pa1, pa2 = pbs.atoms
        pbs.colors = col[atoms.indices(pa1)]
        pbs.radii = np.minimum(rad[atoms.indices(pa1)], rad[atoms.indices(pa2)])
    # hide core CA tubes (cores are drawn as surfaces)
    spec = sc["core_spec"]
    run(s, f"hide {spec} atoms")
    run(s, f"surface {spec} resolution 7 gridSpacing 1.2 enclose {spec}")
    for surf in m.surfaces():
        surf.calculate_surface_geometry()
        sat = surf.atoms
        va = surf.vertices
        j1, j2, near = find_closest_points(va, sat.coords, 15.0)
        vc = np.tile(np.array([200, 200, 200, 255], np.uint8), (len(va), 1))
        vc[j1] = surf_col[atoms.indices(sat)][near]
        surf.vertex_colors = vc
    # restraint sticks
    for n, (p0, p1, c, r) in enumerate(sc["arrows"]):
        hx = "#%02x%02x%02x" % tuple(c[:3])
        run(s, f"marker #{10 + n} position {p0[0]:.2f},{p0[1]:.2f},{p0[2]:.2f} color {hx} radius {r * 1.6}")
        run(s, f"marker #{10 + n} position {p1[0]:.2f},{p1[1]:.2f},{p1[2]:.2f} color {hx} radius {r * 1.6}")
        run(s, f"marker link #{10 + n}:1,2 color {hx} radius {r}")
    for p in sc.get("caps", []):
        run(s, f"marker #30 position {p[0]:.2f},{p[1]:.2f},{p[2]:.2f} color #2e2e2e radius 3.4")
    axes = np.array(sc["axes"], float)
    pts = np.array(sc["fit"], float)
    pc = pts @ axes.T
    lo, hi = pc.min(0), pc.max(0)
    mid = (lo + hi) / 2
    run(s, "camera ortho")
    cam = s.main_view.camera
    cam.position = Place(axes=axes, origin=axes[0] * mid[0] + axes[1] * mid[1] + axes[2] * (mid[2] + 1000))
    W, H = sc["width"], sc["height"]
    cam.field_width = max(hi[0] - lo[0], (hi[1] - lo[1]) * W / H) * 1.12 * sc.get("zoomout", 1.0)
    run(s, f'save "{sc["out"]}" width {W} height {H} supersample 3')


def _main():
    work = sys.argv[1]
    for sc in json.load(open(os.path.join(work, "scenes.json"))):
        render(session, sc)  # noqa: F821


try:
    _main()
except Exception:
    open(os.path.join(sys.argv[1], "cx_error.txt"), "w").write(traceback.format_exc())
    raise
