"""Inputs for flexible-core tests.

mono_from_array(): cut one nucleosome (histones + its 147 bp + flanking linker DNA) out of an atomistic array model
  written by ../model/build_array.py (dna.pdb chains I/J, prot_<k>.pdb), so no new DNA building is needed.
array_from_array(): the same for a run of consecutive nucleosomes k0..k1 (one duplex, one prot pdb per octamer).
bare_dna_cg(): straight bare B-DNA in CG form, taken from an x3dna-built CG template (cg_dna_template.pdb).
"""
import os
import numpy as np, pandas as pd
from openabc.utils.helper_functions import parse_pdb, write_pdb


def _residues(lines, chain):
    out = {}
    for l in lines:
        if l.startswith("ATOM") and l[21] == chain:
            out.setdefault(int(l[22:26]), []).append(l)
    return [out[k] for k in sorted(out)]


def mono_from_array(array_dir, k, flank, nrl, out_dna, core=147):
    """Nucleosome k (0-based) of an array with repeat nrl; keep `flank` linker bp on each side (<= nrl - core)."""
    prots, nbp = array_from_array(array_dir, k, k, flank, nrl, out_dna, core)
    return prots[0], nbp


def array_from_array(array_dir, k0, k1, flank, nrl, out_dna, core=147):
    """Nucleosomes k0..k1 (0-based, inclusive) of an array with repeat nrl, as one duplex: from `flank` bp before
    nucleosome k0 to `flank` bp after nucleosome k1. Returns ([prot_<k>.pdb for k0..k1], n_bp). Nucleosome k0 + j
    covers duplex bp [flank + j*nrl, flank + j*nrl + core). k0 == k1 writes the same file as before (mononucleosome)."""
    assert k1 >= k0, (k0, k1)
    lines = open(f"{array_dir}/dna.pdb").read().splitlines()
    I, J = _residues(lines, "I"), _residues(lines, "J")
    n = len(I)
    a, b = k0 * nrl - flank, k1 * nrl + core + flank        # strand-I residue range [a, b)
    assert a >= 0 and b <= n, (a, b, n)
    sI = I[a:b]; sJ = J[n - b:n - a]                        # J runs antiparallel
    serial = 0
    with open(out_dna, "w") as f:
        for ch, rs in (("I", sI), ("J", sJ)):
            for i, r in enumerate(rs):
                for l in r:
                    nm = l[12:16].strip()
                    if i == 0 and nm in ("P", "OP1", "OP2"):
                        continue                              # 5' end without phosphate, as in build_array
                    serial += 1
                    f.write(f"{l[:6]}{serial % 100000:5d}{l[11:21]}{ch}{i + 1:4d}{l[26:]}\n")
            f.write("TER\n")
        f.write("END\n")
    prots = [f"{array_dir}/prot_{k}.pdb" for k in range(k0, k1 + 1)]
    for p in prots:
        assert os.path.exists(p), f"missing {p}"
    return prots, b - a


def bare_dna_cg(template_pdb, nbp, out_cg, start=0):
    """First strand residues [start, start+nbp) of a CG template and their partners, as a CG duplex pdb (chains I/J)."""
    t = parse_pdb(template_pdb)
    ch = list(dict.fromkeys(t["chainID"]))
    r1 = list(dict.fromkeys(t.loc[t["chainID"] == ch[0], "resSeq"]))
    r2 = list(dict.fromkeys(t.loc[t["chainID"] == ch[1], "resSeq"]))
    N = len(r1)
    keep1 = r1[start:start + nbp]; keep2 = r2[N - start - nbp:N - start]
    d1 = t[(t["chainID"] == ch[0]) & t["resSeq"].isin(keep1)].copy(); d1["chainID"] = "I"
    d2 = t[(t["chainID"] == ch[1]) & t["resSeq"].isin(keep2)].copy(); d2["chainID"] = "J"
    d = pd.concat([d1, d2], ignore_index=True)
    # 5' ends without phosphate
    for c in ("I", "J"):
        first = d.loc[d["chainID"] == c, "resSeq"].min()
        d = d[~((d["chainID"] == c) & (d["resSeq"] == first) & (d["name"] == "P"))]
    d = d.reset_index(drop=True)
    # renumber resSeq uniquely and consecutively (strand I then J), as OpenABC's coarse-graining does
    rs = list(dict.fromkeys(zip(d["chainID"], d["resSeq"])))
    m = {key: i for i, key in enumerate(rs)}
    d["resSeq"] = [m[(c, r)] for c, r in zip(d["chainID"], d["resSeq"])]
    d["serial"] = np.arange(len(d))
    write_pdb(d, out_cg)
    seq = "".join(d[d["chainID"] == "I"].drop_duplicates("resSeq")["resname"].str[-1])
    return seq


def orient_along_z(xyz, i1, i2, centre):
    """Rotate so that centroid(i2) - centroid(i1) points along +z, then translate the centroid of all to centre."""
    v = xyz[i2].mean(0) - xyz[i1].mean(0); v /= np.linalg.norm(v)
    z = np.array([0, 0, 1.0]); c = float(v @ z)
    if c < -0.999999:
        R = np.diag([1, -1, -1.0])
    else:
        w = np.cross(v, z); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        R = np.eye(3) + K + K @ K / (1 + c)
    y = (xyz - xyz.mean(0)) @ R.T
    return y + centre


def place_ions(macro, ion_types, box, seed, min_d=1.2):
    """Random lattice sites at least min_d nm from the macromolecule (orthorhombic box)."""
    from scipy.spatial import cKDTree
    box = np.asarray(box, float)
    rng = np.random.default_rng(seed)
    spacing = (np.prod(box) / (2.0 * len(ion_types))) ** (1 / 3)
    ns = np.maximum(1, np.floor(box / spacing).astype(int))
    g = (np.indices(ns).reshape(3, -1).T + 0.5) * (box / ns)
    g = g[cKDTree(macro % box, boxsize=box).query(g, distance_upper_bound=min_d)[0] > min_d]
    assert len(g) >= len(ion_types), "not enough free lattice sites for the ions"
    ions = g[rng.choice(len(g), len(ion_types), replace=False)]
    rng.shuffle(ions)
    return ions
