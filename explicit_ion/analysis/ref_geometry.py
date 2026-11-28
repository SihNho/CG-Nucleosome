"""Same metrics as array_geometry.py, for experimental atomistic arrays (mmCIF from RCSB).

    python -I ref_geometry.py ref_pdb/1ZBB.cif ref_pdb/5OY7.cif --out out/geom_ref

- Histone chains: H3 = chains whose last residue number is >= 130, H4 = last residue 100-104. Octamers are
  seeded by pairing each H3 with its nearest H3; every other histone chain goes to the nearest seed.
- Core CoM: all CA of the octamer that are present (tails are mostly unresolved, as in the paper).
- Base pairs: each nucleotide of strand 1 is paired with the strand-2 nucleotide whose C1' is nearest
  (accepted if 0.9-1.25 nm). bp centre = midpoint of the two C1'.
- Nucleosomal DNA: dyad bp +- 73. Dyad bp: within 0.3 nm of the plane bisecting the two H3 centroids,
  among bp within 6 nm of the core CoM, closest in index to the middle of that run.
- 1ZBB: the asymmetric unit holds two nucleosomes (the paper lists it as a dinucleosome). With
  --assembly the crystal two-fold (-x+1, y, -z+1) is applied to make the tetranucleosome, and the two DNA
  copies are joined end to end (ends < 1.5 nm apart) to give one bp path.
Outputs: <out>/<id>[_asm].json with per-pair and per-linker values.
"""
import argparse, json, os
import numpy as np
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


def chains_of(path, op=None):
    st = MMCIFParser(QUIET=True).get_structure("x", path)
    prot, dna = {}, {}
    for ch in st[0]:
        rs = [r for r in ch if r.id[0] == " "]
        if not rs:
            continue
        if "CA" in rs[0] or any("CA" in r for r in rs[:5]):
            ca = np.array([r["CA"].coord for r in rs if "CA" in r]) / 10
            prot[ch.id] = dict(ca=ca, last=rs[-1].id[1])
        elif any("C1'" in r for r in rs):
            c1 = np.array([r["C1'"].coord for r in rs if "C1'" in r]) / 10
            dna[ch.id] = c1
    if op is not None:
        R, t = op
        prot = {k + "'": dict(ca=v["ca"] @ R.T + t, last=v["last"]) for k, v in prot.items()}
        dna = {k + "'": v @ R.T + t for k, v in dna.items()}
    return prot, dna


def pair_strands(c1, c2):
    """Antiparallel pairing c1[i] <-> reversed c2[i - s], with the offset s that minimises the median C1'-C1'
    distance (about 0.92 nm in these structures)."""
    br = c2[::-1]; best = None
    for s in range(-30, 31):
        i = np.arange(max(0, s), min(len(c1), len(br) + s))
        m = np.median(np.linalg.norm(c1[i] - br[i - s], axis=1))
        if best is None or m < best[1]:
            best = (s, m, i)
    s, _, i = best
    return 0.5 * (c1[i] + br[i - s]), len(c1) - len(i)


def octamers(prot):
    h3 = [k for k, v in prot.items() if v["last"] >= 130]
    cen = {k: v["ca"].mean(0) for k, v in prot.items()}
    seeds, used = [], set()
    for a in h3:
        if a in used:
            continue
        b = min((x for x in h3 if x != a and x not in used), key=lambda x: np.linalg.norm(cen[x] - cen[a]))
        used |= {a, b}; seeds.append([a, b])
    groups = [list(s) for s in seeds]
    sc = [0.5 * (cen[s[0]] + cen[s[1]]) for s in seeds]
    for k in prot:
        if k in h3:
            continue
        i = int(np.argmin([np.linalg.norm(cen[k] - c) for c in sc])); groups[i].append(k)
    return [dict(ca=np.vstack([prot[k]["ca"] for k in g]), h3=(prot[g[0]]["ca"], prot[g[1]]["ca"]), chains=g) for g in groups]


def geometry(bp, octs):
    nb = len(bp); res = []
    for o in octs:
        c = o["ca"].mean(0)
        near = np.where(np.linalg.norm(bp - c, axis=1) < 6.0)[0]
        mid = int(np.median(near))
        a, b = o["h3"][0].mean(0), o["h3"][1].mean(0)
        m, u = 0.5 * (a + b), (b - a) / np.linalg.norm(b - a)
        dist = np.abs((bp - m) @ u)
        cand = near[dist[near] < 0.3]
        j = int(cand[np.argmin(np.abs(cand - mid))]) if len(cand) else int(near[np.argmin(dist[near])])
        lo, hi = max(0, j - 73), min(nb, j + 74)
        B = bp[lo:hi]
        _, _, vt = np.linalg.svd(B - B.mean(0), full_matrices=False)
        n = vt[2]
        dy = (bp[j] - c) / np.linalg.norm(bp[j] - c)
        res.append(dict(c=c, n=n, dy=dy, dyad=j, lo=lo, hi=hi, nnuc=hi - lo))
    res.sort(key=lambda r: r["dyad"])
    N = len(res)
    out = dict(n_nuc=N, n_bp=nb, dyad_bp=[r["dyad"] for r in res], nuc_bp=[r["nnuc"] for r in res],
               linker_bp=[res[k + 1]["lo"] - res[k]["hi"] for k in range(N - 1)])
    for s in (1, 2):
        for k in range(N - s):
            i, jj = res[k], res[k + s]
            d = jj["c"] - i["c"]; r_ = abs(d @ i["n"])
            out.setdefault(f"d{s}", []).append(float(np.linalg.norm(d)))
            out.setdefault(f"rise{s}", []).append(float(r_))
            out.setdefault(f"shift{s}", []).append(float(np.linalg.norm(d - (d @ i["n"]) * i["n"])))
            out.setdefault(f"dyad{s}", []).append(float(np.degrees(np.arccos(np.clip(i["dy"] @ jj["dy"], -1, 1)))))
            out.setdefault(f"plane{s}", []).append(float(np.degrees(np.arccos(np.clip(abs(i["n"] @ jj["n"]), 0, 1)))))
    lc = [bp[res[k]["hi"]:res[k + 1]["lo"]].mean(0) for k in range(N - 1) if res[k + 1]["lo"] > res[k]["hi"]]
    out["dlink"] = [float(np.linalg.norm(lc[k + 1] - lc[k])) for k in range(len(lc) - 1)]
    al, be = [], []
    for k, r in enumerate(res):
        dip = r["dy"] - (r["dy"] @ r["n"]) * r["n"]; dip /= np.linalg.norm(dip)
        ax = np.cross(dip, r["n"])
        segs = []
        if r["lo"] - 10 >= 0 and (k == 0 or r["lo"] - 10 >= res[k - 1]["hi"]):
            segs.append(bp[r["lo"] - 10:r["lo"]])
        if r["hi"] + 10 <= nb and (k == N - 1 or r["hi"] + 10 <= res[k + 1]["lo"]):
            segs.append(bp[r["hi"]:r["hi"] + 10])
        for S in segs:
            g = S.mean(0); _, _, vt = np.linalg.svd(S - g, full_matrices=False)
            v = vt[0] if vt[0] @ (g - r["c"]) > 0 else -vt[0]
            vp = v - (v @ r["n"]) * r["n"]; va = v - (v @ ax) * ax
            ang = lambda w: float(np.degrees(np.arccos(np.clip(abs(w @ dip) / np.linalg.norm(w), 0, 1))))
            al.append(ang(vp)); be.append(ang(va))
    out["alpha"], out["beta"] = al, be
    return out


def build(path, assembly):
    prot, dna = chains_of(path)
    ks = list(dna)
    bp, miss = pair_strands(dna[ks[0]], dna[ks[1]])
    if assembly:
        d = MMCIF2Dict(path)
        i = d["_pdbx_struct_oper_list.type"].index("crystal symmetry operation")
        R = np.array([[float(d[f"_pdbx_struct_oper_list.matrix[{a}][{b}]"][i]) for b in (1, 2, 3)] for a in (1, 2, 3)])
        t = np.array([float(d[f"_pdbx_struct_oper_list.vector[{a}]"][i]) for a in (1, 2, 3)]) / 10
        p2, _ = chains_of(path, (R, t))
        bp2 = bp @ R.T + t
        ends = {(a, b): np.linalg.norm((bp[0] if a == 0 else bp[-1]) - (bp2[0] if b == 0 else bp2[-1])) for a in (0, 1) for b in (0, 1)}
        (a, b), gap = min(ends.items(), key=lambda x: x[1])
        A = bp if a == 1 else bp[::-1]; Bq = bp2 if b == 0 else bp2[::-1]
        print(f"  joined copies, end gap {gap:.2f} nm")
        bp = np.vstack([A, Bq]); prot = {**prot, **p2}
    return bp, octamers(prot), miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cifs", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--assembly", nargs="*", default=["1ZBB"])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for p in a.cifs:
        pid = os.path.basename(p).split(".")[0]
        for asm in ([False, True] if pid in a.assembly else [False]):
            bp, octs, miss = build(p, asm)
            g = geometry(bp, octs); g["unpaired_nt"] = miss
            name = pid + ("_asm" if asm else "")
            json.dump(g, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
            print(name, {k: (np.round(v, 1).tolist() if isinstance(v, list) else v) for k, v in g.items()})
