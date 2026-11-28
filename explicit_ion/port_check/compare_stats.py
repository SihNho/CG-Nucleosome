"""Stage 3 (comparison): equilibrium statistics of LAMMPS vs OpenMM production runs of the same system.

  python compare_stats.py --lmp lmp_nvt.dump [--lmp more.dump ...] --omm runA [runB ...] [--skip-ns 1] [--out DIR]

--lmp: LAMMPS dumps 'id type xu yu zu' every 10 ps (run L3). --omm: om_nvt.py output dirs.
Per frame:
  end1_nm, end2_nm  distance of each DNA end (first / last phosphate of strand 1) from the histone-CA centroid
  dna_ee_nm         DNA end-to-end distance;  rg_macro_nm   radius of gyration of histones + DNA
  p_contact         phosphates within 1.0 nm of a histone CA;  tail_dna   tail CA within 1.0 nm of a DNA site
  nNa/nMg/nCl_P     ions within 0.7 nm (cations) / 0.7 nm (Cl) of a phosphate
plus RDFs Na-P, Mg-P, Cl-P (0-2 nm). Each scalar: mean, block standard error (5 blocks per engine, pooled over
runs) and the difference in units of the combined error (|z| < 2 -> consistent).
Outputs: stage3_stats.json, stats.png, rdf.png
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pc_common as pc
from openabc.utils.chromatin_helper_functions import _histone_tail_atoms

ap = argparse.ArgumentParser()
ap.add_argument("--lmp", nargs="+", required=True); ap.add_argument("--omm", nargs="+", required=True)
ap.add_argument("--skip-ns", type=float, default=1.0); ap.add_argument("--frame-ps", type=float, default=10.0)
ap.add_argument("--out", default="stage3_stats")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
B = pc.BOX
RB = np.linspace(0, 2.0, 81)

def frames_lmp(path):
    lo0 = None
    for step, lo, hi, D in pc.read_dump(path):
        if lo0 is None:
            lo0 = lo; yield D["type"].astype(int)
        yield (np.stack([D["xu"], D["yu"], D["zu"]], 1) - lo0) / 10.0

def frames_omm(run):
    js = json.load(open(f"{run}/setup.json")); n = js["n"]
    X = np.memmap(f"{run}/all.f32", np.float32, "r").reshape(-1, n, 3)
    first = True
    for x in X:
        if first:
            yield None; first = False
        yield np.asarray(x, float)

def analyse(gen, types=None):
    t0 = next(gen)
    types = t0 if t0 is not None else types
    cls = pc.particle_classes(types)
    P = cls["P"]; Pd = P[P >= 974]; s1 = Pd[:146]
    ca = cls["CA"]; tail = np.array([i for i in _histone_tail_atoms if i < 974])
    dna = np.arange(974, pc.NM)
    rows, rdf = [], {k: np.zeros(len(RB) - 1) for k in ("Na", "Mg", "Cl")}; nfr = 0
    skip = int(a.skip_ns * 1000 / a.frame_ps)
    for k, x in enumerate(gen):
        if k < skip:
            continue
        m = x[:pc.NM]
        core = m[ca].mean(0)
        r = dict(end1_nm=np.linalg.norm(m[s1[0]] - core), end2_nm=np.linalg.norm(m[s1[-1]] - core),
                 dna_ee_nm=np.linalg.norm(m[s1[-1]] - m[s1[0]]),
                 rg_macro_nm=np.sqrt(((m - m.mean(0)) ** 2).sum(1).mean()))
        tca = cKDTree(m[ca]); r["p_contact"] = int((tca.query(m[Pd])[0] < 1.0).sum())
        r["tail_dna"] = int((cKDTree(m[dna]).query(m[tail])[0] < 1.0).sum())
        xp = x[P] % B; tp = cKDTree(xp, boxsize=B)
        for ion in ("Na", "Mg", "Cl"):
            idx = cls[ion]
            if len(idx) == 0:
                r[f"n{ion}_P"] = 0; continue
            xi = x[idx] % B
            d, _ = tp.query(xi)
            r[f"n{ion}_P"] = int((d < 0.7).sum())
            pairs = tp.sparse_distance_matrix(cKDTree(xi, boxsize=B), RB[-1], output_type="ndarray")
            rdf[ion] += np.histogram(pairs["v"], RB)[0]
        rows.append(r); nfr += 1
    shell = 4 / 3 * np.pi * (RB[1:] ** 3 - RB[:-1] ** 3)
    for ion in rdf:
        ni = len(cls[ion])
        if ni and nfr:
            rdf[ion] = rdf[ion] / (nfr * len(P) * ni / B ** 3 * shell)
    return rows, rdf

def pool(sources, reader):
    allrows, rdfs, types = [], [], None
    for s in sources:
        g = reader(s)
        if reader is frames_lmp:
            rows, rdf = analyse(g)
        else:
            t = next(frames_lmp(a.lmp[0]))         # types from the LAMMPS dump (same system)
            rows, rdf = analyse(g, t)
        allrows.append(rows); rdfs.append(rdf)
    return allrows, {k: np.mean([r[k] for r in rdfs], 0) for k in rdfs[0]}

L_rows, L_rdf = pool(a.lmp, frames_lmp)
O_rows, O_rdf = pool(a.omm, frames_omm)

def stats(runs, key):
    blocks = []
    for rows in runs:
        v = np.array([r[key] for r in rows], float)
        blocks += [b.mean() for b in np.array_split(v, 5) if len(b)]
    blocks = np.array(blocks)
    return blocks.mean(), blocks.std(ddof=1) / np.sqrt(len(blocks)), np.concatenate([[r[key] for r in rows] for rows in runs])

keys = list(L_rows[0][0].keys())
res = {}
print(f"{'quantity':12s} {'LAMMPS':>18s} {'OpenMM':>18s} {'z':>6s}")
fig, ax = plt.subplots(2, (len(keys) + 1) // 2, figsize=(3.2 * ((len(keys) + 1) // 2), 6))
for k, x_ in zip(keys, ax.flat):
    mL, eL, vL = stats(L_rows, k); mO, eO, vO = stats(O_rows, k)
    z = (mO - mL) / np.hypot(eL, eO) if np.hypot(eL, eO) > 0 else 0.0
    res[k] = dict(lammps=mL, lammps_se=eL, openmm=mO, openmm_se=eO, z=z, n_lammps=len(vL), n_openmm=len(vO))
    print(f"{k:12s} {mL:10.3f} +- {eL:5.3f} {mO:10.3f} +- {eO:5.3f} {z:6.2f}")
    bins = np.histogram_bin_edges(np.concatenate([vL, vO]), 30)
    x_.hist(vL, bins, density=True, alpha=0.5, label="LAMMPS"); x_.hist(vO, bins, density=True, alpha=0.5, label="OpenMM")
    x_.set_title(f"{k}  z={z:.1f}", fontsize=9)
ax.flat[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{a.out}/stats.png", dpi=120); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5)); rc = 0.5 * (RB[1:] + RB[:-1])
for x_, ion in zip(ax, ("Na", "Mg", "Cl")):
    x_.plot(rc, L_rdf[ion], label="LAMMPS"); x_.plot(rc, O_rdf[ion], "--", label="OpenMM")
    x_.set_title(f"{ion}-P"); x_.set_xlabel("r (nm)")
ax[0].legend(); fig.tight_layout(); fig.savefig(f"{a.out}/rdf.png", dpi=120); plt.close(fig)
json.dump(dict(scalars=res, rdf_r_nm=rc.tolist(), rdf_lammps={k: v.tolist() for k, v in L_rdf.items()},
               rdf_openmm={k: v.tolist() for k, v in O_rdf.items()}), open(f"{a.out}/stage3_stats.json", "w"),
          indent=1, default=float)
print("written", os.path.abspath(f"{a.out}/stage3_stats.json"))
