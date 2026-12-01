"""Build checks for array runs with the flex core (pull_mono --k K --k-last K2), no MD.

  python check_array_build.py <array dir> <pair coeff> <rigid file> <outdir> [--template T --template-base-steps openabc]
                               [--base-steps authors|openabc] [--k0 5 --k1 8 --nrl 167 --flank 20]
Without --template, x3dna builds the DNA template from the chosen table (needs x3dna at /opt/x3dna).

Builds the mononucleosome k0 and the array k0..k1 with build_flex_system (as pull_mono does; no ions) and checks:
  1. protein bonds / angles / dihedrals, native pairs and nonbonded exclusions never join two octamers;
  2. native pairs per class (intra / dimer-tetramer / dimer-dimer) = N x the mononucleosome's, and the same per octamer;
  3. on the mononucleosome, ArrayIndex gives the same core / subunits / tails / ends as NuclIndex;
  4. alignment: on the start coordinates, the bp bound to octamer j (1 nm to its core CA) lie in its own window
     [win0_j, win0_j + 147), and the per-octamer bound counts match the mononucleosome's.
Writes <outdir>/check_array_build.json; exits 1 if a check fails.
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import flex_model as fm, inputs, nucl_geom as ng

ap = argparse.ArgumentParser()
ap.add_argument("array"); ap.add_argument("pair_coeff"); ap.add_argument("rigid_file"); ap.add_argument("out")
ap.add_argument("--template", default=""); ap.add_argument("--template-base-steps", default="openabc")
ap.add_argument("--base-steps", default="openabc", choices=("openabc", "authors"))
ap.add_argument("--k0", type=int, default=5); ap.add_argument("--k1", type=int, default=8)
ap.add_argument("--nrl", type=int, default=167); ap.add_argument("--flank", type=int, default=20)
A = ap.parse_args()
arr_dir, pc, rf, out = (os.path.abspath(v) for v in (A.array, A.pair_coeff, A.rigid_file, A.out))
tmpl = os.path.abspath(A.template) if A.template else ""
k0, k1, nrl, flank = A.k0, A.k1, A.nrl, A.flank
os.makedirs(out, exist_ok=True); os.chdir(out)
NPH = fm.NPH
res, ok = {}, True


def build(k_a, k_b, tag):
    dna = f"{tag}_dna.pdb"
    prots, nbp = inputs.array_from_array(arr_dir, k_a, k_b, flank, nrl, dna)
    spec = dict(aa=dna, template=tmpl, template_base_steps=A.template_base_steps) if tmpl else dna
    model, system, info = fm.build_flex_system(prots, [spec], pc, np.array([], int), (50.0, 50.0, 260.0),
                                               rigid_group_file=rf, prefix=tag, dna_rules="lammps", base_steps=A.base_steps)
    return model, info, nbp


def check(name, cond, detail):
    global ok
    res[name] = dict(ok=bool(cond), detail=detail); ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}", flush=True)


mm_, mi, mnbp = build(k0, k0, "mono")
am, ai, anbp = build(k0, k1, "array")
n = k1 - k0 + 1
npro = n * NPH
# 1. nothing joins two octamers
for attr, cols in (("protein_bonds", 2), ("protein_angles", 3), ("protein_dihedrals", 4), ("native_pairs", 2)):
    d = getattr(am, attr)[[f"a{i}" for i in range(1, cols + 1)]].to_numpy(int)
    assert (d < npro).all()
    o = d // NPH
    bad = int((o != o[:, :1]).any(1).sum())
    check(f"intra-octamer {attr}", bad == 0, f"{len(d)} terms, {bad} across octamers")
ex = np.array(sorted(ai["excl"]))
pp = ex[(ex < npro).all(1)]
bad = int((pp[:, 0] // NPH != pp[:, 1] // NPH).sum())
check("intra-octamer exclusions (protein-protein)", bad == 0, f"{len(pp)} protein-protein exclusions, {bad} across octamers")
# 2. native pair counts
cm = np.bincount(mi["native_pairs"]["cls"].to_numpy(int), minlength=3)
ca = np.bincount(ai["native_pairs"]["cls"].to_numpy(int), minlength=3)
o1 = ai["native_pairs"]["a1"].to_numpy(int) // NPH
per = [np.bincount(ai["native_pairs"]["cls"].to_numpy(int)[o1 == j], minlength=3).tolist() for j in range(n)]
check("native pairs per class = N x mono", (ca == n * cm).all(), f"mono {cm.tolist()}, array {ca.tolist()}, N = {n}")
check("native pairs per octamer = mono", all(p == cm.tolist() for p in per), f"per octamer {per}")
for attr in ("protein_bonds", "protein_angles", "protein_dihedrals"):
    a_, m_ = len(getattr(am, attr)), len(getattr(mm_, attr))
    check(f"{attr} = N x mono", a_ == n * m_, f"mono {m_}, array {a_}")
# 3. ArrayIndex == NuclIndex on the mononucleosome
ni = ng.NuclIndex(mi["atoms"], mi["tail"])
ax = ng.ArrayIndex(mi["atoms"], mi["tail"], 1, nrl, flank)
same = (np.array_equal(ni.core, ax.core) and np.array_equal(ni.end1, ax.end1) and np.array_equal(ni.end2, ax.end2)
        and all(np.array_equal(ni.sub[s], ax.oct_sub[0][s]) for s in ni.sub)
        and list(ni.tails) == list(ax.oct_tails[0]) and all(np.array_equal(ni.tails[t], ax.oct_tails[0][t]) for t in ni.tails))
xm = mi["atoms"][["x", "y", "z"]].to_numpy(float) / 10
same &= np.array_equal(ni.bound_bp(xm), ax.bound_each(xm)[0])
check("ArrayIndex == NuclIndex (mono)", same, "core, subunits, tails, ends, bound flags")
# 4. alignment on the start coordinates
idx = ng.ArrayIndex(ai["atoms"], ai["tail"], n, nrl, flank)
xa = ai["atoms"][["x", "y", "z"]].to_numpy(float) / 10
B = idx.bound_each(xa)
mono_b = ni.bound_bp(xm)
mono_in = np.where(mono_b)[0] - flank
rows = []
for j in range(n):
    w = np.where(B[j])[0]
    inside = int(((w >= idx.win0[j]) & (w < idx.win0[j] + 147)).sum())
    same_pattern = np.array_equal(w - idx.win0[j], mono_in)
    rows.append(dict(octamer=k0 + j, bound=len(w), inside_window=inside, same_bp_as_mono=bool(same_pattern),
                     summary=ng.wrapped_summary(B[j])))
check("bound bp inside own window", all(r["inside_window"] == r["bound"] for r in rows),
      "; ".join(f"oct {r['octamer']}: {r['inside_window']}/{r['bound']}" for r in rows))
check("bound bp pattern = mono", all(r["same_bp_as_mono"] for r in rows),
      f"mono bound {int(mono_b.sum())}; array {[r['bound'] for r in rows]}")
span = xa[:ai["n_macro"]].max(0) - xa[:ai["n_macro"]].min(0)
res["info"] = dict(base_steps=A.base_steps, template=tmpl or "x3dna", base_steps_sha256=ai.get("base_steps_sha256"),
                   nbp_mono=mnbp, nbp_array=anbp, n_macro=int(ai["n_macro"]), win0=idx.win0, dyad_bp=idx.dyad_bp,
                   start_span_nm_unrotated=[round(float(v), 1) for v in span], per_octamer=rows,
                   native_mono=cm.tolist(), native_array=ca.tolist())
print(json.dumps(res["info"], default=str))
json.dump(res, open("check_array_build.json", "w"), indent=1, default=str)
sys.exit(0 if ok else 1)
