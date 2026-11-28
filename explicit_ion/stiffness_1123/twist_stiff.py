"""Twist stiffness of free bare DNA from the CG trajectory (macro.f32).
For bp i: d_i = S(strand 1, nt i) -> S(strand 2, partner). Local axis t_i from bp centres over +-6 bp.
Step twist = signed angle between d_i and d_{i+1} projected on the plane normal to t_i.
Twist persistence length C from Var(sum of k step twists) = k * h / C  (h = mean rise per bp along the axis),
fitted for k = kmin..kmax with blocks for errors.
  python twist_stiff.py <run> [--skip-ns 5] [--trim 10] [--blocks 5] [--out x.json]
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.getcwd())
import flex_model as fm, nucl_geom as ng
from openabc.utils.helper_functions import parse_pdb

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--trim", type=int, default=10); ap.add_argument("--blocks", type=int, default=5)
ap.add_argument("--kmin", type=int, default=5); ap.add_argument("--kmax", type=int, default=40)
ap.add_argument("--out", default="")
a = ap.parse_args()
st = json.load(open(f"{a.run}/setup.json"))
atoms = parse_pdb(f"{a.run}/cg_macro.pdb").reset_index(drop=True)
idx = ng.NuclIndex(atoms, fm.tail_mask())
X = np.fromfile(f"{a.run}/macro.f32", np.float32)
X = X[: len(X) // (st["n_macro"] * 3) * st["n_macro"] * 3].reshape(-1, st["n_macro"], 3).astype(float)
t_frame = st["frame_every"] * st["dt"] * 1e-6
X = X[int(a.skip_ns / t_frame):]
nb = idx.nbp
name = atoms["name"].to_numpy()
S1 = np.array([s[name[s] == "S"][0] for s in idx.s1])
S2 = np.array([idx.s2[nb - 1 - i][name[idx.s2[nb - 1 - i]] == "S"][0] for i in range(nb)])
C = np.stack([ng.bp_centres(x, idx) for x in X])                     # (F, nb, 3)
D = X[:, S2] - X[:, S1]                                              # (F, nb, 3)
w = 6
ii = np.arange(a.trim, nb - a.trim - 1)                               # steps i -> i+1
tw = np.zeros((len(X), len(ii))); rise = np.zeros((len(X), len(ii)))
for k, i in enumerate(ii):
    t = C[:, i + 1:i + 1 + w].mean(1) - C[:, i + 1 - w:i + 1].mean(1)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    p0 = D[:, i] - (D[:, i] * t).sum(-1, keepdims=True) * t
    p1 = D[:, i + 1] - (D[:, i + 1] * t).sum(-1, keepdims=True) * t
    p0 /= np.linalg.norm(p0, axis=-1, keepdims=True); p1 /= np.linalg.norm(p1, axis=-1, keepdims=True)
    tw[:, k] = np.arctan2((np.cross(p0, p1) * t).sum(-1), (p0 * p1).sum(-1))
    rise[:, k] = ((C[:, i + 1] - C[:, i]) * t).sum(-1)
h = float(rise.mean())
mean_tw = float(np.degrees(tw.mean()))
sign = np.sign(tw.mean())


def C_fit(T):
    ks = np.arange(a.kmin, a.kmax + 1)
    v = []
    for k in ks:
        cs = np.cumsum(np.concatenate([np.zeros((len(T), 1)), T], 1), 1)
        seg = cs[:, k:] - cs[:, :-k]                                     # all windows of k steps
        v.append(seg.var(0).mean())                                      # variance over frames, mean over position
    v = np.array(v)
    slope = np.polyfit(ks * h, v, 1)[0]
    return float(1 / slope), ks, v


Cp, ks, v = C_fit(tw)
blk = [C_fit(tw[B])[0] for B in np.array_split(np.arange(len(tw)), a.blocks)]
half = [C_fit(tw[B])[0] for B in np.array_split(np.arange(len(tw)), 2)]
step_sd = float(np.degrees(tw.std(0).mean()))
res = dict(run=a.run, frames=len(X), span_ns=len(X) * t_frame, steps_used=len(ii), rise_nm=h,
           mean_step_twist_deg=mean_tw * sign, step_twist_sd_deg=step_sd,
           C_twist_nm=Cp, C_blocks=blk, C_block_sem=float(np.std(blk, ddof=1) / np.sqrt(len(blk))), C_halves=half,
           C_single_step_nm=float(h / np.var(tw, 0).mean()), k_range=[a.kmin, a.kmax],
           note="C from Var(total twist over k steps) = k h / C; single-step value ignores step-step correlation")
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
