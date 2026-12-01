"""Readout of the dt check (#14): compare runs of one model at several time steps against a reference step (5 fs).

  python dt_summary.py --runs 10=<dir>,5=<dir>,2.5=<dir> [--nve 10=<dir>,5=<dir>,2.5=<dir>] [--ref 5]
                       [--skip-ns 2] [--blocks 6] [--out summary.json]

Fixed before running (dt check plan, #14):
  1. start-up: a run that stopped on a non-finite state (blowup.json) counts as a failure at that dt
  2. NVE drift per ns and per degree of freedom (nve.json); "not systematically larger" than at the reference dt.
     The plan fixes no number, so the drift and its ratio to the reference are reported, not gated (PASS/FAIL
     below covers 1, 3 and 4 only); the call on 2 is made by reading them.
  3. temperature per class (block means): within 1% of the reference (rigid bodies: 6 degrees of freedom, reported
     only)
  4. equilibrium observables, block means +- SEM after --skip-ns: within 2 SEM (combined) of the reference
     (wrapped bp, bound bp, D-T distances, z extension, P-ion RDF first peak position and height per ion)
Added after review (office, 2026-12-01), reported, not gated:
  - per-class temperature vs time: means over --t-block-ns blocks of the whole run, to see whether it relaxes
  - per class, which pattern a temperature offset from 300 K follows (after --skip-ns):
      "scales with dt"  T(largest dt) and T(smallest dt) differ by > 2 combined SEM and the dts are in order
                        -> integrator effect
      "same at every dt" offset > 1% at every dt and no such difference -> thermostat / equilibration (e.g. a cold
                        macromolecule under a global thermostat)
      "none"            within 1% of 300 K at every dt;  "unclear" otherwise
"""
import os, sys, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--nve", default="")
ap.add_argument("--ref", default="5"); ap.add_argument("--skip-ns", type=float, default=2.0)
ap.add_argument("--blocks", type=int, default=6); ap.add_argument("--out", default="summary.json")
ap.add_argument("--t-block-ns", type=float, default=2.0, help="block length for temperature vs time")
ap.add_argument("--T0", type=float, default=300.0)
a = ap.parse_args()
parse = lambda s: dict(kv.split("=", 1) for kv in s.split(",") if kv)
runs, nves = parse(a.runs), parse(a.nve)
assert a.ref in runs, "reference dt must be among --runs"
BINS = np.linspace(0.0, 2.0, 101); MID = 0.5 * (BINS[1:] + BINS[:-1]); SHELL = 4 / 3 * np.pi * np.diff(BINS ** 3)
IONS = ("Na", "Mg", "Cl")


def blocks(v, nb):
    v = np.asarray(v, float); v = v[: len(v) // nb * nb].reshape(nb, -1).mean(1)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(nb))


def read(d):
    r = dict(dir=d)
    if os.path.exists(f"{d}/blowup.json"):
        r["blowup_ps"] = json.load(open(f"{d}/blowup.json"))["nonfinite_ps"]
    hdr = open(f"{d}/obs.csv").readline().strip().split(",")
    X = np.loadtxt(f"{d}/obs.csv", delimiter=",", skiprows=1, ndmin=2)
    keep = X[:, 0] > a.skip_ns * 1000
    r["t_end_ns"] = float(X[-1, 0] / 1000) if len(X) else 0.0
    tb = np.floor(X[:, 0] / 1000 / a.t_block_ns - 1e-9).astype(int)
    r["T_vs_time"] = {c: [float(X[tb == b, hdr.index(c)].mean()) for b in np.unique(tb)]
                      for c in hdr if c.startswith("T_")}
    r["T_block_ns"] = a.t_block_ns
    if keep.sum() < 2 * a.blocks:
        r["note"] = "too short after skip"; return r
    obs = {}
    for c in hdr[1:]:
        if c.startswith("T_") or c in ("n_wrapped", "n_bound", "d_D1_T_nm", "d_D2_T_nm", "ext_z_nm", "epot_kcal"):
            obs[c] = blocks(X[keep, hdr.index(c)], a.blocks)
    # RDF blocks (1 ns each): pair counts per frame per ion, divided by shell volume -> first peak in 0.25-0.9 nm
    R = np.load(f"{d}/rdf.npy"); F = np.load(f"{d}/rdf_frames.npy")
    setup = json.load(open(f"{d}/setup.json"))
    nion = {"Na": setup["Na"], "Mg": setup["Mg"], "Cl": setup["Cl"]}
    use = np.arange(len(F)) >= int(a.skip_ns)
    use &= F > 0
    win = (MID > 0.25) & (MID < 0.9)
    for k, ion in enumerate(IONS):
        if nion[ion] == 0 or use.sum() < 2:
            continue
        dens = R[use, k] / F[use, None] / nion[ion] / SHELL
        pos = MID[win][np.argmax(dens[:, win], 1)]; hgt = dens[:, win].max(1)
        nb = min(a.blocks, len(pos))
        obs[f"rdf_{ion}P_peak_nm"] = blocks(pos, nb); obs[f"rdf_{ion}P_peak_height"] = blocks(hgt, nb)
    r["obs"] = obs
    r["speed_note"] = setup.get("dt")
    return r


res = {dt: read(d) for dt, d in runs.items()}
for dt, d in nves.items():
    if os.path.exists(f"{d}/nve.json"):
        j = json.load(open(f"{d}/nve.json"))
        res.setdefault(dt, {})["nve"] = {k: j[k] for k in ("drift_kcal_per_ns", "drift_kT_per_ns_per_dof",
                                                           "etot_sd_kcal", "T_mean_K", "dof", "precision")}
ref = res[a.ref]
verdict = {}
for dt, r in res.items():
    if dt == a.ref:
        continue
    v = dict(startup_ok="blowup_ps" not in r, failures=[])
    if "blowup_ps" in r:
        v["failures"].append(f"start-up: non-finite at {r['blowup_ps']} ps")
    for k, (m, s) in r.get("obs", {}).items():
        if k not in ref.get("obs", {}):
            continue
        m0, s0 = ref["obs"][k]
        if k == "T_rigid_K":
            continue                                           # 6 degrees of freedom: reported only, too noisy for 1%
        if k.startswith("T_"):
            ok = abs(m - m0) <= 0.01 * m0
            crit = "1%"
        elif k == "epot_kcal":
            continue                                           # reported only (depends on dt through the integrator)
        else:
            ok = abs(m - m0) <= 2 * np.hypot(s, s0)
            crit = "2 SEM"
        if not ok:
            v["failures"].append(f"{k}: {m:.4g} +- {s:.2g} vs {m0:.4g} +- {s0:.2g} ({crit})")
    if "nve" in r and "nve" in ref:
        d1, d0 = abs(r["nve"]["drift_kT_per_ns_per_dof"]), abs(ref["nve"]["drift_kT_per_ns_per_dof"])
        v["nve_drift_ratio_vs_ref"] = d1 / d0 if d0 > 0 else None
    v["pass"] = not v["failures"]
    verdict[dt] = v

pattern = {}
dts_num = sorted((dt for dt in res if "T_all_K" in res[dt].get("obs", {})), key=float)
for c in sorted(set().union(*[[k for k in r.get("obs", {}) if k.startswith("T_")] for r in res.values()])):
    have = [dt for dt in dts_num if c in res[dt]["obs"]]
    if len(have) < 2:
        continue
    m = np.array([res[dt]["obs"][c][0] for dt in have]); s = np.array([res[dt]["obs"][c][1] for dt in have])
    lo, hi = 0, len(have) - 1                                  # smallest and largest dt
    differ = abs(m[hi] - m[lo]) > 2 * np.hypot(s[hi], s[lo])
    ordered = np.all(np.diff(m) >= 0) or np.all(np.diff(m) <= 0)
    off = np.abs(m - a.T0) > 0.01 * a.T0
    if differ and ordered:
        p = "scales with dt (integrator)"
    elif off.all() and not differ:
        p = "same at every dt (thermostat / equilibration)"
    elif not off.any():
        p = "none (within 1% of T0 at every dt)"
    else:
        p = "unclear"
    pattern[c] = dict(dt_fs=have, mean_K=m.tolist(), sem_K=s.tolist(), pattern=p)

json.dump(dict(ref=a.ref, skip_ns=a.skip_ns, blocks=a.blocks, runs=res, verdict=verdict, T_pattern=pattern),
          open(a.out, "w"), indent=1)
keys = sorted(set().union(*[r.get("obs", {}).keys() for r in res.values()]))
dts = sorted(res, key=float, reverse=True)
print(f"{'observable':28s}" + "".join(f"{dt + ' fs':>22s}" for dt in dts))
for k in keys:
    print(f"{k:28s}" + "".join(f"{'%.4g +- %.2g' % tuple(res[dt]['obs'][k]) if k in res[dt].get('obs', {}) else '-':>22s}"
                               for dt in dts))
for dt in dts:
    if "nve" in res[dt]:
        n = res[dt]["nve"]
        print(f"NVE {dt} fs: drift {n['drift_kcal_per_ns']:+.3f} kcal/mol/ns = {n['drift_kT_per_ns_per_dof']:+.2e} kT/ns/dof")
for dt, v in verdict.items():
    print(f"{dt} fs vs {a.ref} fs (start-up, temperatures, observables): {'PASS' if v['pass'] else 'FAIL'}" + "".join(f"\n   {f}" for f in v["failures"])
          + (f"\n   NVE |drift| ratio to {a.ref} fs: {v['nve_drift_ratio_vs_ref']:.2f} (reported, not gated)"
             if v.get("nve_drift_ratio_vs_ref") else ""))
print(f"\nper-class temperature vs time (K, {a.t_block_ns:g} ns blocks over the whole run):")
for dt in dts:
    for c, v in res[dt].get("T_vs_time", {}).items():
        print(f"  {dt:>4s} fs {c:10s} " + " ".join(f"{x:6.1f}" for x in v))
print("\ntemperature pattern across dt (after skip):")
for c, p in pattern.items():
    print(f"  {c:10s} " + "  ".join(f"{d} fs {mm:.1f}+-{ss:.1f}" for d, mm, ss in zip(p['dt_fs'], p['mean_K'], p['sem_K']))
          + f"  -> {p['pattern']}")
print("written", os.path.abspath(a.out))
