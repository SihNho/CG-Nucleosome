"""Environment gates: does this image/host build the same simulations as the MD PC reference (nucmd, 2026-11)?

  python gates/run_gates.py [--gates a,b,c] [--cuda --device 0] [--tag <image tag>] [--make-ref]

Every gate needs a visible GPU (since 2026-11-29): DNA templates go through OpenABC's fix_pdb, which runs on CUDA single
via model/cg_platform.py (the CUDA template standard). Energies in a stay on the Reference platform. --cuda adds gate d.
Pin one GPU (scripts/cgrun.sh, or CUDA_VISIBLE_DEVICES); --device also sets CG_TPL_DEVICE for the template builds.
  a  model_flex build fingerprint (tests/build_check.py) for dna_rules openabc and lammps, Reference platform.
     Exact: particle/ion counts, exclusions, natives, mass and charge sums, positions_sha.  |dE| <= 1e-6 kcal/mol per
     force group.  system_xml_sha is reported only (it differs between envs that give identical energies).
  b  rigid-core parameter audit vs the authors' LAMMPS lists (port_check/param_audit.py) with the OpenABC base-step
     table and with the authors' BaseSteps.py table (port_check/audit_authors_tbl.py).  Every "max |d|" and "mean |d|"
     value must match the reference to 1e-9 absolute + 1e-6 relative, and the matched-item counts exactly.
  c  x3dna template rebuild for 150 bp (stiffness_1123/stiff_tpl.py): both CG templates' atom lists exact and
     coordinates within 0.002 A of the reference (the PDB's last decimal can flip between rebuilds), RMSDs to 1e-6 A.
  d  (--cuda only) one pair-PMF window build with the authors' rules, r60 theta0, 80 A start, 0 MD steps
     (model/run_pair2d_rules.py): particles, n_rule_excl exact; E_before_min within 0.05 kcal/mol (mixed precision,
     provisional tolerance) of the 3080 value.  Uses about one minute of GPU time for the minimisation.
     E_after_min is reported only, never gated or used as a target: the CUDA minimiser's summation order is not
     deterministic, and repeated runs of the same code on one GPU spread by ~400 kcal/mol (3080 Ti, 2026-11-29).
Paths: CG_ROOT (default ~/md_nucleosome_WT) holds explicit_ion/, ref/, tools/.  X3DNA must point to x3dna v2.4;
gates b, c and d all call it (b and d through from_atomistic_pdb).  Only gate a runs without x3dna.
Every script reads CG_ROOT (same default), and this script exports the resolved CG_ROOT to the steps it runs.
Output: $CG_OUT (default $CG_ROOT/gates_out)/gates_<tag>_<host>.json.  --make-ref writes the reference files instead,
for every gate it runs. b refs keep only the audit table: warnings and the "Time used" line are dropped, because their
position and the wall time vary between runs. With --make-ref, d replaces the old ref (until 2026-11-29 a byte copy of
the 11/22 production window, built outside the container). The old ref's values and the differences from it are kept in
the output JSON as old_ref_* / d*_vs_old_ref, so the change is reported, not hidden. A d ref is not byte-comparable
across PCs (build_s, device name, GPU last digits); compare its gated keys and E_before_min instead.
"""
import os, sys, json, re, hashlib, argparse, subprocess, platform, shutil, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--gates", default="a,b,c"); ap.add_argument("--cuda", action="store_true")
ap.add_argument("--device", default="0"); ap.add_argument("--tag", default=os.environ.get("CG_IMAGE_TAG", "noimage"))
ap.add_argument("--make-ref", action="store_true")
a = ap.parse_args()
gates = a.gates.split(",") + (["d"] if a.cuda and "d" not in a.gates else [])

ROOT = os.path.realpath(os.path.expanduser(os.environ.get("CG_ROOT", "~/md_nucleosome_WT")))
os.environ["CG_ROOT"] = ROOT
E = f"{ROOT}/explicit_ion"
HERE = os.path.dirname(os.path.abspath(__file__))
REF = f"{HERE}/ref_mdpc"
OUT = os.path.expanduser(os.environ.get("CG_OUT", f"{ROOT}/gates_out")); os.makedirs(OUT, exist_ok=True)
PY = sys.executable
PC = f"{E}/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
TPL = f"{E}/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb"
RS = f"{ROOT}/ref/Explicit_Ion_Chromatin/Examples/single_nucleosome/setup"
ENV = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
           OPENMM_CPU_THREADS=os.environ.get("OPENMM_CPU_THREADS", "2"))
# Every gate keeps the caller's GPU visibility: DNA templates are built on CUDA single (model/cg_platform.py), and
# hiding the GPU for a-c (as before 2026-11-29) built CPU templates that production never used.
ENV.setdefault("CG_TPL_DEVICE", a.device)   # templates on the same visible device as gate d


def sh(cmd, cwd, log):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


NOISE = re.compile(r"FutureWarning|^  mol\['mass'\]|^Time used|^\s*$")


def audit_table(src, dst):
    """Copy an audit log as a ref, keeping only the table lines (see the docstring)."""
    open(dst, "w").writelines(l for l in open(src) if not NOISE.search(l))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def close(x, y, abs_tol, rel_tol=0.0):
    return abs(x - y) <= abs_tol + rel_tol * abs(y)


work = tempfile.mkdtemp(prefix="gates_", dir=OUT)
res = dict(tag=a.tag, host=platform.node(), python=platform.python_version(), root=ROOT, work=work,
           time=time.strftime("%Y-%m-%d %H:%M:%S"), gates={})
try:
    import openmm, numpy, pandas
    res.update(openmm=openmm.__version__, openmm_git=openmm.version.git_revision, numpy=numpy.__version__,
               pandas=pandas.__version__, x3dna=os.environ.get("X3DNA", ""))
except Exception as e:
    res["import_error"] = repr(e)

# ---------------- a: model_flex build fingerprint ----------------
if "a" in gates:
    for rules in ("openabc", "lammps"):
        name = f"a_build_{rules}"; o = f"{work}/{name}.json"
        rc, dt = sh([PY, f"{E}/model_flex_v1123/tests/build_check.py", "--template", TPL, "--array",
                     f"{E}/array/n12_l20_tw34.3", "--pair-coeff", PC, "--out", o, "--dna-rules", rules],
                    work, f"{work}/{name}.log")
        g = dict(rc=rc, seconds=round(dt), fails=[])
        if rc == 0 and a.make_ref:
            os.makedirs(REF, exist_ok=True); shutil.copy(o, f"{REF}/{name}.json"); g["made_ref"] = True
        elif rc == 0:
            new, ref = json.load(open(o)), json.load(open(f"{REF}/{name}.json"))
            for sysn in ("bare150", "mono187"):
                n, r = new[sysn], ref[sysn]
                for k in ("particles", "n_macro", "Na", "Mg", "Cl", "n_excl", "n_excl_openabc", "n_special",
                          "n_native", "n_tail", "n_forces", "positions_sha"):
                    if n[k] != r[k]:
                        g["fails"].append(f"{sysn}.{k}: {n[k]} vs ref {r[k]}")
                for k in ("mass_sum", "charge_sum"):
                    if not close(n[k], r[k], 1e-6):
                        g["fails"].append(f"{sysn}.{k}: {n[k]} vs ref {r[k]}")
                for grp, v in r["E_group_kcal"].items():
                    w = n["E_group_kcal"].get(grp)
                    if w is None or not close(w, v, 1e-6):
                        g["fails"].append(f"{sysn}.E_group[{grp}]: {w} vs ref {v}")
                g[f"{sysn}_dE_total"] = n["E_total_kcal"] - r["E_total_kcal"]
                g[f"{sysn}_xml_sha_same"] = n["system_xml_sha"] == r["system_xml_sha"]
        else:
            g["fails"].append(f"build_check exit {rc}, see {name}.log")
        g["pass"] = rc == 0 and not g["fails"]
        res["gates"][name] = g

# ---------------- b: parameter audit vs LAMMPS lists ----------------
PAT = re.compile(r"max \|d\| ([-+0-9.eE]+)\s+mean \|d\| ([-+0-9.eE]+)\s+n\(\|d\|>1e-4\) (\d+)")
CNT = re.compile(r"(\d+) items matched \(LAMMPS list has (\d+)\)")


def audit_numbers(path):
    txt = open(path).read()
    return [tuple(float(v) for v in m.groups()) for m in PAT.finditer(txt)], [m.groups() for m in CNT.finditer(txt)]


if "b" in gates:
    for table in ("openabc", "authors"):
        name = f"b_audit_{table}"; d = f"{work}/{name}"; os.makedirs(d)
        rc, dt = sh([PY, f"{E}/port_check/audit_authors_tbl.py", table, "--ref", f"{E}/lmp_ref",
                     "--prot", f"{RS}/sbm_scripts/single_nucl/smog2/nucleosome_prot.pdb",
                     "--dna", f"{RS}/post_processing/dnaCoord_from_xtal/nucleosome_dna.pdb"], d, f"{d}/audit.txt")
        g = dict(rc=rc, seconds=round(dt), fails=[])
        if rc == 0 and a.make_ref:
            os.makedirs(REF, exist_ok=True); audit_table(f"{d}/audit.txt", f"{REF}/{name}.txt"); g["made_ref"] = True
        elif rc == 0:
            nv, nc = audit_numbers(f"{d}/audit.txt"); rv, rcnt = audit_numbers(f"{REF}/{name}.txt")
            if nc != rcnt:
                g["fails"].append(f"matched counts differ: {nc} vs ref {rcnt}")
            if len(nv) != len(rv) or not rv:
                g["fails"].append(f"{len(nv)} audit rows vs ref {len(rv)}")
            for i, (x, y) in enumerate(zip(nv, rv)):
                if not (close(x[0], y[0], 1e-9, 1e-6) and close(x[1], y[1], 1e-9, 1e-6) and x[2] == y[2]):
                    g["fails"].append(f"row {i}: {x} vs ref {y}")
            g["rows"] = len(nv)
        else:
            g["fails"].append(f"param_audit exit {rc}, see {name}/audit.txt")
        g["pass"] = rc == 0 and not g["fails"]
        res["gates"][name] = g

# ---------------- c: x3dna template rebuild ----------------
if "c" in gates:
    name = "c_templates"; d = f"{work}/{name}"
    rc, dt = sh([PY, f"{E}/stiffness_1123/stiff_tpl.py", d], work, f"{work}/{name}.log")
    g = dict(rc=rc, seconds=round(dt), fails=[])
    if rc == 0:
        j = json.load(open(f"{d}/templates.json"))
        new = dict(sha_openabc=sha(f"{d}/cg_tpl_openabc_template.pdb"), sha_authors=sha(f"{d}/cg_tpl_authors_template.pdb"),
                   rmsd_openabc_vs_array_A=j["rmsd_openabc_vs_array_A"], rmsd_authors_vs_openabc_A=j["rmsd_authors_vs_openabc_A"],
                   changed_authors=j["authors"]["changed"], sequence=j["sequence"])
        if a.make_ref:
            os.makedirs(REF, exist_ok=True); json.dump(new, open(f"{REF}/{name}.json", "w"), indent=1)
            for v in ("openabc", "authors"):
                shutil.copy(f"{d}/cg_tpl_{v}_template.pdb", f"{REF}/c_cg_tpl_{v}_template.pdb")
            g["made_ref"] = True
        else:
            ref = json.load(open(f"{REF}/{name}.json"))
            for k in ("changed_authors", "sequence"):
                if new[k] != ref[k]:
                    g["fails"].append(f"{k}: {new[k]} vs ref {ref[k]}")
            # PDB coordinates carry 3 decimals; the last digit can flip between rebuilds, so compare coordinates
            # (max |dx| <= 0.002 A, same atom names) and report the file sha only for information
            def pdb_atoms(p):
                L = [l for l in open(p) if l.startswith("ATOM")]
                return [l[12:27] for l in L], [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]
            for v in ("openabc", "authors"):
                na, xa = pdb_atoms(f"{d}/cg_tpl_{v}_template.pdb"); nr, xr = pdb_atoms(f"{REF}/c_cg_tpl_{v}_template.pdb")
                if na != nr:
                    g["fails"].append(f"{v} template atom list differs"); continue
                dx = max(abs(p - q) for u, w in zip(xa, xr) for p, q in zip(u, w))
                g[f"max_dx_{v}_A"] = dx; g[f"sha_same_{v}"] = new[f"sha_{v}"] == ref[f"sha_{v}"]
                if dx > 0.002:
                    g["fails"].append(f"{v} template max |dx| {dx} A > 0.002")
            for k in ("rmsd_openabc_vs_array_A", "rmsd_authors_vs_openabc_A"):
                if not close(new[k], ref[k], 1e-6):
                    g["fails"].append(f"{k}: {new[k]} vs ref {ref[k]}")
            g.update({k: new[k] for k in ("rmsd_openabc_vs_array_A", "rmsd_authors_vs_openabc_A")})
    else:
        g["fails"].append(f"stiff_tpl exit {rc}, see {name}.log")
    g["pass"] = rc == 0 and not g["fails"]
    res["gates"][name] = g

# ---------------- d: pair-PMF window build on CUDA (optional) ----------------
if "d" in gates:
    name = "d_stage2_r60_t0_lammps"; d = f"{work}/{name}"
    ENV.update(DNA_RULES="lammps", RSTART_MIN_A="80")
    rc, dt = sh([PY, f"{E}/model/run_pair2d_rules.py", d, "60", "0", "19505", "260", "19737", "60", "0", a.device],
                work, f"{work}/{name}.log")
    g = dict(rc=rc, seconds=round(dt), fails=[], device_index=a.device,
             cuda_visible_devices=ENV.get("CUDA_VISIBLE_DEVICES"), cuda_device_order=ENV.get("CUDA_DEVICE_ORDER"))
    try:   # record which GPU the window ran on (same visibility and DeviceIndex as the run above)
        import openmm as mm
        _s = mm.System(); _s.addParticle(1.0)
        _c = mm.Context(_s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"DeviceIndex": a.device})
        g["device_name"] = _c.getPlatform().getPropertyValue(_c, "DeviceName"); del _c
    except Exception as e:
        g["device_name"] = f"unknown ({str(e)[:80]})"
    if rc == 0:
        s = json.load(open(f"{d}/setup.json")); ref = json.load(open(f"{REF}/{name}_setup.json"))
        for k in ("particles", "n_macro", "Na", "Mg", "Cl", "n_rule_excl", "pme", "seed", "ndof", "rstart_A", "dna_rules"):
            if s[k] != ref[k]:
                g["fails"].append(f"{k}: {s[k]} vs ref {ref[k]}")
        g["dE_before_min"] = s["E_before_min"] - ref["E_before_min"]
        g["dE_after_min"] = s["E_after_min"] - ref["E_after_min"]
        if abs(g["dE_before_min"]) > 0.05:
            g["fails"].append(f"E_before_min {s['E_before_min']} vs ref {ref['E_before_min']} (tol 0.05)")
        if a.make_ref:   # replace the ref, but keep what it was and how far the new build is from it
            g.update(old_ref_E_before_min=ref["E_before_min"], old_ref_E_after_min=ref["E_after_min"],
                     old_ref_template=ref.get("template_platform", "not recorded (pre-2026-11-29)"),
                     dE_before_min_vs_old_ref=g.pop("dE_before_min"), dE_after_min_vs_old_ref=g.pop("dE_after_min"))
            # an energy shift is what a remake may change; a different system (counts, seed, rules) is not: keep the old ref
            g["fails"] = [f for f in g["fails"] if not f.startswith("E_before_min")]
            if not g["fails"]:
                shutil.copy(f"{d}/setup.json", f"{REF}/{name}_setup.json"); g["made_ref"] = True
    else:
        g["fails"].append(f"run_pair2d_rules exit {rc}, see {name}.log")
    g["pass"] = rc == 0 and not g["fails"]
    res["gates"][name] = g

res["all_pass"] = all(g["pass"] for g in res["gates"].values()) and not a.make_ref
outp = f"{OUT}/gates_{a.tag}_{platform.node()}.json" if not a.make_ref else f"{OUT}/make_ref_{platform.node()}.json"
json.dump(res, open(outp, "w"), indent=1)
print(json.dumps(res, indent=1)); print("written", outp)
ok_steps = all(g["pass"] for g in res["gates"].values())   # with --make-ref: every ref was made (d refuses a changed system)
sys.exit(0 if (res["all_pass"] or (a.make_ref and ok_steps)) else 1)
