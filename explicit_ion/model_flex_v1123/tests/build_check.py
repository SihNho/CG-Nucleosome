"""Cross-machine build check: build the same flex-model systems as pull_mono.py and dump a fingerprint.

  python build_check.py --template <cg_dna_template.pdb> --array <array/n12_l20_tw34.3> --pair-coeff <pairCoeff> --out <json>

No MD and no GPU: per-force-group energies are computed on the Reference platform (double precision) at the starting
positions (orientation and ion placement as pull_mono.py, seed 1, no minimisation). Two machines that give the same
particle numbers, masses, charges, exclusions, system-XML hash and energies are building the same simulation.
Systems: bare 150 bp DNA (template bp 100-249, as stage A) and the 187 bp mononucleosome (k 5, OpenABC tails),
both in a small box so the Reference platform stays fast.
"""
import os, sys, json, hashlib, argparse, tempfile, platform
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, openmm as mm, openmm.unit as unit
import flex_model as fm, inputs, nucl_geom as ng

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True); ap.add_argument("--array", required=True)
ap.add_argument("--pair-coeff", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dna-rules", default="openabc", choices=("openabc", "lammps"))
ap.add_argument("--base-steps", default="openabc", choices=("openabc", "authors"))
ap.add_argument("--template-base-steps", default="openabc", choices=("openabc", "authors"))
a = ap.parse_args()
tmpl, arr, pc, outp = (os.path.abspath(p) for p in (a.template, a.array, a.pair_coeff, a.out))
work = tempfile.mkdtemp(prefix="build_check_"); os.chdir(work)


def fingerprint(name, prots, spec, cg_pdbs, box):
    qm = fm.macro_charge(prots, cg_pdbs)
    nNa, nMg, nCl = fm.ion_numbers(box, 150.0, 2.0, qm)
    ion_types = np.array([35] * nNa + [36] * nMg + [37] * nCl)
    model, system, info = fm.build_flex_system(prots, [spec], pc, ion_types, box, prefix=f"cg_{name}",
                                                dna_rules=a.dna_rules, base_steps=a.base_steps)
    idx = ng.NuclIndex(info["atoms"], info["tail"])
    macro = inputs.orient_along_z(model.atoms[["x", "y", "z"]].to_numpy(float) / 10.0, idx.end1, idx.end2,
                                  np.array([box[0] / 2, box[1] / 2, 0.0]))
    macro[:, 2] += 3.0 - macro[:, 2].min()
    xyz = np.vstack([macro, inputs.place_ions(macro, ion_types, box, 1)])
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(xyz)
    groups = sorted({f.getForceGroup() for f in system.getForces()})
    eg = {str(g): ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
          for g in groups}
    xml = mm.XmlSerializer.serialize(system).encode()
    mass = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    return dict(particles=system.getNumParticles(), n_macro=info["n_macro"], Na=nNa, Mg=nMg, Cl=nCl,
                q_macro=float(qm), mass_sum=float(np.sum(mass)), charge_sum=float(info["q"].sum()),
                n_excl=len(info["excl"]), n_excl_openabc=info["n_excl_openabc"], n_special=info["n_special"],
                n_native=len(info["native_pairs"]), n_tail=int(info["tail"].sum()), n_forces=system.getNumForces(),
                system_xml_sha=hashlib.sha256(xml).hexdigest()[:16],
                positions_sha=hashlib.sha256(np.round(xyz, 6).tobytes()).hexdigest()[:16],
                E_group_kcal=eg, E_total_kcal=float(sum(eg.values())))


res = dict(host=platform.node(), python=platform.python_version(), openmm=mm.__version__,
           dna_rules=a.dna_rules, base_steps=a.base_steps, numpy=np.__version__, pandas=__import__("pandas").__version__)
inputs.bare_dna_cg(tmpl, 150, "bare_dna_cg.pdb", start=100)
res["bare150"] = fingerprint("bare", [], dict(cg="bare_dna_cg.pdb", template=tmpl, template_base_steps=a.template_base_steps), ["bare_dna_cg.pdb"],
                             np.array([30.0, 30.0, 70.0]))
prot, nbp = inputs.mono_from_array(arr, 5, 20, 167, "mono_dna.pdb")
res["mono187"] = fingerprint("mono", [prot], dict(aa="mono_dna.pdb", template=tmpl, template_base_steps=a.template_base_steps), ["mono_dna.pdb"],
                             np.array([30.0, 30.0, 40.0]))
res["template_platform"] = fm.cg_platform.template_platform_info()   # which DNA template state (cg_platform.py)
json.dump(res, open(outp, "w"), indent=1)
print(json.dumps(res, indent=1))
