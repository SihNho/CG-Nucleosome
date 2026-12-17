"""Flexible-core variant of the explicit-ion chromatin model (Lin & Zhang, eLife 2024).

Same force field as ../model/explicit_ion_model.py (which is imported and reused, not modified), except:
  * no rigid bodies: histone core and nucleosomal DNA move freely;
  * histone folds are held by structure-based (SMOG) terms that the rigid body used to make unnecessary:
      - periodic dihedrals (k1 = 2.5, k3 = 1.25 kJ/mol, OpenABC defaults) for core residues only,
      - Gaussian native contacts from the shadow map of the atomistic octamer, core-core pairs only,
        split into classes with separate, run-time adjustable scales (OpenMM global parameters):
          s_intra : contacts inside one subunit (H3-H4 tetramer, or one H2A-H2B dimer)
          s_dt    : dimer - tetramer interface
          s_dd    : dimer - dimer (H2A L1-L1)
      native pairs are excluded from all nonbonded terms (OpenABC/SMOG convention);
  * no histone-DNA attraction is added (protein-DNA stays Coulomb + WCA 5.7 A + ion terms);
  * DNA can be given as an atomistic pdb (x3dna template, as before) or as a CG pdb plus a CG template taken
    from a longer x3dna template that contains the sequence (lets this run on a machine without X3DNA).
Tails: OpenABC's definition (chromatin_helper_functions; H3 1-43, H4 1-24, H2A 1-20 and 116-128, H2B 1-35),
or the protein part of the authors' rigid group file when one is given.

Force groups as in explicit_ion_model, plus 3 = protein dihedrals, 4 = native contacts.
"""
import os, sys, math, itertools
import numpy as np, pandas as pd
import openmm as mm, openmm.app as app, openmm.unit as unit
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import explicit_ion_model as eim
import cg_platform
import base_steps as bsteps
from openabc.forcefields import SMOG3SPN2Model
from openabc.forcefields.parsers import DNA3SPN2Parser, SMOGParser
from openabc.utils.helper_functions import parse_pdb
from openabc.utils.chromatin_helper_functions import _histone_tail_atoms

NPH = 974                                  # CA beads per octamer
CHAIN_SUB = {"A": "T", "B": "T", "E": "T", "F": "T", "C": "D1", "D": "D1", "G": "D2", "H": "D2"}
GROUPS = {**eim.GROUPS, 3: "protein dihedrals", 4: "native contacts"}


def tail_mask(rigid_group_file=None):
    """Boolean array (974) True for tail residues of one octamer."""
    tail = np.zeros(NPH, bool)
    if rigid_group_file:
        for ln in open(rigid_group_file):
            s = ln.split()
            if s[:2] == ["group", "nucl1"]:
                core = np.array([int(v) - 1 for v in s[3:]]); core = core[core < NPH]
                tail[:] = True; tail[core] = False
                return tail
        raise ValueError(f"no 'group nucl1' line in {rigid_group_file}")
    tail[_histone_tail_atoms] = True
    return tail


def native_contact_force(pairs, group=4):
    """pairs: DataFrame a1, a2, epsilon_G, mu, sigma_G, alpha_G, cls (0 intra, 1 dimer-tetramer, 2 dimer-dimer)."""
    f = mm.CustomBondForce(
        "(-eps*s*G + alpha*(1-G)/r^12 - off)*step(rc-r);"
        "off = -eps*s*exp(-18) + alpha*(1-exp(-18))/rc^12; rc = mu + 6*sig;"
        "G = exp(-(r-mu)^2/(2*sig^2));"
        "s = s_intra*delta(cls) + s_dt*delta(cls-1) + s_dd*delta(cls-2)")
    for p, v in (("s_intra", 1.0), ("s_dt", 1.0), ("s_dd", 1.0)):
        f.addGlobalParameter(p, v)
    for p in ("eps", "mu", "sig", "alpha", "cls"):
        f.addPerBondParameter(p)
    for r in pairs.itertuples():
        f.addBond(int(r.a1), int(r.a2), [r.epsilon_G, r.mu, r.sigma_G, r.alpha_G, float(r.cls)])
    f.setUsesPeriodicBoundaryConditions(True); f.setForceGroup(group)
    return f


def dyad_bond_force(idx, dyads, xyz, half_bp=5, cutoff=1.2, k=100.0, group=21):
    """Optional springs between the DNA around each dyad and the H3/H4 core (not in the authors' model; default off).
    Pairs: sugar sites of bp dyad - half_bp .. dyad + half_bp and core CA of H3/H4 of the same octamer that are closer
    than cutoff (nm) in xyz (the built coordinates, nm, before minimisation). E = k/2 (r - r0)^2, r0 = built distance,
    k in kJ/mol/nm^2; never breaks. All other terms, including the nonbonded terms between these pairs, are unchanged.
    Returns the force and a DataFrame oct, bp, bp_from_dyad, strand, dna_site, ca, r0_nm."""
    f = mm.HarmonicBondForce(); rows = []
    for j, d in enumerate(dyads):
        tet = idx.oct_sub[j]["T"] if hasattr(idx, "oct_sub") else idx.sub["T"]
        for bp in range(d - half_bp, d + half_bp + 1):
            for strand, nuc in ((1, idx.s1[bp]), (2, idx.s2[idx.nbp - 1 - bp])):
                s = int(nuc[-2])                       # sites of a nucleotide: (P), S, base
                r = np.linalg.norm(xyz[tet] - xyz[s], axis=1)
                for c, r0 in zip(tet[r < cutoff], r[r < cutoff]):
                    f.addBond(s, int(c), float(r0), float(k)); rows.append((j, bp, bp - d, strand, s, int(c), float(r0)))
    f.setUsesPeriodicBoundaryConditions(True); f.setForceGroup(group)
    return f, pd.DataFrame(rows, columns=["oct", "bp", "bp_from_dyad", "strand", "dna_site", "ca", "r0_nm"])


def template_from_superset(target_atoms, template_pdb):
    """CG template coordinates for a WC-paired duplex (chains in order: strand 1, strand 2) whose strand-1 sequence
    occurs once in strand 1 of a longer x3dna-built CG template (e.g. an array's cg_dna_template.pdb).
    Returns a copy of target_atoms with x, y, z replaced by template coordinates (OpenABC input_temp)."""
    tem = parse_pdb(template_pdb)
    def strands(df):
        ch = list(dict.fromkeys(df["chainID"]))
        assert len(ch) == 2, ch
        out = []
        for c in ch:
            d = df[df["chainID"] == c]
            res = list(dict.fromkeys(d["resSeq"]))
            seq = "".join(d.drop_duplicates("resSeq")["resname"].str[-1])
            out.append((c, res, seq))
        return out
    (tc1, tr1, ts1), (tc2, tr2, ts2) = strands(target_atoms)
    (mc1, mr1, ms1), (mc2, mr2, ms2) = strands(tem)
    n, N = len(ts1), len(ms1)
    o = ms1.find(ts1)
    # x3dna rebuild geometry is local in sequence, so any occurrence gives the same template; take the first
    assert o >= 0, "target strand-1 sequence not found in the template"
    rmap = {}
    for k in range(n):
        rmap[(tc1, tr1[k])] = (mc1, mr1[o + k])
        rmap[(tc2, tr2[k])] = (mc2, mr2[N - o - n + k])
    tx = tem.set_index(["chainID", "resSeq", "name"])[["x", "y", "z"]]
    out = target_atoms.copy()
    xyz = []
    for r in target_atoms.itertuples():
        c, s = rmap[(r.chainID, r.resSeq)]
        xyz.append(tx.loc[(c, s, r.name)].to_numpy(float))
    out[["x", "y", "z"]] = np.array(xyz)
    return out


def dna_parser(spec, prefix, k, base_steps="openabc"):
    """spec: str (atomistic pdb, x3dna template) or dict(cg=<CG pdb>, template=<superset CG template pdb>)
    or dict(aa=<atomistic pdb>, template=<superset CG template pdb>).
    base_steps: base-step table (base_steps.py). For a str spec the x3dna template is built with it. A dict spec reads
    its template from a file, so the dict must say which table built that file: template_base_steps (default
    "openabc", true for every template made before 2026-11-30); a mismatch raises."""
    bsteps.check(base_steps)
    if isinstance(spec, str):
        cg_platform.force_template_platform()   # atomistic input goes through fix_pdb: CUDA single, explicit
        with bsteps.use(base_steps):
            return DNA3SPN2Parser.from_atomistic_pdb(spec, f"{prefix}_dna_{k}.pdb", temp_from_x3dna=True)
    tb = bsteps.check(spec.get("template_base_steps", "openabc"))
    if tb != base_steps:
        raise ValueError(f"base_steps={base_steps!r} but template {spec['template']} was built with {tb!r} "
                         "(set template_base_steps, or build a template with the requested table)")
    if "aa" in spec:
        # No fallback without pdbfixer: coarse-graining the raw pdb equals the CPU-built state, not the CUDA standard.
        import pdbfixer  # noqa: F401  (OpenABC's fix_pdb needs it; ImportError is deliberate)
        cg_platform.force_template_platform()
        d = DNA3SPN2Parser.from_atomistic_pdb(spec["aa"], f"{prefix}_dna_{k}.pdb", default_parse=False)
    else:
        d = DNA3SPN2Parser(); d.atoms = parse_pdb(spec["cg"])
    d.parse_config_file()
    d.atoms.index = list(range(len(d.atoms)))
    d.parse_mol(temp_from_x3dna=False, input_temp=template_from_superset(d.atoms, spec["template"]))
    return d


def build_flex_system(prot_pdbs, dna_specs, pair_coeff, ion_types, box_nm, rigid_group_file=None,
                      native_scales=(1.0, 1.0, 1.0), p_dna_wca=True, pme=(3.5, 0.877483, 128), prefix="cg",
                      dna_rules="openabc", base_steps="openabc"):
    """box_nm: float (cube) or (a, b, c) orthorhombic. pme grid: int (scaled by edge length) or (nx, ny, nz).
    dna_rules: "openabc" (default) or "lammps" (eim.apply_lammps_dna_rules; no rigid groups in the flex model).
    base_steps: "openabc" (default) or "authors", the DNA template's base-step table (see dna_parser).
    Returns model, system, info (as explicit_ion_model.build_system, plus native pairs and tail mask)."""
    assert dna_rules in ("openabc", "lammps"), dna_rules
    bsteps.check(base_steps)
    box = np.array([box_nm] * 3 if np.isscalar(box_nm) else box_nm, float)
    model = SMOG3SPN2Model()
    tail = tail_mask(rigid_group_file)
    nat, dih = [], []
    for k, p in enumerate(prot_pdbs):
        h = SMOGParser.from_atomistic_pdb(p, f"{prefix}_histone_{k}.pdb", default_parse=False)
        h.atoms["mass"] = 0.0; h.atoms["charge"] = 0.0          # float dtype (pandas >= 3 keeps str otherwise)
        h.parse_mol(get_native_pairs=True)
        assert len(h.atoms) == NPH, len(h.atoms)
        ch = h.atoms["chainID"].to_numpy()
        d = h.protein_dihedrals
        keep = ~tail[d[["a1", "a2", "a3", "a4"]].to_numpy(int)].any(1)
        h.protein_dihedrals = d[keep].reset_index(drop=True)
        npairs = h.native_pairs
        a = npairs[["a1", "a2"]].to_numpy(int)
        keep = ~tail[a].any(1)
        npairs = npairs[keep].reset_index(drop=True); a = a[keep]
        s1 = np.array([CHAIN_SUB[c] for c in ch[a[:, 0]]]); s2 = np.array([CHAIN_SUB[c] for c in ch[a[:, 1]]])
        npairs["cls"] = np.where(s1 == s2, 0, np.where((s1 == "T") | (s2 == "T"), 1, 2))
        h.native_pairs = npairs
        h.parse_exclusions()                      # 1-2, 1-3, 1-4 (kept dihedrals) and kept native pairs
        model.append_mol(h)                       # offsets a1..a4 of dihedrals and native pairs
    for k, s in enumerate(dna_specs):
        model.append_mol(dna_parser(s, prefix, k, base_steps))
    model.atoms_to_pdb(f"{prefix}_macro.pdb")
    top = app.PDBFile(f"{prefix}_macro.pdb").getTopology()
    model.create_system(top, box_a=box[0], box_b=box[1], box_c=box[2])
    system = model.system
    nmac = system.getNumParticles()
    model.add_protein_bonds(force_group=1)
    model.add_protein_angles(force_group=2)
    if prot_pdbs:
        model.add_protein_dihedrals(force_group=3)
        system.addForce(native_contact_force(model.native_pairs, 4))
    model.add_dna_bonds(force_group=5)
    model.add_dna_angles(force_group=6)
    model.add_dna_stackings(force_group=7)
    model.add_dna_dihedrals(force_group=8)
    model.add_dna_base_pairs(force_group=9)
    model.add_dna_cross_stackings(force_group=10)
    n_rule_excl = eim.apply_lammps_dna_rules(model, system, rigid_groups=()) if dna_rules == "lammps" else None
    model.parse_all_exclusions()
    for f in system.getForces():
        if isinstance(f, mm.CustomBondForce) and f.getForceGroup() == 4:
            for nm, v in zip(("s_intra", "s_dt", "s_dd"), native_scales):
                for i in range(f.getNumGlobalParameters()):
                    if f.getGlobalParameterName(i) == nm:
                        f.setGlobalParameterDefaultValue(i, v)
    bonds = []
    for f in system.getForces():
        if isinstance(f, (mm.HarmonicBondForce, mm.CustomBondForce)) and f.getForceGroup() != 4:
            bonds += [tuple(f.getBondParameters(i)[:2]) for i in range(f.getNumBonds())]
    excl = set((int(min(a, b)), int(max(a, b))) for a, b in zip(model.exclusions["a1"], model.exclusions["a2"]))
    n_oabc = len(excl)
    sp = eim.special_pairs(bonds, nmac)
    excl |= sp
    model.exclusions = pd.DataFrame(sorted(excl), columns=["a1", "a2"])
    # ---- from here on identical to explicit_ion_model.build_system ----
    model.add_all_vdwl(cutoff_PD=2 ** (1 / 6) * 0.57 * unit.nanometer, force_group=11)
    vd = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)][-1]
    maps = {}
    for i in range(vd.getNumTabulatedFunctions()):
        nx, ny, v = vd.getTabulatedFunction(i).getFunctionParameters()
        m = np.array(v).reshape(nx, ny, order="F")
        big = np.zeros((nx + 1, ny + 1)); big[:nx, :ny] = m
        maps[vd.getTabulatedFunctionName(i)] = (i, big)
    nto = maps["epsilon_map"][1].shape[0] - 1
    atoms = model.atoms.reset_index(drop=True)
    p_idx = int(vd.getParticleParameters(int(atoms.index[atoms["name"] == "P"][0]))[0])
    coef = eim.read_pair_coeff(pair_coeff)
    ljpp = coef["lj/cut"][(1, 1)]
    for name, val in (("epsilon_map", ljpp[0] * eim.KCAL), ("sigma_map", ljpp[1] / 10), ("cutoff_map", 1.2)):
        maps[name][1][p_idx, p_idx] = val
    maps["sigma_map"][1][nto, :] = maps["sigma_map"][1][:, nto] = 0.1
    maps["cutoff_map"][1][nto, :] = maps["cutoff_map"][1][:, nto] = 0.1
    for name, (i, big) in maps.items():
        vd.getTabulatedFunction(i).setFunctionParameters(big.shape[0], big.shape[1], big.flatten(order="F").tolist())
    vd.setCutoffDistance(float(maps["cutoff_map"][1].max()))
    ltype = np.zeros(nmac + len(ion_types), dtype=int)
    q = np.zeros(nmac + len(ion_types))
    for i, row in atoms.iterrows():
        if row["name"] == "CA":
            ltype[i] = eim.AA_TYPE[row["resname"]]; q[i] = eim.AA_Q.get(row["resname"], 0.0)
        else:
            ltype[i] = eim.DNA_TYPE[row["name"]]; q[i] = -1.0 if row["name"] == "P" else 0.0
    for k, t in enumerate(ion_types):
        system.addParticle(eim.ION_MASS[int(t)])
        vd.addParticle([nto])
        ltype[nmac + k] = int(t); q[nmac + k] = eim.ION_Q[int(t)]
    n = system.getNumParticles()

    def custom(expr, cutoff_nm, params, group):
        f = mm.CustomNonbondedForce(expr)
        f.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        f.setCutoffDistance(cutoff_nm)
        for p in params:
            f.addPerParticleParameter(p)
        for a, b in excl:
            f.addExclusion(a, b)
        f.setForceGroup(group)
        return f

    ionlj = {k: (v + [12.0])[:3] for k, v in coef["lj/cut"].items() if k[1] >= 35}
    if p_dna_wca:
        ionlj.update({k: v for k, v in coef["lj/cut"].items() if k[0] == 1 and 2 <= k[1] <= 14})
    f = custom("on*step(rc-r)*4*eps*((sig/r)^12-(sig/r)^6-((sig/rc)^12-(sig/rc)^6));"
               "on=fon(t1,t2); eps=feps(t1,t2); sig=fsig(t1,t2); rc=frc(t1,t2)", 1.2, ("t",), 12)
    f.addTabulatedFunction("fon", eim._flag(ionlj)); f.addTabulatedFunction("feps", eim._tab(ionlj, 0, scale=eim.KCAL))
    f.addTabulatedFunction("fsig", eim._tab(ionlj, 1, 1.0, 0.1)); f.addTabulatedFunction("frc", eim._tab(ionlj, 2, 1.0, 0.1))
    for i in range(n):
        f.addParticle([ltype[i] - 1])
    system.addForce(f)
    cd = coef["coul/diel"]; A = eim.QQR2E * eim.KCAL / 10.0; DIEL = eim.DIEL
    f = custom(f"on*{A}*q1*q2*((1/(a+b*tanh((r-rme)/se))-1/{DIEL})/r-(1/(a+b*tanh((rc-rme)/se))-1/{DIEL})/rc);"
               f"a={(5.2 + DIEL) / 2}; b={(DIEL - 5.2) / 2}; rc=1.2; on=fon(t1,t2); rme=frme(t1,t2); se=fse(t1,t2)",
               1.2, ("t", "q"), 13)
    f.addTabulatedFunction("fon", eim._flag(cd)); f.addTabulatedFunction("frme", eim._tab(cd, 1, scale=0.1))
    f.addTabulatedFunction("fse", eim._tab(cd, 2, 1.0, 0.1))
    for i in range(n):
        f.addParticle([ltype[i] - 1, q[i]])
    system.addForce(f)
    for name, grp in (("gauss/cut 1", 14), ("gauss/cut 2", 15)):
        g = coef[name]
        f = custom("on*p*(exp(-0.5*((r-rm)/s)^2)-exp(-0.5*((rc-rm)/s)^2));"
                   "p=H/(2.5066282746310002*s); rc=1.2; on=fon(t1,t2); H=fH(t1,t2); rm=frm(t1,t2); s=fs(t1,t2)",
                   1.2, ("t",), grp)
        f.addTabulatedFunction("fon", eim._flag(g)); f.addTabulatedFunction("fH", eim._tab(g, 0, scale=eim.KCAL * 0.1))
        f.addTabulatedFunction("frm", eim._tab(g, 1, scale=0.1)); f.addTabulatedFunction("fs", eim._tab(g, 2, 1.0, 0.1))
        for i in range(n):
            f.addParticle([ltype[i] - 1])
        system.addForce(f)
    fc = mm.NonbondedForce()
    fc.setNonbondedMethod(mm.NonbondedForce.PME)
    grid = pme[2] if not np.isscalar(pme[2]) else [int(math.ceil(pme[2] * b / 60.0 / 8) * 8) for b in box]
    fc.setCutoffDistance(pme[0]); fc.setPMEParameters(pme[1], *grid)
    fc.setUseDispersionCorrection(False)
    for i in range(n):
        fc.addParticle(q[i] / math.sqrt(DIEL), 1.0, 0.0)
    for a, b in excl:
        fc.addException(a, b, 0.0, 1.0, 0.0)
    fc.setForceGroup(16)
    system.addForce(fc)
    have = set(tuple(sorted(vd.getExclusionParticles(i))) for i in range(vd.getNumExclusions()))
    assert have == excl, (len(have), len(excl))
    npairs = model.native_pairs if hasattr(model, "native_pairs") else pd.DataFrame()
    info = dict(n_macro=nmac, n=n, ltype=ltype, q=q, excl=excl, n_excl_openabc=n_oabc, n_special=len(sp), atoms=atoms,
                native_pairs=npairs, tail=tail, n_prot=len(prot_pdbs), box=box, pme_grid=list(grid),
                dna_rules=dna_rules, n_rule_excl=n_rule_excl, **bsteps.source(base_steps))
    return model, system, info


def set_native_scales(ctx, s_intra=None, s_dt=None, s_dd=None):
    for k, v in (("s_intra", s_intra), ("s_dt", s_dt), ("s_dd", s_dd)):
        if v is not None:
            ctx.setParameter(k, v)


def energies(ctx):
    return {g: ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            for g in GROUPS}


def macro_charge(prot_pdbs, dna_pdbs, cg_dna=False):
    """Net charge of the CG macromolecule: +1 ARG/LYS, -1 ASP/GLU (CA beads), -1 per DNA phosphate site."""
    q = 0.0
    for p in prot_pdbs:
        for l in open(p):
            if l.startswith("ATOM") and l[12:16].strip() == "CA":
                q += eim.AA_Q.get(l[17:20].strip(), 0.0)
    for p in dna_pdbs:
        q -= sum(1 for l in open(p) if l.startswith("ATOM") and l[12:16].strip() == "P")
    return q


def ion_numbers(box_nm, na_mM, mg_mM, q_macro, cl_mM=None):
    """Ion counts for the given concentrations in the box volume; Cl- (or Na+) adjusted for neutrality."""
    vol = float(np.prod(np.array([box_nm] * 3 if np.isscalar(box_nm) else box_nm)))   # nm^3
    c2n = 0.6022 * vol * 1e-3                       # number per mM
    nNa, nMg = int(round(na_mM * c2n)), int(round(mg_mM * c2n))
    nCl = int(round(nNa + 2 * nMg + q_macro))
    if nCl < 0:
        nNa -= nCl; nCl = 0
    return nNa, nMg, nCl
