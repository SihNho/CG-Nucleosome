"""Explicit-ion chromatin model (Lin & Zhang, eLife 2024) assembled in OpenMM on top of OpenABC's SMOG + 3SPN.2C.

build_system() returns an OpenMM System containing
  * OpenABC bonded terms for histones (bonds, angles) and DNA (bonds, angles, stacking, dihedrals),
    3SPN.2C base pairing and cross stacking
  * OpenABC contact force (MJ protein-protein, DNA-DNA excluded volume) with
      - protein-DNA reduced to WCA (cutoff 2^(1/6)*5.7 A), as in the authors' "nopdnalj" input
      - P-P replaced by LJ (0.18379 kcal/mol, 6.86 A, cutoff 12 A)
  * ion terms read from the authors' pair-coefficient file: ion LJ/WCA, coul/diel correction,
    two Gaussian hydration terms, and PME Coulomb with dielectric 78 (charges scaled by 1/sqrt(78))
No Debye-Hueckel term is added.
Force groups: 1 protein bonds, 2 protein angles, 5 DNA bonds, 6 DNA angles, 7 stacking, 8 DNA dihedrals,
9 base pairs, 10 cross stacking, 11 contacts (OpenABC table), 12 ion LJ/WCA, 13 coul/diel, 14 gauss 1,
15 gauss 2, 16 Coulomb (PME).
"""
import math, itertools, collections
import numpy as np, pandas as pd
import openmm as mm, openmm.app as app, openmm.unit as unit
from openabc.forcefields import SMOG3SPN2Model
from openabc.forcefields.parsers import DNA3SPN2Parser, SMOGParser
import cg_platform
import base_steps as bsteps

KCAL = 4.184
QQR2E = 332.06371            # kcal*A/mol
DIEL = 78.0
AA_TYPE = {a: 15 + i for i, a in enumerate(
    ["ALA", "ARG", "ASN", "ASP", "CYS", "GLU", "GLN", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
     "SER", "THR", "TRP", "TYR", "VAL"])}
DNA_TYPE = {"P": 1, "S": 2, "A": 3, "T": 4, "G": 5, "C": 6}
ION_TYPE = {"NA": 35, "MG": 36, "CL": 37}
ION_Q = {35: 1.0, 36: 2.0, 37: -1.0}
ION_MASS = {35: 22.9898, 36: 24.3050, 37: 35.4530}
AA_Q = {"ARG": 1.0, "LYS": 1.0, "ASP": -1.0, "GLU": -1.0}
NT = 37


def read_pair_coeff(path):
    def expand(tok):
        if "*" in tok:
            a, b = tok.split("*")
            return range(int(a or 1), int(b or NT) + 1)
        return [int(tok)]
    coef = {k: {} for k in ("lj/cut", "coul/long", "coul/diel", "gauss/cut 1", "gauss/cut 2", "3spn2")}
    for ln in open(path):
        s = ln.split("#")[0].replace("${myDielectric}", "78").split()
        if not s or s[0] != "pair_coeff":
            continue
        style, args = s[3], s[4:]
        if style == "gauss/cut":
            style, args = f"gauss/cut {args[0]}", args[1:]
        for i in expand(s[1]):
            for j in expand(s[2]):
                key = (min(i, j), max(i, j))
                if style == "none":
                    for d in coef.values():
                        d.pop(key, None)
                else:
                    coef[style][key] = [float(a) for a in args]
    return coef


def _tab(d, idx, default=0.0, scale=1.0):
    m = np.full((NT, NT), default)
    for (i, j), a in d.items():
        m[i - 1, j - 1] = m[j - 1, i - 1] = a[idx] * scale
    return mm.Discrete2DFunction(NT, NT, m.flatten(order="F").tolist())


def _flag(d):
    return _tab({k: [1.0] for k in d}, 0)


def special_pairs(bonds, n):
    nb = collections.defaultdict(set)
    for a, b in bonds:
        nb[a].add(b); nb[b].add(a)
    out = set()
    for a in list(nb):
        l1 = set(nb[a]); l2 = set().union(*[nb[b] for b in l1]) if l1 else set()
        l3 = set().union(*[nb[b] for b in l2]) if l2 else set()
        for b in (l1 | l2 | l3) - {a}:
            out.add((min(a, b), max(a, b)))
    return out


def apply_lammps_dna_rules(model, system, rigid_groups=(), bp_group=9, cstk_group=10):
    """Change OpenABC's base-pair and cross-stacking forces (in place) to the rules of the authors' pair_3spn2.cpp.

    1. Cross stacking is evaluated once per complementary pair, from the base with the lower particle index
       (LAMMPS: b = lower atom id; b - base before d, d - base after b; both gated by the b-d pair). OpenABC evaluates
       every pair from both sides with half weight. Done with a factor 2*step(index(acceptor) - index(donor)).
    2. Two bases on the same strand interact only if they are more than 3 residues apart (LAMMPS: |id difference| > 10
       inside one molecule). OpenABC excludes only |residue difference| <= 2. Applied to base pairing and cross stacking.
    Bases on different strands always interact (as LAMMPS for different molecule ids).
    3. A complementary pair whose two bases belong to the same rigid group is not evaluated at all: the authors'
       production input removes such pairs from the neighbour list (neigh_modify exclude group), and with them the
       cross stacking that hangs on the pair, including its part acting on bases outside the rigid group (the
       base-pair step at one edge of each rigid DNA segment).
    Checked against LAMMPS forces: port_check/cstk_cause.py, rules_check.py, m2_compare.py, rigid_excl_check.py.

    Rules 2 and 3 are a factor (0 or 1) in the energy expression, built from per-donor / per-acceptor strand, residue and
    rigid-group numbers, not exclusions: the CUDA platform allows at most four exclusions per donor (2026-11-18).
    Returns, per force group, the number of donor-acceptor combinations switched off by rules 2 and 3 that OpenABC had
    not excluded."""
    rg_of = {}
    for k, g in enumerate(rigid_groups):
        for i in g:
            rg_of[int(i)] = k + 1                   # 0 = not in a rigid group
    atoms = model.atoms.reset_index(drop=True)
    strand = (atoms["chainID"] != atoms["chainID"].shift()).cumsum().to_numpy()
    res = atoms["resSeq"].to_numpy()
    assert system.getNumParticles() < 2 ** 24      # particle index must be exact as a single-precision parameter
    mask = "rulemask=(1-delta(rsa-rsd)*step(3.5-abs(rra-rrd)))*(1-delta(rga-rgd)*step(rga-0.5));"
    added = {bp_group: 0, cstk_group: 0}
    for f in system.getForces():
        if not isinstance(f, mm.CustomHbondForce) or f.getForceGroup() not in added:
            continue
        don = [f.getDonorParameters(i) for i in range(f.getNumDonors())]
        acc = [f.getAcceptorParameters(i) for i in range(f.getNumAcceptors())]
        e = f.getEnergyFunction()
        if f.getForceGroup() == cstk_group:
            assert e.count("energy=fdt3*") == 1, e
            e = e.replace("energy=fdt3*", "energy=2*step(idxa-idxd)*fdt3*")
            f.addPerDonorParameter("idxd"); f.addPerAcceptorParameter("idxa")
        assert e.count("energy;") == 1 and e.count("energy=") == 1, e
        e = e.replace("energy;", "rulemask*energy0;").replace("energy=", "energy0=").rstrip()
        f.setEnergyFunction(e + ("" if e.endswith(";") else ";") + mask)
        for nm_ in ("rsd", "rrd", "rgd"):
            f.addPerDonorParameter(nm_)
        for nm_ in ("rsa", "rra", "rga"):
            f.addPerAcceptorParameter(nm_)
        idx = [float(d[0]) for d in don] if f.getForceGroup() == cstk_group else None
        for i, (d1, d2, d3, p) in enumerate(don):
            extra = ([float(d1)] if idx is not None else []) + [float(strand[d1]), float(res[d1]), float(rg_of.get(d1, 0))]
            f.setDonorParameters(i, d1, d2, d3, list(p) + extra)
        for i, (a1, a2, a3, p) in enumerate(acc):
            extra = ([float(a1)] if idx is not None else []) + [float(strand[a1]), float(res[a1]), float(rg_of.get(a1, 0))]
            f.setAcceptorParameters(i, a1, a2, a3, list(p) + extra)
        have = {tuple(f.getExclusionParticles(i)) for i in range(f.getNumExclusions())}
        off = set()
        by_res = collections.defaultdict(list); acc_rg = collections.defaultdict(list)
        for j, a in enumerate(acc):
            by_res[(strand[a[0]], res[a[0]])].append(j)
            if a[0] in rg_of:
                acc_rg[rg_of[a[0]]].append(j)
        for i, d in enumerate(don):
            for dr in range(-3, 4):
                off.update((i, j) for j in by_res.get((strand[d[0]], res[d[0]] + dr), ()))
            off.update((i, j) for j in acc_rg.get(rg_of.get(d[0], -1), ()))
        added[f.getForceGroup()] += len(off - have)
    return added


def build_system(prot_pdbs, dna_pdb, pair_coeff, ion_types, box_nm, rigid_groups=(), p_dna_wca=True,
                 pme=(3.5, 0.877483, 128), workdir_prefix="cg", dna_rules="openabc", base_steps="openabc"):
    """prot_pdbs: list of atomistic histone-octamer pdbs; dna_pdb: atomistic DNA pdb;
    ion_types: sequence of LAMMPS type numbers (35 Na+, 36 Mg2+, 37 Cl-), one per ion, appended after the macromolecule;
    rigid_groups: iterable of index arrays; pairs inside one group are excluded from all nonbonded terms;
    pme: (real-space cutoff nm, alpha 1/nm, grid points per edge);
    dna_rules: "openabc" (default; what every run up to 2026-11-18 used) or "lammps" (base pairing and cross stacking
    follow the authors' pair_3spn2.cpp, see apply_lammps_dna_rules).
    base_steps: "openabc" (default) or "authors": base-step table for the x3dna DNA template (base_steps.py).
    Needs a visible GPU even when the system is later evaluated on CPU/Reference (port_check, validate_full): the DNA
    template is built on CUDA single, the CUDA template standard (cg_platform.py)."""
    assert dna_rules in ("openabc", "lammps"), dna_rules
    bsteps.check(base_steps)
    cg_platform.force_template_platform()   # DNA templates: CUDA single, explicit (see cg_platform.py)
    model = SMOG3SPN2Model()
    for k, p in enumerate(prot_pdbs):
        h = SMOGParser.from_atomistic_pdb(p, f"{workdir_prefix}_histone_{k}.pdb", default_parse=False)
        h.parse_mol(get_native_pairs=False)
        model.append_mol(h)
    for k, p in enumerate([dna_pdb] if isinstance(dna_pdb, str) else dna_pdb):   # one duplex per pdb
        with bsteps.use(base_steps):
            dna = DNA3SPN2Parser.from_atomistic_pdb(p, f"{workdir_prefix}_dna_{k}.pdb", temp_from_x3dna=True)
        model.append_mol(dna)
    model.atoms_to_pdb(f"{workdir_prefix}_macro.pdb")
    top = app.PDBFile(f"{workdir_prefix}_macro.pdb").getTopology()
    model.create_system(top, box_a=box_nm, box_b=box_nm, box_c=box_nm)
    system = model.system
    nmac = system.getNumParticles()
    model.add_protein_bonds(force_group=1)
    model.add_protein_angles(force_group=2)
    model.add_dna_bonds(force_group=5)
    model.add_dna_angles(force_group=6)
    model.add_dna_stackings(force_group=7)
    model.add_dna_dihedrals(force_group=8)
    model.add_dna_base_pairs(force_group=9)
    model.add_dna_cross_stackings(force_group=10)
    n_rule_excl = apply_lammps_dna_rules(model, system, rigid_groups) if dna_rules == "lammps" else None
    model.parse_all_exclusions()
    # exclusions: OpenABC's set, plus LAMMPS-style 1-2/1-3/1-4 from the bond topology, plus rigid-body internal pairs
    bonds = []
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            bonds += [tuple(f.getBondParameters(i)[:2]) for i in range(f.getNumBonds())]
        elif isinstance(f, mm.CustomBondForce):
            bonds += [tuple(f.getBondParameters(i)[:2]) for i in range(f.getNumBonds())]
    excl = set((int(min(a, b)), int(max(a, b))) for a, b in zip(model.exclusions["a1"], model.exclusions["a2"]))
    n_oabc = len(excl)
    sp = special_pairs(bonds, nmac)
    excl |= sp
    for g in rigid_groups:
        g = sorted(int(i) for i in g)
        excl |= set(itertools.combinations(g, 2))
    model.exclusions = pd.DataFrame(sorted(excl), columns=["a1", "a2"])
    model.add_all_vdwl(cutoff_PD=2 ** (1 / 6) * 0.57 * unit.nanometer, force_group=11)
    vd = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)][-1]
    # --- edit the OpenABC contact tables: extra silent type for ions, P-P -> LJ of the explicit-ion model ---
    maps = {}
    for i in range(vd.getNumTabulatedFunctions()):
        nx, ny, v = vd.getTabulatedFunction(i).getFunctionParameters()
        m = np.array(v).reshape(nx, ny, order="F")
        big = np.zeros((nx + 1, ny + 1)); big[:nx, :ny] = m
        maps[vd.getTabulatedFunctionName(i)] = (i, big)
    nto = maps["epsilon_map"][1].shape[0] - 1          # index of the silent ion type
    atoms = model.atoms.reset_index(drop=True)
    p_idx = int(vd.getParticleParameters(int(atoms.index[atoms["name"] == "P"][0]))[0])
    ljpp = read_pair_coeff(pair_coeff)["lj/cut"][(1, 1)]
    for name, val in (("epsilon_map", ljpp[0] * KCAL), ("sigma_map", ljpp[1] / 10), ("cutoff_map", 1.2)):
        maps[name][1][p_idx, p_idx] = val
    maps["sigma_map"][1][nto, :] = maps["sigma_map"][1][:, nto] = 0.1
    maps["cutoff_map"][1][nto, :] = maps["cutoff_map"][1][:, nto] = 0.1
    for name, (i, big) in maps.items():
        vd.getTabulatedFunction(i).setFunctionParameters(big.shape[0], big.shape[1], big.flatten(order="F").tolist())
    vd.setCutoffDistance(float(maps["cutoff_map"][1].max()))
    # --- particles ---
    ltype = np.zeros(nmac + len(ion_types), dtype=int)
    q = np.zeros(nmac + len(ion_types))
    for i, row in atoms.iterrows():
        if row["name"] == "CA":
            ltype[i] = AA_TYPE[row["resname"]]; q[i] = AA_Q.get(row["resname"], 0.0)
        else:
            ltype[i] = DNA_TYPE[row["name"]]; q[i] = -1.0 if row["name"] == "P" else 0.0
    for k, t in enumerate(ion_types):
        system.addParticle(ION_MASS[int(t)])
        vd.addParticle([nto])
        ltype[nmac + k] = int(t); q[nmac + k] = ION_Q[int(t)]
    n = system.getNumParticles()
    coef = read_pair_coeff(pair_coeff)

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

    # ion LJ / WCA (every lj/cut pair with an ion) and, optionally, the authors' extra P - DNA-site WCA
    ionlj = {k: (v + [12.0])[:3] for k, v in coef["lj/cut"].items() if k[1] >= 35}
    if p_dna_wca:
        ionlj.update({k: v for k, v in coef["lj/cut"].items() if k[0] == 1 and 2 <= k[1] <= 14})
    f = custom("on*step(rc-r)*4*eps*((sig/r)^12-(sig/r)^6-((sig/rc)^12-(sig/rc)^6));"
               "on=fon(t1,t2); eps=feps(t1,t2); sig=fsig(t1,t2); rc=frc(t1,t2)", 1.2, ("t",), 12)
    f.addTabulatedFunction("fon", _flag(ionlj)); f.addTabulatedFunction("feps", _tab(ionlj, 0, scale=KCAL))
    f.addTabulatedFunction("fsig", _tab(ionlj, 1, 1.0, 0.1)); f.addTabulatedFunction("frc", _tab(ionlj, 2, 1.0, 0.1))
    for i in range(n):
        f.addParticle([ltype[i] - 1])
    system.addForce(f)
    # coul/diel correction, shifted to zero at 12 A with the true charge product
    cd = coef["coul/diel"]; A = QQR2E * KCAL / 10.0
    f = custom(f"on*{A}*q1*q2*((1/(a+b*tanh((r-rme)/se))-1/{DIEL})/r-(1/(a+b*tanh((rc-rme)/se))-1/{DIEL})/rc);"
               f"a={(5.2 + DIEL) / 2}; b={(DIEL - 5.2) / 2}; rc=1.2; on=fon(t1,t2); rme=frme(t1,t2); se=fse(t1,t2)",
               1.2, ("t", "q"), 13)
    f.addTabulatedFunction("fon", _flag(cd)); f.addTabulatedFunction("frme", _tab(cd, 1, scale=0.1))
    f.addTabulatedFunction("fse", _tab(cd, 2, 1.0, 0.1))
    for i in range(n):
        f.addParticle([ltype[i] - 1, q[i]])
    system.addForce(f)
    for name, grp in (("gauss/cut 1", 14), ("gauss/cut 2", 15)):
        g = coef[name]
        f = custom("on*p*(exp(-0.5*((r-rm)/s)^2)-exp(-0.5*((rc-rm)/s)^2));"
                   "p=H/(2.5066282746310002*s); rc=1.2; on=fon(t1,t2); H=fH(t1,t2); rm=frm(t1,t2); s=fs(t1,t2)",
                   1.2, ("t",), grp)
        f.addTabulatedFunction("fon", _flag(g)); f.addTabulatedFunction("fH", _tab(g, 0, scale=KCAL * 0.1))
        f.addTabulatedFunction("frm", _tab(g, 1, scale=0.1)); f.addTabulatedFunction("fs", _tab(g, 2, 1.0, 0.1))
        for i in range(n):
            f.addParticle([ltype[i] - 1])
        system.addForce(f)
    fc = mm.NonbondedForce()
    fc.setNonbondedMethod(mm.NonbondedForce.PME)
    fc.setCutoffDistance(pme[0]); fc.setPMEParameters(pme[1], pme[2], pme[2], pme[2])
    fc.setUseDispersionCorrection(False)
    for i in range(n):
        fc.addParticle(q[i] / math.sqrt(DIEL), 1.0, 0.0)
    for a, b in excl:
        fc.addException(a, b, 0.0, 1.0, 0.0)
    fc.setForceGroup(16)
    system.addForce(fc)
    # every cutoff-based force must use the same exclusion list: add the new pairs to the OpenABC contact force
    have = set(tuple(sorted(vd.getExclusionParticles(i))) for i in range(vd.getNumExclusions()))
    assert have == excl, (len(have), len(excl))
    info = dict(n_macro=nmac, n=n, ltype=ltype, q=q, excl=excl, n_excl_openabc=n_oabc, n_special=len(sp), atoms=atoms,
                dna_rules=dna_rules, n_rule_excl=n_rule_excl, **bsteps.source(base_steps))
    return model, system, info


GROUPS = {1: "protein bonds", 2: "protein angles", 5: "DNA bonds", 6: "DNA angles", 7: "DNA stacking",
          8: "DNA dihedrals", 9: "base pairs", 10: "cross stacking", 11: "contacts (MJ, excl. vol., P-P LJ)",
          12: "ion LJ/WCA (+P-DNA WCA)", 13: "coul/diel", 14: "gauss 1", 15: "gauss 2", 16: "Coulomb PME"}


def energies(ctx):
    return {g: ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            for g in GROUPS}
