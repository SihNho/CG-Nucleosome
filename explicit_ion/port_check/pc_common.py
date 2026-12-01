"""Shared helpers for the LAMMPS (authors' CPU code) vs OpenMM (our GPU port) comparison.

System: the authors' single-nucleosome example (Examples/single_nucleosome, data.prot_dna_ions): 974 histone CA +
880 DNA sites (147 bp) + ions, 60 nm box. Particle order is identical in LAMMPS (atom id) and OpenMM (index), as
in model/validate_full.py.
Units: LAMMPS real (A, fs, kcal/mol, A/fs, kcal/mol/A); OpenMM (nm, ps, kJ/mol).
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import numpy as np
import openmm as mm, openmm.unit as unit
import explicit_ion_model as eim

NM = 1854                       # macromolecule particles
BOX = 60.0                      # nm
SHIFT = 30.0                    # nm; LAMMPS box is centred at 0, OpenMM's at BOX/2 (as validate_full.py)
V_LMP2OMM = 100.0               # A/fs -> nm/ps
F_LMP2OMM = 41.84               # kcal/mol/A -> kJ/mol/nm
PME_FINE = (2.0, 1.30411, 240)  # converged Ewald (validate_full.py)
PME_PROD = (3.5, 0.877483, 128) # production setting of the pair PMF / single-nucleosome runs


def read_dump(path, max_frames=None):
    """Yield (step, box_lo (3,), box_hi (3,), dict column -> array sorted by id) from a LAMMPS text dump."""
    with open(path) as f:
        n = 0
        while True:
            ln = f.readline()
            if not ln:
                return
            if not ln.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline()); f.readline(); nat = int(f.readline())
            f.readline(); b = np.array([[float(v) for v in f.readline().split()[:2]] for _ in range(3)])
            cols = f.readline().split()[2:]
            a = np.loadtxt([f.readline() for _ in range(nat)], ndmin=2)
            a = a[np.argsort(a[:, cols.index("id")])]
            yield step, b[:, 0], b[:, 1], {c: a[:, i] for i, c in enumerate(cols)}
            n += 1
            if max_frames and n >= max_frames:
                return


def read_data_masses(data):
    """Masses section of a LAMMPS data file: {type: mass}."""
    m, on = {}, False
    for ln in open(data):
        s = ln.split("#")[0].split()
        if not s:
            continue
        if s[0] == "Masses":
            on = True; continue
        if on:
            if not s[0].lstrip("-").isdigit():
                break
            m[int(s[0])] = float(s[1])
    return m


def build(prot, dna, pc, ion_types, pme=PME_FINE, rigid=None):
    """Explicit-ion model as in validate_full.py; rigid = group file (production rigid core) or None (all flexible)."""
    rg = []
    if rigid:
        for ln in open(rigid):
            s = ln.split()
            if s[:2] == ["group", "nucl1"]:
                rg = [[int(v) - 1 for v in s[3:]]]
    model, system, info = eim.build_system([prot], dna, pc, ion_types, BOX, rigid_groups=rg, p_dna_wca=True, pme=pme)
    assert info["n_macro"] == NM, info["n_macro"]
    return model, system, info, rg


def set_lammps_masses(system, types, data):
    """Give every particle the LAMMPS mass of its type; returns max |dm| before the change (amu)."""
    mt = read_data_masses(data)
    dm = 0.0
    for i, t in enumerate(types):
        m0 = system.getParticleMass(i).value_in_unit(unit.dalton)
        if m0 == 0:            # virtual sites of rigid bodies keep zero mass
            continue
        dm = max(dm, abs(m0 - mt[int(t)]))
        system.setParticleMass(i, mt[int(t)])
    return dm


def velocity_verlet(dt_fs):
    """Exact velocity Verlet (as LAMMPS fix nve); OpenMM's VerletIntegrator is leapfrog (half-step velocities)."""
    it = mm.CustomIntegrator(dt_fs * 1e-3)
    it.addUpdateContextState()
    it.addComputePerDof("v", "v + 0.5*dt*f/m")
    it.addComputePerDof("x", "x + dt*v")
    it.addConstrainPositions()
    it.addComputePerDof("v", "v + 0.5*dt*f/m")
    it.addConstrainVelocities()
    return it


def context(system, integ, platform, precision="double", device="0"):
    props = {}
    if platform in ("CUDA", "OpenCL"):
        props = {"Precision": precision, "DeviceIndex": device}
    elif platform == "CPU":
        props = {}
    return mm.Context(system, integ, mm.Platform.getPlatformByName(platform), props)


def particle_classes(types):
    """Index arrays per particle class, from LAMMPS types (1 P, 2 S, 3-14 bases, 15-34 CA, 35 Na, 36 Mg, 37 Cl)."""
    t = np.asarray(types).astype(int)
    return {"CA": np.where((t >= 15) & (t <= 34))[0], "P": np.where(t == 1)[0], "S": np.where(t == 2)[0],
            "base": np.where((t >= 3) & (t <= 14))[0], "Na": np.where(t == 35)[0], "Mg": np.where(t == 36)[0],
            "Cl": np.where(t == 37)[0]}


def min_image(d, box):
    return d - box * np.round(d / box)
