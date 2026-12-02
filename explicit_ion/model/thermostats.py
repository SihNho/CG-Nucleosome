"""Two Nose-Hoover thermostats as in the authors' LAMMPS input (lmp_ref/ref_nucl.in lines 58-59), decided in #14
(2026-12-02): one on the histone core, one on everything else, both at the same temperature and coupling.

  authors' model  core = the rigid body of the authors' group file (histone core + inner 73 bp). After OpenABC
                  createRigidBodies this is 4 massive particles + 6 constraints = 6 degrees of freedom (the rest of
                  the body are massless virtual sites), as fix rigid/nvt thermostats one body.
  flex core       core = the histone core residues of the same group file; tails, all DNA and ions are in the other.

Call after the masses are final (after createRigidBodies). Massless particles are left out of both thermostats.
OpenMM counts the degrees of freedom of each thermostat itself (3 per particle minus the constraints inside it) and
refuses a constraint that crosses the two groups; thermostat_dof() returns its numbers once a Context exists.
"""
import numpy as np, openmm as mm, openmm.unit as unit


def two_nose_hoover(system, core, dt_fs, temperature=300.0, coll_per_ps=1.0):
    """NoseHooverIntegrator with thermostat 0 on `core` and thermostat 1 on every other massive particle.
    Chain settings are the OpenMM defaults (chain 3, 3 multi-time-steps, 7 Yoshida-Suzuki), the same as the single
    thermostat of NoseHooverIntegrator(T, freq, dt). Returns (integrator, core indices used, rest indices)."""
    n = system.getNumParticles()
    massive = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) > 0 for i in range(n)])
    in_core = np.zeros(n, bool); in_core[np.asarray(core, int)] = True
    core_idx = np.where(in_core & massive)[0]; rest_idx = np.where(~in_core & massive)[0]
    assert len(core_idx) and len(rest_idx), (len(core_idx), len(rest_idx))
    T = temperature * unit.kelvin; f = coll_per_ps / unit.picosecond
    integ = mm.NoseHooverIntegrator(dt_fs * unit.femtosecond)
    integ.addSubsystemThermostat([int(i) for i in core_idx], [], T, f, T, f)
    integ.addSubsystemThermostat([int(i) for i in rest_idx], [], T, f, T, f)
    return integ, core_idx, rest_idx


def thermostat_dof(integ):
    """Degrees of freedom OpenMM uses per thermostat (valid after the Context is created)."""
    return [integ.getThermostat(i).getNumDegreesOfFreedom() for i in range(integ.getNumThermostats())]
