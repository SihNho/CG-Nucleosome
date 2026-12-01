# model_flex — flexible-core explicit-ion mononucleosome pulling

Test step 1 of the model plan: keep the Lin & Zhang (eLife 2024) explicit-ion force field, **release the rigid
core + inner 73 bp**, and pull a mononucleosome **without any added histone–DNA attraction**. This follows
Lequieu 2016, which reproduced rips at about 3 and 8–9 pN with electrostatics plus repulsion only.
If the rip forces do not come out right, step 2 adds the Niina 2017 H-bond term to the core and recalibrates ε.

Calibration targets come from the literature only: rips at 3 and 8–9 pN (Mihardja 2006), salt disassembly
at about 500 mM, and the Kono 2018 all-atom PMF. The MT tail-truncation data are kept for validation only.

`../model/explicit_ion_model.py` is imported and reused, never modified.

## Files
| file | what |
|---|---|
| `flex_model.py` | `build_flex_system()`. Same terms as `explicit_ion_model.build_system`, but with no rigid bodies, plus SMOG dihedrals (group 3) and Gaussian native contacts (group 4) for core residues only. Contacts come in three classes with run-time scales `s_intra`, `s_dt` (dimer–tetramer), `s_dd` (dimer–dimer). Also accepts a DNA template cut from a longer x3dna template, plus `ion_numbers()` and `macro_charge()`. |
| `inputs.py` | `mono_from_array()` cuts nucleosome k with ±flank bp from an atomistic array (`build_array.py` output). `bare_dna_cg()` gives straight CG B-DNA from an x3dna template. `place_ions()` and `orient_along_z()` set up the box. |
| `nucl_geom.py` | Per-frame observables: bp within 1 nm of a core CA, gap-filled wrapped run, dimer–tetramer distances, tail contact partners, helical-axis points. |
| `pull_mono.py` | Run script with modes `free`, `clamp`, `ramp` and `velocity`, plus `--bare N` for bare DNA and `--fd-check N`. It is resumable. Writes `obs.csv`, `bound.u8`, `macro.f32`, `setup.json`. |
| `analyze_pull.py` | Time-series plot, rip detection (drop of the wrapped run ≥ 8 bp) with force, side and Δext, tail partners (`--tails`), and `summary.csv`. |
| `dna_stiffness.py` | Lp from the tangent correlation of a free bare-DNA run, a Marko–Siggia fit to clamp runs, and an optional extensible-WLC fit to an MT DNA-only CSV (`F_pN, ext_nm`). |
| `md_pc/run_batch.sh` | Stages A–D for the MD PC (see `md_pc/INSTRUCTIONS.md`). |

## Model details and choices
- **Tails.** By default the protein part of the authors' `group_rigid_innerlayer.txt` defines the core (`--rigid-file`). Without it, OpenABC's tail list is used: H3 1–43, H4 1–24, H2A 1–20 and 116–128, H2B 1–35, 270 of 974 residues. Tail residues get no dihedrals or native contacts, the same as in the authors' model.
- **Native contacts.** Shadow map of the atomistic octamer with OpenABC defaults (ε = 2.5 kJ/mol ≈ 1 kT per pair, σ 0.05 nm). The octamer has 2305 core–core pairs: 2026 intra-subunit, 256 dimer–tetramer, 23 dimer–dimer. The pairs are excluded from all nonbonded terms. The scales are OpenMM global parameters, so they can be changed with `ctx.setParameter("s_dt", ...)`.
- **Pulling geometry.** End 1 (first 2 bp, all sites) is held at an anchor by a 200 pN/nm spring. End 2 (last 2 bp) feels a 0.5 pN/nm transverse spring to the anchor's z-axis, and the force acts along z. The molecule is rotated so end 1 → end 2 points along +z, in a 30×30×80 nm box. In `free` mode both springs are off.
- **Wrapped bp.** A bp counts as bound if any of its sites lies within 1 nm of a core CA. On the crystal this marks 96 of 147 bp, because grooves facing away from the core are missed. The rip detector therefore uses the largest run after filling gaps of ≤ 8 bp, which gives 143 bp on the crystal.
- **Integrator.** Langevin middle, 0.1 ps⁻¹, 10 fs, 300 K, as in the earlier Langevin runs. The Nose–Hoover integrator of the array runs is not used, because external work is done on the system.
- **Ions.** 150 mM NaCl + 2 mM MgCl₂ by default, from the box volume, with Cl⁻ adjusted for neutrality.

## Local short tests (2026-11-17, RTX 2070 SUPER, OpenCL)
Inputs: nucleosome 5 of `array/n12_l20_twostart_pair` with 20 bp flanks (187 bp), the template from `array/n12_l20_Mg1mM/run1/cg_dna_template.pdb`, and the pair-coefficient file from the authors' repo (c38af2f).
Results are recorded in `tests/RESULTS.md`.
