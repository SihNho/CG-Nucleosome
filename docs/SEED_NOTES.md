# repo_seed: MD PC code tree (2026-11-28)

Copied from the MD PC WSL tree `~/md_nucleosome_WT` (host 20185292-p02, conda env nucmd). This is the tree that produced the pair PMF (both rules), the array runs, and stiffness_1123. The layout mirrors CG_ROOT: `explicit_ion/...` and `ref/...`.

Scope: code and small inputs only. Not included: trajectories, checkpoints, system XML, x3dna, LAMMPS builds (`tools/`), and the array production inputs other than the two files build_check needs.

## Contents
| path | what | note |
|---|---|---|
| `explicit_ion/model/` | rigid-core model (`explicit_ion_model.py`, unchanged since 2026-11-18 17:00) and run scripts | `run_pair2d_rules.py` = pair PMF production; `provenance.py` |
| `explicit_ion/model_flex_v1123/` | flexible-core model as used for stiffness_1123 (= Dropbox `model_flex` of 11/21 23:39, with `--dna-rules`) | `tests/build_check.py` is the Dropbox version (with `--dna-rules`) |
| `explicit_ion/stiffness_1123/` | `stiff_tpl.py` (templates), `stiff_run.sh`, `stiff_lp.sh`, `twist_stiff.py`, `RESULTS.md`, the two CG templates | |
| `explicit_ion/port_check/` | `param_audit.py` and the other port-check scripts, `INSTRUCTIONS.md`; `audit_authors_tbl.py` (authors' BaseSteps table patch) | LAMMPS run dirs left out (5.9 GB) |
| `explicit_ion/gates/` | `run_gates.py` and MD PC references in `ref_mdpc/` | see below |
| `explicit_ion/stage2/` | `inputs/` (601 DNA on the 1KX5 path), `sens2d.py` | |
| `explicit_ion/lmp_ref/` | the authors' single-nucleosome LAMMPS reference: data file, lists, pair coefficients, rigid group file, frames A/B, logs | needed by the pair PMF (pair coeff, rigid groups) and gate b |
| `explicit_ion/full_check/` | `validate_full.py` build outputs incl. `ref_frames.dat` | |
| `explicit_ion/array/...` | `n12_l20_Mg1mM/run1/cg_dna_template.pdb` (template for every bare-DNA cut), `n12_l20_tw34.3/{dna.pdb,prot_5.pdb,fasta.txt}` (mono187 for build_check) | |
| `build/` (added 11/28 evening) | `build_tetranucleosome.py` (our own script, 11/10), `repeat_197bp.fasta`, `render.pml` | `model/build_array.py` and `build_twostart.py` import only its helper functions (kabsch, fnab, retwist, …). It imports PyMOL, which is in nucmd. Not copied: the PDB inputs `1KX5.pdb` and `1zbb/1ZBB.pdb` (public wwPDB entries, fetch from RCSB) and the 4.7 MB output `tetranuc_601_NRL197_initial.pdb` |
| `explicit_ion/scripts_mdpc/` | keep-list launchers/analysis + the Dropbox sync scripts | obsolete ones left out, `s2_helper_3080.sh` deliberately excluded |
| `ref/Explicit_Ion_Chromatin/` | 3 files: `nucleosome_prot.pdb`, `nucleosome_dna.pdb`, `BaseSteps.py` | the full repo is public: github.com/ZhangGroup-MITChemistry/Explicit_Ion_Chromatin at commit c38af2f2f090c66492af4340516f2c5b5eee9516; better as a pinned submodule than copied |

## Gates (`explicit_ion/gates/run_gates.py`)
```
CG_ROOT=<root> CG_OUT=<dir> X3DNA=/opt/x3dna python explicit_ion/gates/run_gates.py --tag <image tag>          # a, b, c (need a GPU since 11/29)
... --cuda --device 0                                                                                       # + d (GPU, about 1 min)
```
- **a: model_flex build fingerprint.** Both `dna_rules`, Reference platform. Exact on counts, exclusions, `positions_sha`, mass and charge sums. |ΔE| ≤ 1e-6 kcal/mol per force group. `system_xml_sha` is reported but not gated.
- **b: rigid-core parameter audit.** Compared against the authors' LAMMPS lists, with both base-step tables. Every max/mean |d| must match to 1e-9 + 1e-6 rel, and every matched count must be exact.
- **c: x3dna rebuild of the two 150 bp templates.** Atom list exact, coordinates within 0.002 Å. The last PDB decimal flipped between the 11/23 build and today (max 0.001 Å), so this gate does not compare file hashes.
- **d (CUDA): one pair-PMF window build.** Authors' rules, r60 θ0, 80 Å start, 0 steps. Counts exact, `E_before_min` within 0.05 kcal/mol (provisional) of the 3080 value 5807.2197. Not run today because no GPU work was approved; the reference is the setup.json of the 11/22 run.
- **MD PC result 2026-11-28 (nucmd, CPU):** a, b and c pass against `ref_mdpc/`, made today with `--make-ref` and re-run.
  - The b audits are identical to the 11/23 audits.
  - The c templates are within 0.001 Å of the 11/23 templates used in the stiffness runs.

## Finding: mono187 office vs MD PC
The earlier mismatch between `build_check_mdpc.json` (11/21) and the office PC (mono187: positions_sha differed, ΔE 1.2e-3 kcal/mol) was caused by **code**, not the environment.
- On 11/21 the MD PC ran an older `model_flex` copy in WSL (`explicit_ion/model_flex`, different `flex_model.py`).
- With `model_flex_v1123` the MD PC gives positions_sha 357352c9c58858d3 and E 3272.810911766. Both are identical to the office PC under pandas 3.1 / py3.12.
- `system_xml_sha` still differs between the two envs (8c1ede… vs e97e9d…) while energies agree, which is why it is not gated.
- The gate reference is therefore today's run, not the 11/21 json.
- (11/29) Part of the 11/21 ΔE 1.2e-3 was possibly GPU visibility (see "DNA template platform: CUDA standard": the
  CUDA vs CPU mono187 template gives the same ΔE). Unverified.

## Hard-coded paths (fixed in the commit after 430138a)
- Every script that hard-coded `~/md_nucleosome_WT` now reads `CG_ROOT` with that path as the default, so behaviour is unchanged where `CG_ROOT` is unset (MD PC as it ran):
  - Python: `os.environ.get("CG_ROOT", os.path.expanduser("~/md_nucleosome_WT"))`
  - shell: `${CG_ROOT:-$HOME/md_nucleosome_WT}`; `X3DNA` is kept if already set (the image sets `/opt/x3dna`), else `$CG_ROOT/tools/x3dna-v2.4` as before.
  - files: `model/run_pair2d.py`, `run_pair2d_rules.py`, `run_pair.py`, `run_array.py`, `run_array2.py`, `build_array.py`, `build_twostart.py`, `pme_check.py`, `s3_run.sh`, `s4_run.sh`; `stiffness_1123/stiff_tpl.py`, `stiff_run.sh`, `stiff_lp.sh`; `port_check/audit_authors_tbl.py`; `model_flex_v1123/md_pc/run_batch.sh`; `scripts_mdpc/build_check_run.sh`, `fingerprint.sh`, `model_versions.sh`, `run_sens2d.sh`, `s2_queue2d_rules.sh`.
- `run_gates.py` no longer needs a `~/md_nucleosome_WT -> CG_ROOT` symlink; it exports the resolved `CG_ROOT` to the steps it runs.
- This changes those files' hashes. Provenance written before this commit records the old hashes; gates a-c must be re-run on at least one host against this commit and the result recorded.
- Left as they are (records or MD PC-only):
  - recorded results: `stiffness_1123/analysis/*/*.json`, `stiffness_1123/templates/templates.json` (absolute `/home/cw/...` paths of the runs that made them)
  - `model_flex_v1123/md_pc/INSTRUCTIONS.md`, `port_check/INSTRUCTIONS.md` (old how-to text)
  - Windows paths (`\\wsl.localhost\...`, `D:\Sihyeong\...`) in `scripts_mdpc/sync_*.ps1`, and `~/miniconda3/envs/nucmd`, `/usr/lib/wsl/lib` in `scripts_mdpc/*.sh`: MD PC-only helpers
- `build/build_tetranucleosome.py` (imported by `model/build_array.py` and `build_twostart.py` through `$CG_ROOT/build`) was added in the next commit; it needs PyMOL (`pymol-open-source` is in the lock).
- Scratchpad paths: none remain in the seed (`install_model.sh` and similar were left out).

## DNA template platform: CUDA standard (2026-11-29)
- **Finding.** `DNA3SPN2Parser.from_atomistic_pdb` → `openabc.utils.fix_pdb` → `PDBFixer.addMissingHydrogens` →
  `openmm.app.Modeller.addHydrogens` creates an OpenMM Context with no platform (modeller.py:1101). With a GPU visible,
  OpenMM picks CUDA single, and reading the positions back rounds every heavy-atom coordinate to float32 (~3e-5 Å at
  450 Å). With the GPU hidden it picks CPU and keeps double. The same code therefore built two template states:
  - CUDA-rounded: the production builds checked so far (all MD PC launchers kept the GPU visible: pair-PMF windows,
    stiffness_1123 templates, g1fx; array templates probably too but unverified), and the gate d ref (= the 11/22
    window's setup.json). The committed `stiffness_1123/templates/cg_tpl_{openabc,authors}_template.pdb` (MD PC RTX 3080,
    11/23) are byte-identical to the CUDA state built on home and office (sha256 2bcb2421… / 607059e5…).
  - CPU-built: the 11/28 `ref_mdpc` a–c refs (`--make-ref` without `--cuda` hid the GPU, 05a4bb0).
  Gate b failed on home and office whenever it ran with `--cuda` (DNA r0/θ0/φ0 rows only; force constants and protein
  rows always matched). Ruled out on the home PC: x3dna (identical output on glibc 2.36 and 2.43 and with FMA/AVX2
  masked), numpy SIMD dispatch, and run-to-run noise. The x3dna .par and output files were byte-identical between the
  passing and failing runs; only `cg_dna_template.pdb` differed. With `OPENMM_DEFAULT_PLATFORM=CPU` and the GPU visible,
  gates b and c passed against the CPU refs.
- **GPU independence.** aa_to_cg drops hydrogens, so the GPU-minimized H never reach the beads. The inputs used so far
  (x3dna templates, `nucleosome_dna.pdb`, mono187) have no missing heavy atoms. So a CUDA template is a pure IEEE float32
  rounding. c templates are byte-identical on the RTX 3080 Ti (home), RTX 2070 Super (office) and RTX 3080 (MD PC, the committed
  stiffness templates). Unpatched code with the GPU visible gives exactly the patched results (gates a-d, home PC).
  **Caveat:** an input with missing heavy atoms would put GPU-minimized heavy atoms into the beads. Check new inputs
  with PDBFixer `findMissingAtoms`.
- **Fix (this commit).** `explicit_ion/model/cg_platform.py: force_template_platform()` wraps `fix_pdb` so that PDBFixer runs on
  CUDA, Precision single, DeviceIndex `CG_TPL_DEVICE` (default 0; refuses when more than one GPU is visible and none is
  pinned). It fails without CUDA, and other Contexts are unaffected. It is called in `explicit_ion_model.build_system`,
  `flex_model.dna_parser` (the no-pdbfixer fallback now raises) and `stiff_tpl.py`. `setup.json` (run_pair2d_rules),
  build_check output and `templates.json` record `template_platform / precision / device`. `run_gates.py` no longer
  hides the GPU for a–c.
- **Unchanged by the fix.** Production templates before this commit were already CUDA-rounded, so the fix makes the
  existing state explicit. The d ref stays.
- **Replaced.** The 11/28 CPU-built a–c refs in `ref_mdpc/`. New refs are made with the GPU visible, after candidate refs from
  home, office and MD PC are compared byte for byte.
- Scripts outside this repo that build templates (e.g. the MD PC's `g1fx_tpl.py`) must call `force_template_platform()` too,
  or they depend on GPU visibility again.

## Other notes
- `model_flex_v1123` is named after its copy date; `stiff_tpl.py`/`stiff_run.sh` import it by that name. Rename to `model_flex` only together with those two files.
- `model_flex_v1123/flex_model.py` imports `explicit_ion_model` from `../model`, so the two directories must stay siblings.
- x3dna v2.4 is needed when building: OpenABC `from_atomistic_pdb(..., temp_from_x3dna=True)` for pair/array builds, and `stiff_tpl.py`. It is not needed for model_flex runs that start from a CG template.
