# Provisional results (decided 2026-11-29)

Every result below was produced **before** the gates passed under the CUDA template standard (`f7bd473` and the refs that follow it), from code outside the container and the repo. They stay where they are and nothing is deleted. Until the check listed for each set has been done and recorded here, treat them as provisional: usable for planning, not as a validated result.

Why: on 2026-11-29 the home PC found that DNA template builds depended on GPU visibility (see `docs/SEED_NOTES.md`, "DNA template platform: CUDA standard"). The full gate procedure also showed that production ran from local copies (`model_flex_v1123`, `explicit_ion/model`) outside the container. The user's rule is no shortcuts during validation: a set is accepted only after a check, never because it "should be identical".

Facts that apply to everything here:
- Code: before 11/28, everything ran from local copies with no commit. Today the local `explicit_ion/model` and `model_flex_v1123` on the MD PC differ from `f7bd473` only by CRLF line endings, CG_ROOT path lines and the cg_platform changes: `force_template_platform` calls, removal of the no-pdbfixer fallback in `flex_model.dna_parser` (aa= path), and a `template_platform` record in `build_check.py` (MD PC session, `diff -r --strip-trailing-cr`). But local files were edited during the period (e.g. DT_RAMP in `run_array2.py` 11/15, `run_pair2d_rules.py` added 11/18), so today's equality does not prove which code ran on a given date. `provenance.json` with code sha256 exists only from 11/23 on (stiffness_1123, g1_fx_1129).
- Templates: every MD PC template build had a GPU visible, so all are CUDA-rounded, which is the same state as the standard. Office local runs used the office pip environment, whose builds differ from nucmd (`system_xml_sha` e97e9d…, 11/28).
- Paths: MD PC WSL `~/md_nucleosome_WT/explicit_ion/`, copies in Dropbox `explicit_ion/`; office local runs in `C:\Users\nossk\flex_runs_local`.

Status column: **provisional** until the check is done, then **checked <date> <result>**.

| Set | What it supports now | Check | Status |
|---|---|---|---|
| Pair PMF | paper reproduction (~9 kT), DNA-rule choice, old gate d ref | subset rebuild + short MD | provisional |
| DNA stiffness, 150 bp (`stiffness_1123`) | Lp 74 ± 12 nm (DNA stiffness check), twist C ≈ 296 nm, decision to run the 600 bp F-x | code sha vs repo; the 600 bp F-x rerun tests the same property | provisional |
| DNA stiffness check F-x, 600 bp (`g1_fx_1129`) | nothing yet (not analysed) | full rerun from scratch via cgrun | provisional |
| Arrays, 12-mer, 20 bp linkers | exploratory compaction only | rebuild-only comparison of run1 | provisional |
| Port checks | term-by-term equivalence with the authors' LAMMPS | rerun port_check in container (CPU) | provisional |
| Office local flex runs (2070S) | early DNA stiffness readings (Lp ~60–67 nm), mono pulling tests | rerun or drop; decide per set | provisional |

## Pair PMF (2D umbrella r × θ, 56 windows per rule set)
- `stage2/p601_150Na_2Mg` (OpenABC DNA rules): 11/13–11/19, 3080 then 3060, `run_pair2d.py`.
- `stage2/p601_150Na_2Mg_lammpsrules` (authors' rules): 11/18–11/22, `run_pair2d_rules.py`.
- Clean reruns of r60_t0: `stage2/p601_150Na_2Mg_redo`, `_lammpsrules_redo` (11/22). The latter was the gate d ref until 2026-11-29.
- Template: x3dna → from_atomistic_pdb → fix_pdb in-run (`explicit_ion_model.build_system`), CUDA process, GPU visible.
- Supports: model-port validation against the paper. Pair PMF curves: authors' rules −7.9/−8.8 kT, OpenABC −8.1/−9.0 kT, unconverged (~2 kT).
- Check:
  1. Rebuild r60_t0, r100_t90 and r130_t180 for both rule sets in the container at the verified commit. Compare setup.json (particles, ion counts, n_rule_excl, E_before_min, E_after_min) and the template sha.
  2. Run ~2 ns MD of 2 windows and compare CV statistics (not bitwise).
  3. Full rerun only if these disagree. The pending pair PMF rerun decision (scope, window length) can absorb this.

## DNA stiffness, 150 bp bare DNA (`stiffness_1123`)
- `bare150_authorsTpl_lammpsRules`: 3080, 150 ns, 11/23. `bare150_openabcTpl_lammpsRules`: 3060, stopped at 23 ns, not used.
- Code: local `model_flex_v1123` (Dropbox copy of 11/21 23:39). provenance.json with code sha present.
- Template: prebuilt by `stiff_tpl.py` with the GPU visible; the run used cg + template (no fix_pdb in-run). These templates are byte-identical to the CUDA builds on 3080 Ti and 2070S (2bcb2421… / 607059e5…).
- Supports: Lp 74 ± 12 nm (independent analysis 82 ± 11 nm) → "the model DNA is stiffer than 45–55 nm", and the decision to run the 600 bp F-x.
- Check: compare the provenance code sha256 with the repo files. No rerun now; the 600 bp F-x rerun (next section) tests the same model property more strongly.

## DNA stiffness check F-x, 600 bp (`g1_fx_1129`)
- F10pN and F7pN 60 ns each; F5pN 41 ns (paused 18:47:46 at the 41.0 ns checkpoint). 11/29, 3080. The "exit-paused" line at the end of `F5pN/run.log` was added by hand at the pause; it is not a pull_mono message.
- Code: local `model_flex_v1123` via nucmd, outside the container; provenance present. Template: `g1fx_tpl.py` with the GPU visible, then cg + template in-run.
- Supports: nothing yet.
- Check:
  1. Put `g1fx_run.sh` and `g1fx_tpl.py` in the repo, with `force_template_platform()`.
  2. Rerun from scratch at the verified commit through `cgrun.sh --gpu 0` (3080 only), into a new output dir.
  3. Compare the template sha, setup.json and obs.csv row by row with these data. Report every difference; bitwise equality is not assumed.

## Arrays, 12-mer, 20 bp linkers
- `array/n12_l20_Mg1mM/run1`: 1 mM Mg, open start, 11/14–15, stopped at 182 ns.
- `array/n12_l20_Na150Mg2_box75/run1`: 11/15–16, 100 ns.
- `array/n12_l20_Na150Mg2_box60_from149ns/run1`: 11/16, 100 ns, started from run1 frame 297.
- `array/n12_l20_Mg1mM/run2_twostart`: 11/15–16, 100 ns; unfolded within 0.3 ns, then refolded.
- Code: local `run_array.py`, `run_array2.py` (+DT_RAMP), `build_array.py`, `build_twostart.py`. Template: x3dna/fix_pdb in-run, GPU visible. OpenABC base-step table.
- Supports: exploratory compaction numbers only (Rg ~12–13 nm, 6–9 i,i+2 pairs). No paper claim. The NaN-at-start history motivated DT_RAMP.
- Check: rebuild-only comparison of run1 in the container (particles, E_before_min, template sha). The arrays will be rerun under the final settings for any paper figure.

## Port checks (`port_check/`, `full_check/`, `openabc_check/`, `lmp_long/`), 11/17–11/21
- `port_check/`, `full_check/`, `openabc_check/`: OpenMM builds evaluated on CPU/Reference against the authors' LAMMPS. Template via build_system (x3dna/fix_pdb in-run, Atomic.*.pdb), GPU visible.
- `lmp_long/`: a LAMMPS run of the authors' own code (long.in, data.prot_dna_ions, log.lammps). It is the LAMMPS-side reference, not an OpenMM build, so the template-platform issue does not apply.
- Supports: the term-by-term equivalence claim (cross stacking solved by the authors' rules, parameter agreement).
- Check:
  - OpenMM sets: rerun port_check in the container (CPU evaluation; a GPU is now needed for the template) and compare its JSON. Gate b already covers the parameter audit.
  - `lmp_long/`: confirm the reference input and output are unchanged (byte sha256); no rerun.

## Office local flex runs (2070S, office pip env), 11/21–11/22
- `C:\Users\nossk\flex_runs_local`:
  - bare150_free (150 ns) and bare150_free_L
  - bare200_F* and bare200_F*_L (transverse-spring artifact, invalid)
  - bare200k0_F* (40 ns, kxy 0)
  - mono_free, mono_fdcheck, mono_clamp_F2
  - `analysis_G1*`
- Supports: early DNA stiffness readings (free 150 bp Lp 56 ± 9 / 65 ± 18 nm, later 67 nm at 150 ns), superseded by the 150 bp run (`stiffness_1123`) for the DNA stiffness conclusion. The mono tests supported "zero-force mononucleosome stays wrapped" and the finite-difference force check.
- Env: the office pip environment, not the image. Its build fingerprint differed from nucmd.
- Check: no rerun now. Any single-nucleosome pulling result used later must be rerun in the container. bare200_F* (with kxy) stay invalid.

## Not used for any conclusion (listed only, no check)
- `stage2/ref_150Na_2Mg` (α-satellite 1D, stopped 11/13)
- `p601_firstseq_stopped_20261113`, `stalled_20261113`, `pilot`, `pilot2d`, `_test_clean_start`, `_buildtest_rules`
- `array/bench_*`, `scan_tw`, the twostart structure-build dirs, `pme_check`
- stiffness `bare150_openabcTpl` 23 ns
- office `bare200_F*_stopped_maxext`

Sources: MD PC session record (2026-11-29, read-only inspection), office session memory and folder listing. The office wrote the entry for its local flex runs; the MD PC wrote the others.
