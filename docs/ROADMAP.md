# Roadmap (agreed with the user, 2026-11-29)

Each stage starts only after the previous one passes. Pass criteria are fixed before the results are seen. Results produced before a stage passes are provisional (`docs/PROVISIONAL_RESULTS.md`).

Two principles:
- **Reproduction is judged only against the authors.** The reference is the authors' paper values or the authors' own code (e.g. the LAMMPS run in `explicit_ion/lmp_long/`). If the authors' model disagrees with our MT experiments, reproduction can still pass. Fixing that disagreement would be our own model development, a separate decision.
- **MT experiments and simulations see different time scales.** MT runs on ms–min, CG MD on µs. Compare mechanisms and quantities that survive that gap: pathway and order of events, x‡, relative trends between conditions. Never compare absolute forces or rates.

| Stage | Question | Model | Reference / pass criterion | Status |
|---|---|---|---|---|
| 0 | Environment: do all PCs build the same model from the GitHub repo? | repo + image `cgnuc-env` | gates a–d (`explicit_ion/gates/run_gates.py`) pass on MD PC 3080, home 3080 Ti and office 2070S with the same refs | in progress |
| 1 | Reproduce the authors' model | authors' model (rigid core + inner DNA), authors' template + rules | authors' paper and code | waits on 0 |
| 2 | Core variation: does the nucleosome unwrap? | core treatment varied, everything else as in 1 | single-nucleosome pulling (G3) | waits on 1 |
| 3 | Arrays: unstacking and unwrapping together | stage-2 model vs stage-1 model, same conditions | does unwrapping change stacking and clutches? | waits on 2 |
| 4 | Linker length, tail deletion, tail acetylation | model chosen in 3 | trends vs MT (ΔG1, rupture), read as predictions | waits on 3 |
| 5 | Selected scenes in all-atom | back-mapped from CG | short all-atom runs of scenes chosen in 4 | optional |

## Stage 0: environment
- Docker image built from the MD PC nucmd lock. `scripts/cgrun.sh` pins one GPU and records commit and image.
- Gates (`explicit_ion/gates/run_gates.py`):
  - a: build fingerprint
  - b: parameter audit
  - c: x3dna templates
  - d: CUDA stage-2 window (E_before_min gated; E_after_min reported only)
- DNA templates follow the CUDA template standard (`explicit_ion/model/cg_platform.py`, `docs/SEED_NOTES.md`).
- Remaining:
  1. The MD PC makes its candidate refs.
  2. All three candidates are compared.
  3. The refs are committed after the user approves.
  4. All three PCs pass a–d against them.
- After stage 0, the work is **split across PCs**. It is not repeated on each one. The MD PC 3080 and the home 3080 Ti take long GPU runs. The office 2070S takes short or interruptible work (rebuild checks, port_check, analysis, review), since it is often used for other work.

## Stage 1: reproduce the authors' model
- Model: `explicit_ion_model` with the authors' rigid groups (`group_rigid_innerlayer.txt`), the authors' DNA template (BaseSteps) and the authors' DNA rules (`dna_rules="lammps"`). OpenABC template and rules are kept only for comparison.
- 1a. DNA (G1): rerun G1 F-x (600 bp, 7 forces, `explicit_ion/g1_fx/`) from scratch via cgrun. The reference is the stiffness the authors' model gives, not MT. If the paper does not report it, run the same DNA with the authors' LAMMPS code. The earlier 45–55 nm band came from experiment, so it is not the reproduction criterion. Lp ~75–85 nm (provisional) passes reproduction if the authors' model also gives it; then it is recorded as a property of the authors' model.
- 1b. Dinucleosome stacking: stage-2 pair PMF (2D umbrella r × θ), compared with the paper's Fig. 5 (~9 kT). The earlier run was not converged (~2 kT), so it is rerun in the container. Scope and window length are still to be decided.
- 1c. Array F-x and clutches (G2): 12-mer NRL 167, compared with Liu, Lin & Zhang NAR 2022 (doi 10.1093/nar/gkac725), Fig. 1B. Plan in `explicit_ion/g2_fx/PLAN.md`. This is the baseline for stage 3.

## Stage 2: core variation (unwrapping allowed)
- Candidates, each changing only the core treatment:
  - B: histone octamer rigid, all DNA free (not implemented yet)
  - C: no rigid bodies, histone folds held by SMOG terms (`model_flex_v1123`)
- Check (G3): single-nucleosome pulling. Step size and order, the Kono 2018 all-atom unwrapping PMF (doi 10.1371/journal.pcbi.1006024), and the MT DFS x‡ (0.65–1.0 nm) as a mechanism check.
- If neither B nor C holds the DNA correctly, add the Niina 2017 H-bond Gō term to the core and recalibrate. This is model development, decided separately.

## Stage 3: arrays with unwrapping
- Run the same array conditions with the stage-1 model and the chosen stage-2 model.
- Question: does unwrapping change unstacking, clutch formation and the F-x response?

## Stage 4: linker length, tail deletion, acetylation
- NRL 167 and 197 (the main MT data are 197), H2A/H2B/H3/H4 tail deletions, H3K9K14ac (charge neutralization).
- These map to the science questions:
  - Q2: zig-zag vs solenoid
  - Q3: why H3K9K14ac abolishes stacking
  - Q1: inner-turn rupture mechanism
- MT trends are predictions to compare with, never criteria for choosing the model.

## Stage 5: all-atom (optional)
- Back-map selected CG scenes, such as tail–acidic patch contacts or the moment before inner-turn opening, and run short all-atom simulations.

## Tracking and coordination (GitHub is the hub, from 2026-11-29)
- **Project:** "In silico assay for nucleosome array interaction" (SihNho, #1). Fields:
  - Status: Todo, In Progress, Done
  - Machine: MD PC 3080, Home 3080 Ti, Office 2070S, All PCs. It shows which PC owns or ran the item.
- **Issues:**
  - stage issues (label `roadmap`): #1–#6 for stages 0–5
  - task issues (label `task`): each says "Part of #N"
- **Rules for every session (MD PC, home PC, office PC):**
  1. Before starting a task, set its Status to In Progress and its Machine field, and comment what will run where. Include the PC, GPU, commit and image tag.
  2. When a run finishes, comment the result on the issue: the values, the output path on that PC, and the gate or comparison outcome. Large outputs stay local. Curated results go to Dropbox `results/` (`docs/RESULTS_CONVENTION.md`).
  3. Work split across PCs is tracked in comments on one issue (e.g. the G1 F-x forces per PC).
  4. Decisions that are the user's stay with the user. A session records the decision on the issue, quoting the user's words, and never treats another session's comment as approval.
  5. Code changes go through a branch and the user's approval of the file list before they reach main.
- Direct session-to-session messages are still allowed for urgent coordination. Anything decided or measured goes on the issue too.
- The whiteboard artifact "뉴클레오솜 배열 MD 계획" stays as a visual overview. GitHub is the source of truth for status.
