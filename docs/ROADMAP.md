# Roadmap (agreed with the user, 2026-11-29; restructured 2026-12-01)

**Goal.** Reproduce the authors' results (Lin & Zhang, eLife 2024), then change only the core to the flex core and observe stacking, clutch and unwrapping in one model.

Principles:
- **Reproduction is judged only against the authors.** The reference is the authors' paper values or the authors' own code (e.g. the LAMMPS run in `explicit_ion/lmp_long/`). If the authors' model disagrees with our MT experiments, reproduction can still pass. Fixing that disagreement would be our own model development, a separate decision.
- **MT experiments and simulations see different time scales.** MT runs on ms–min, CG MD on µs. Compare mechanisms and quantities that survive that gap: pathway and order of events, x‡, relative trends between conditions. Never compare absolute forces or rates.
- **One standard for every new simulation (from 2026-12-01).** See "Run standard" below and issue #13.
- **A variant changes one thing.** The flex core changes only the core. DNA table, template, rules, force field and thermostat stay identical to the reference.

## Run standard
- DNA: 3SPN.2C with `--dna-rules lammps` and `--base-steps authors`. The template is built by x3dna from the authors' base-step table.
- Reference model: the authors' model (`group_rigid_innerlayer.txt`: core plus inner 73 bp rigid).
- Container via `scripts/cgrun.sh` at a recorded commit. Model, rules, table, template sha, commit and image are recorded in setup.json / manifest.json.
- Salt (`--na`, `--mg`) is a study variable. Every run states it. Two runs are compared only at the same salt.
- Thermostat and timestep: decided in stage 1-0 (#14). Until then every run states them.
- Runs made with the OpenABC table or rules are reference only. They are kept and not used for conclusions.

## Two lanes
- **Validation lane.** Stages in order. Each stage starts only after the previous one passes. Pass criteria are fixed before the results are seen. Only these results are used for conclusions.
- **Guide lane (#15).** Going through every stage takes a long time, so some later-stage topics are run ahead to see early what they look like (nucleosome unwrapping, sequence dependence, the flex array pilot). Guide results are provisional, are never used as validation, and the same question is rerun from scratch in the validation lane. New guide runs use the run standard too. The validation lane has priority on the GPUs.

## Validation lane

| Stage | Issue | Question | Model | Reference / pass criterion | Status |
|---|---|---|---|---|---|
| 0 | #1 | Do all PCs build the same model from the GitHub repo? | repo + image `cgnuc-env` | gates a–d pass on the MD PC 3080, home 3080 Ti and office 2070S with the same refs | done (2026-11-29) |
| 1-0 | #14 | Are the run settings the authors'? Thermostat and timestep | authors' rigid mononucleosome | the authors' LAMMPS input; temperature criterion fixed before reading | next |
| 1a | #8, #9 | DNA stiffness | bare DNA | the stiffness of the authors' own model | not started |
| 1b | #10 | Dinucleosome stacking (pair PMF) | rigid, two nucleosomes | paper Fig. 5 (~9 kT) | not started |
| 1c | #12 | Liu 12-mer: 0 pN stacking, 4 pN clutch, F-x | rigid 12-mer, NRL 167 | Liu, Lin & Zhang NAR 2022 (doi 10.1093/nar/gkac725) | not started |
| 2 | #3 | Does the nucleosome unwrap with the flex core? | flex mononucleosome | single-nucleosome pulling | waits on 1 |
| 3 | #4 | Arrays: stacking, clutch and unwrapping | rigid and flex arrays, same conditions | the rigid array is the baseline | waits on 2 |
| 4 | #5 | Linker length, tail deletion, tail acetylation | stage-3 model | trends vs MT (ΔG1, rupture), read as predictions | waits on 3 |
| 5 | #6 | Selected scenes in all-atom | back-mapped from CG | short all-atom runs of scenes chosen in 4 | optional |

### Stage 0: environment (done)
- Docker image built from the MD PC nucmd lock. `scripts/cgrun.sh` pins one GPU and records commit and image.
- Gates (`explicit_ion/gates/run_gates.py`): a build fingerprint, b parameter audit, c x3dna templates, d CUDA energy of one pair-PMF window (E_before_min gated; E_after_min reported only).
- DNA templates follow the CUDA template standard (`explicit_ion/model/cg_platform.py`, `docs/SEED_NOTES.md`).
- The gates check that the environment is identical. Gate d still uses a build made with the OpenABC table; whether to add a reference built with the authors' table is open.
- Work is **split across PCs**, not repeated on each one. The MD PC 3080 and the home 3080 Ti take long GPU runs. The office 2070S takes short or interruptible work (rebuild checks, port_check, analysis, review).

### Stage 1: reproduce the authors' model
- 1-0 (#14). The earlier port check compared forces, NVE trajectories and structure statistics, not the run settings. Audit the authors' LAMMPS input line by line against our OpenMM setup, check per-group temperature and the timestep (dt check, authors' model at 0 pN), and decide the thermostat for all batches.
- 1a (#8, #9). Rerun the DNA stiffness check F-x (600 bp, 7 forces, `explicit_ion/g1_fx/`) from scratch via cgrun. The reference is the stiffness the authors' model gives, not MT. If the paper does not report it, run the same DNA with the authors' LAMMPS code.
- 1b (#10). Pair PMF (2D umbrella r × θ) against the paper's Fig. 5. The earlier run was not converged (~2 kT) and used the OpenABC table. Scope and window length are still to be decided.
- 1c (#12). Rigid 12-mer, NRL 167: 0 pN stacking, 4 pN clutch (the 12-mer clutch run, and its fully rigid 147 bp control of Liu Fig. S15), and F-x against Liu Fig. 1B (`explicit_ion/g2_fx/PLAN.md`). This is the baseline for stage 3.

### Stage 2: flex core, single nucleosome
- Model: `model_flex` (no rigid bodies, histone folds held by SMOG terms). Everything except the core equals stage 1.
- dt check for the flex core (0 pN; 10 pN; 0 pN with Langevin), a zero-force control, then single-nucleosome pulling rerun from scratch.
- Check (single-nucleosome pulling): step size and order, the Kono 2018 all-atom unwrapping PMF (doi 10.1371/journal.pcbi.1006024), and the MT DFS x‡ (0.65–1.0 nm) as a mechanism check.
- If the flex core does not hold the DNA correctly, adding the Niina 2017 H-bond Gō term is model development, decided separately.

### Stage 3: arrays with the flex core
- Rigid and flex arrays under the same conditions: size, salt, force, box, start structure, thermostat.
- 0 pN stacking, 4 pN clutch (rigid vs flex), then high-force unwrapping with the flex core only, since the authors' model can release outer DNA only.
- Question: does unwrapping change unstacking, clutch formation and the F-x response?

### Stage 4: linker length, tail deletion, acetylation
- NRL 167 and 197 (the main MT data are 197), H2A/H2B/H3/H4 tail deletions, H3K9K14ac (charge neutralization).
- These map to the science questions: Q2 zig-zag vs solenoid; Q3 why H3K9K14ac abolishes stacking; Q1 inner-turn rupture mechanism.
- MT trends are predictions to compare with, never criteria for choosing the model.

### Stage 5: all-atom (optional)
- Back-map selected CG scenes, such as tail–acidic patch contacts or the moment before inner-turn opening, and run short all-atom simulations.

## Tracking and coordination (GitHub is the hub, from 2026-11-29)
- **Project:** "In silico assay for nucleosome array interaction" (SihNho, #1). Fields:
  - Status: Todo, In Progress, Done
  - Machine: MD PC 3080, Home 3080 Ti, Office 2070S, All PCs. It shows which PC owns or ran the item.
  - Lane: Validation, Guide.
- **Issues:**
  - stage issues (label `roadmap`): #1–#6 for stages 0–5
  - task issues (label `task`): each says "Part of #N"
  - the guide issue (label `guide`): #15
- **Hub session (from 2026-12-01):** the office session "시뮬레이션 세션 총감독" coordinates the MD PC, home and office sessions, and posts MD PC results marked "(posted for the MD PC session)".
- **Rules for every session (MD PC, home PC, office PC):**
  1. Before starting a task, set its Status to In Progress and its Machine field, and comment what will run where. Include the PC, GPU, commit and image tag.
  2. When a run finishes, comment the result on the issue: the values, the output path on that PC, and the gate or comparison outcome. Large outputs stay local. Curated results go to Dropbox `results/` (`docs/RESULTS_CONVENTION.md`).
  3. Work split across PCs is tracked in comments on one issue (e.g. the DNA stiffness check F-x forces per PC).
  4. Decisions that are the user's stay with the user. A session records the decision on the issue, quoting the user's words, and never treats another session's comment as approval.
  5. Code changes go through a branch and the user's approval of the file list before they reach main.
- Direct session-to-session messages are still allowed for urgent coordination. Anything decided or measured goes on the issue too.
- The whiteboard artifact "뉴클레오솜 배열 MD 계획" stays as a visual overview. GitHub is the source of truth for status.
