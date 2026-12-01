# Terms

Rule (user, 2026-12-01): sessions do not coin terms. Every issue, commit message, report and message to the user uses only the terms in this file. A new term is added here first, with its definition, and only then used. Anything not listed is written out in plain words.

- Code names for run sets are avoided. A run set is described by what it is ("flex core, 10 pN"), and a short name is used only where a script argument or a folder needs one.
- Names of folders, files and script arguments are identifiers, not terms. They are written in code font, with a description the first time.
- `scripts/term_lint.py` checks text against `scripts/terms_banned.json` (labels that are no longer used, each with its replacement). `scripts/term_hook.py` runs the same check as a Claude Code hook; see "Hook" below.

## Models and settings

| Term | Meaning |
|---|---|
| authors' model | The Lin & Zhang eLife 2024 model: histone core plus inner 73 bp DNA rigid per nucleosome (`group_rigid_innerlayer.txt`). The reference model. |
| flex core | `model_flex`: no rigid bodies; the octamer is held by SMOG terms. A variant that changes only the core. |
| table | The base-step table: the per-base-step geometry that x3dna turns into the DNA template. `authors` or `openabc` (`--base-steps`). |
| template | The ideal B-DNA structure x3dna builds from a table. It sets the 3SPN.2C equilibrium values. |
| rules | The DNA interaction rules: `lammps` (the authors' LAMMPS behaviour) or `openabc` (`--dna-rules`). |
| run standard | Authors' table and template, `lammps` rules, container via cgrun at a recorded commit, salt stated per run. Issue #13. |
| reference only | A result that is kept but not used for conclusions, such as a run made with the OpenABC table. |
| provisional | A result made before its stage passed. It is rerun from scratch for the final result. |

## Plan

| Term | Meaning |
|---|---|
| Stage 0 to Stage 5 | The roadmap stages (`docs/ROADMAP.md`, issues #1–#6). |
| step 1-0, 1a, 1b, 1c | The steps of Stage 1: run settings, thermostat and timestep (#14); DNA stiffness (#8, #9); pair PMF (#10); Liu 2022 12-mer with the authors' model (#12). |
| validation lane | Stages run in order. Only these results are used for conclusions. |
| guide lane | Runs made ahead of their stage to see early what a later stage looks like (#15). Provisional. |
| hub session | The office session that coordinates the MD PC, home and office sessions. |
| gates a–d | The environment checks in `explicit_ion/gates/run_gates.py`: a build fingerprint, b parameter audit, c x3dna templates, d CUDA energy of one pair-PMF window. |
| port check | `explicit_ion/port_check/`: the authors' LAMMPS code against our OpenMM port. |

## Checks and runs

| Term | Meaning | Where |
|---|---|---|
| dt check | The same mononucleosome at 10, 5 and 2.5 fs for 20 ns each, plus 1 ns without thermostat per timestep. Four sets: authors' model at 0 pN; flex core at 0 pN; flex core at 10 pN; flex core at 0 pN with Langevin. Script set names: `rigid_0pN`, `flex_0pN`, `flex_10pN`, `flex_0pN_langevin`. | #14, `explicit_ion/dt_check/` |
| DNA stiffness check | Bare 600 bp DNA force–extension at 7 forces, and the persistence length, against the authors' own model. | step 1a, `explicit_ion/g1_fx/` |
| pair PMF | 2D umbrella sampling of two nucleosomes over centre distance r and plane angle θ. | step 1b, `explicit_ion/model/run_pair2d.py` |
| window | One umbrella-sampling run of the pair PMF at one (r, θ). Folder name `r<r in Å>_t<θ in degrees>`: `r60_t0` is r 6.0 nm, θ 0°. | step 1b |
| overlapping-start window | A window whose built start had the two nucleosomes overlapping (abnormal energy before minimisation). | step 1b |
| 12-mer clutch run | Authors' model 12-mer at 4 pN from a uniform extended start. Its control makes all 147 bp plus the core rigid (Liu 2022 Fig. S15). | step 1c, #12 |
| 12-mer force–extension | Authors' model 12-mer F-x against Liu 2022 Fig. 1B. | step 1c, `explicit_ion/g2_fx/` |
| single-nucleosome pulling | Flex core mononucleosome under force: step size and order of unwrapping. | Stage 2, #3 |
| ladder | Flex core mononucleosome under a symmetric constant force for 50 ns per run, at 40, 30, 20, 10 and 4 pN. Guide lane. | #15 |
| halves test | Bare DNA of the two halves of the 601 sequence, comparing their stiffness. Guide lane. | #15 |
| pilot | The home flex core 4-mer run that goes 0 → 4 → 10 → 20 → 40 pN in one trajectory. Guide lane. | #15 |

Earlier 12-mer array runs are named by their folders under `explicit_ion/array/`: `n12_l20_Mg1mM/run1`, `n12_l20_Mg1mM/run2_twostart`, `n12_l20_Na150Mg2_box75/run1`, `n12_l20_Na150Mg2_box60_from149ns/run1`. All are reference only.

## Readouts

| Term | Meaning |
|---|---|
| weak side, strong side | The two sides of the 601 sequence (Ngo 2015). In our build end 1 (bp 0) is the weak side and end 2 (bp 186) the strong side. |
| 45 bp rule | The leading side of an unwrapping run is the first side to reach ≥ 45 bp released and hold it for ≥ 0.5 ns. |
| stacked | An i,i+2 nucleosome pair with centre distance < 9 nm for ≥ 50% of the window. |
| α | The clutch metric of Liu 2022: d_max(i,i+2) / d_min(i,i+2) over the 10 i,i+2 pairs of a 12-mer. |
| clutched | The 20 ns running mean of α is ≥ 2.0 over the last 100 ns, and at least one pair is stacked in that window. |

## Hook

`scripts/term_hook.py` is a Claude Code hook. It blocks a GitHub post or a commit whose text contains a label from `scripts/terms_banned.json`, and it checks the session's final message the same way. To install it in a session, add this to that session's `.claude/settings.json` (project or user), with the path of the local checkout:

```json
{
  "hooks": {
    "SessionStart": [{"hooks": [{"type": "command", "command": "python <checkout>/scripts/term_hook.py"}]}],
    "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python <checkout>/scripts/term_hook.py"}]}],
    "Stop": [{"hooks": [{"type": "command", "command": "python <checkout>/scripts/term_hook.py"}]}]
  }
}
```

In user-level settings, add `--only "<folder name>,<folder name>"` to each command so that the hook acts only in sessions whose folder contains one of the names.

Each session installs it only after the user approves it in that session.

Commits made outside Claude Code's own shell tool (for example inside a script) are covered by the git hook `scripts/git-hooks/commit-msg`. Enable it once per checkout with `git config core.hooksPath scripts/git-hooks`.
