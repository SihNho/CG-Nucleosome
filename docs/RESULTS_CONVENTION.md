# Where results go (draft 2026-11-28)

Three places, three jobs:

| Place | Holds | Size |
|---|---|---|
| GitHub `SihNho/CG-Nucleosome` | code, environment (`env/`), small inputs, gate script, plans | MB |
| Each machine's local disk (`CG_OUT`) | full run output: trajectories, checkpoints, system XML | tens of GB |
| Dropbox `MD nucleosome WT/results/` | the curated result of every finished run, from every machine | small |

Local output roots:
- office PC: `C:\Users\nossk\cg_out`
- MD PC: WSL ext4 home, e.g. `~/cg_out`; copied to Dropbox from Windows with robocopy because WSL cannot write `/mnt/d`
- home PC: `/mnt/data/simdata`; Dropbox is at `/mnt/data/Dropbox`

## Dropbox layout

```
MD nucleosome WT/results/
  <campaign>/            g1_fx, g1_stiffness, pair2a_lammps, pair2a_openabc, g2_fx, g3_pull, array_n12_l20 ...
    <run>/               one folder per run, same name as the local run folder
      manifest.json      required, see below
      summary.json       key numbers (Lp, depth, rupture forces ...) with errors
      *.csv              reduced time series small enough to share (CV, extension, contacts)
      *.png / *.html     figures and reports
    campaign.md          what the campaign tests, pass bands, current verdict
  ledger.csv             one line per (run, quantity): the table used to compare models
```

Nothing larger than about 50 MB per run goes to Dropbox. If a frame set is needed for shared analysis,
store a decimated copy and say so in the manifest.

## manifest.json (written by the run, completed at copy time)

```json
{
  "run": "g1fx_F2",
  "campaign": "g1_fx",
  "model_tag": "M1-lammps-v0.1",
  "git_commit": "abc1234...",
  "image": "cgnuc-env:0.1",
  "host": "20185292-p02",
  "gpu": "RTX 3080 (index 0), driver 621.24",
  "openmm_git": "b399af47...",
  "gates": "gates_cgnuc-env-0.1_20185292-p02.json (pass)",
  "command": "python model_flex/pull_mono.py ...",
  "settings": {"dna_rules": "lammps", "salt_mM": {"Na": 150, "Mg": 2}, "box_nm": [40, 40, 235]},
  "started": "2026-11-29T10:00", "finished": "2026-11-29T16:10",
  "local_output": "~/cg_out/g1_fx/g1fx_F2",
  "status": "finished"
}
```

Runs started before this convention keep their existing folders; when they are curated into `results/`,
the manifest records what is known and marks the rest `"unknown (pre-repo)"`.

## ledger.csv columns

`campaign, run, model_tag, git_commit, image, host, quantity, value, error, unit, date, note`

Example: `g1_stiffness, bare150_authorsTpl_lammpsRules, M1-lammps-v0.1, unknown (pre-repo), nucmd, 20185292-p02, Lp, 74, 12, nm, 2026-11-23, lp_robust skip 15 ns`
