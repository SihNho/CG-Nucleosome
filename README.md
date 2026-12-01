# CG-Nucleosome

Refining and validating the coarse-grained explicit-ion nucleosome model (Lin & Zhang 2024 port to OpenMM)
by reproducing published results before it is used for array production (see `SihNho/CG-NucArr`).

## Layout

| Path | What |
|---|---|
| `env/` | Docker image = the MD PC conda env "nucmd", build-for-build (`conda-linux-64.lock`) |
| `scripts/cgrun.sh`, `cgrun.ps1` | run any command in the image on one pinned GPU; records git commit + image |
| `explicit_ion/gates/` | `run_gates.py`: a machine may run production only after these pass (references in `ref_mdpc/`) |
| `explicit_ion/model/` | rigid-core model (`explicit_ion_model.py`) and stage-2 pair / array run scripts |
| `explicit_ion/model_flex_v1123/` | flexible-core model (unwrapping), pulling, DNA stiffness; `local/` = office PC launchers |
| `explicit_ion/port_check/`, `full_check/` | LAMMPS vs OpenMM port checks (`param_audit.py`, `validate_full.py`) |
| `explicit_ion/stage2/` | pair-PMF inputs (Lin & Zhang Fig. 5 reproduction) |
| `explicit_ion/stiffness_1123/` | G1 bare-DNA stiffness: templates and scripts |
| `explicit_ion/g1_fx/`, `g2_fx/` | plans for G1 force-extension and G2 (Liu 2022 12-mer F-x) |
| `explicit_ion/analysis/` | analysis scripts (WHAM, rule comparison, tails, geometry, ChimeraX renders) |
| `build/` | all-atom tetranucleosome builder (1KX5 template, PyMOL); its helpers are used by `model/build_array.py`; PDB inputs come from RCSB |
| `explicit_ion/lmp_ref/`, `ref/` | authors' reference inputs (third-party, see below) |
| `docs/` | `RESULTS_CONVENTION.md` (where results go), `SEED_NOTES.md` (origin of this tree, known hard-coded paths) |

Results are not stored here. Full outputs stay on each machine; curated results go to Dropbox
`MD nucleosome WT/results/` with a `manifest.json` per run (see `docs/RESULTS_CONVENTION.md`).

## Using it on a machine

1. Host: NVIDIA driver with CUDA >= 13.5, Docker with NVIDIA runtime (Linux: Docker Engine + NVIDIA Container Toolkit; Windows: Docker Desktop on WSL2).
2. `git clone https://github.com/SihNho/CG-Nucleosome` and `docker build -t cgnuc-env:$(cat env/VERSION) env`
3. Run the gates and keep the JSON: `scripts/cgrun.sh --gpu 0 --out <dir> -- python explicit_ion/gates/run_gates.py --tag cgnuc-env:<ver>`
4. Only then start production runs through `scripts/cgrun.sh`.

Paths: every script reads `CG_ROOT` (the image sets `/work/repo`; default `~/md_nucleosome_WT`, the MD PC tree).

## Third-party material (private repository; check licences before making anything public)

- `explicit_ion/lmp_ref/`, `ref/Explicit_Ion_Chromatin/`: from ZhangGroup-MITChemistry/Explicit_Ion_Chromatin @ c38af2f.
- `explicit_ion/analysis/third_party/HullRad.py`: HullRad (Fleming & Fleming).
- x3dna (3DNA v2.4, BSD 3-Clause, licence kept in the submodule): git submodule `ext/x3dna-v2.4`, pinned at
  x3dna-dssr/x3dna-v2.4@43eafa8. Get and build it once per host with `scripts/build_x3dna.sh`, which runs
  `git submodule update --init ext/x3dna-v2.4` and compiles inside the cgnuc-env image (its conda env has gcc/make/ruby).
  `scripts/cgrun.sh` then mounts it at `/opt/x3dna` when no `X3DNA_HOST` or host `/opt/x3dna` is present.
  On a Windows checkout with `core.autocrlf=true`, first run `git -C ext/x3dna-v2.4 config core.autocrlf false` and
  `git -C ext/x3dna-v2.4 rm -rq --cached . && git -C ext/x3dna-v2.4 reset -q --hard`: CRLF line endings break its Ruby scripts (x3dna_utils exits 127).
