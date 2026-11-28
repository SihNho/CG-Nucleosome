# MD PC: flexible-core pulling batch

These runs are started only by the user, in the MD PC session ("Goal 한번 읽어볼래"). This file just lists what
to say there. Nothing here stops or changes the runs already going.

## Message to paste into the MD PC session
(Fill in the GPU number and stages. Each stage can go on a GPU that is free.)

```
Please run the flexible-core pulling batch from explicit_ion/model_flex.
1. Copy the Dropbox folder explicit_ion/model_flex to ~/md_nucleosome_WT/explicit_ion/model_flex
   (copy only; do not touch explicit_ion/model or any running output).
2. Check that these inputs exist:
   ~/md_nucleosome_WT/explicit_ion/lmp_ref/forcefield/proteinDna_pairCoeff.in_ppmj_ions_nopdnalj
   ~/md_nucleosome_WT/explicit_ion/lmp_ref/groupsDefinition/group_rigid_innerlayer.txt
   ~/md_nucleosome_WT/explicit_ion/array/n12_l20_tw34.3/dna.pdb and prot_5.pdb
   ~/md_nucleosome_WT/explicit_ion/array/n12_l20_Mg1mM/run1/cg_dna_template.pdb
3. On GPU <N>, in order: bash model_flex/md_pc/run_batch.sh A <N>, then B. Report the stage A Lp and the stage B
   result, then wait for the go-ahead before C and D
   (output in ~/md_nucleosome_WT/explicit_ion/flex_runs/<run>/).
4. Copy flex_runs to Dropbox explicit_ion/flex_runs every 25 ns with the same robocopy watcher method as before.
   Only obs.csv, bound.u8, setup.json, run.log, fd_check.json, cg_macro.pdb are needed often; macro.f32 can go in blocks.
5. If mono_fdcheck reports non-finite forces or an overall max error above 1e-3, or mono_free loses more than
   20 bp of wrapping, stop after stage B and report.
```

## Local test status (2026-11-17, tests/RESULTS.md)
- Force check passed: max relative error 4e-6, no non-finite forces.
- The mononucleosome stays wrapped at zero force for 10 ns (span 142 ± 4 bp vs 143 crystal), and the octamer stays intact.
- Bare-DNA Lp is provisionally 60–80 nm (stiffer than 50) from a short 120 bp, 8 ns run. Stage A decides it. Recommended
  order: A and B first, look at Lp, then C and D. If Lp is clearly above 60 nm, fixing DNA stiffness comes before
  interpreting rip forces.

## What each stage does (150 mM NaCl + 2 mM MgCl2, 300 K, 10 fs, Langevin 0.1/ps)
| stage | runs | system | length |
|---|---|---|---|
| A | bare150_free | 150 bp bare DNA, free, 70 nm cube (about 62k particles) | 50 ns |
| A | bare200_F{0.5,1,2,5,10} | 200 bp bare DNA, force clamp, 30×30×80 nm | 20 ns each |
| B | mono_fdcheck | finite-difference force check (Reference platform), then exit | minutes |
| B | mono_free | 187 bp mononucleosome (147 + 20 + 20), zero force, 40 nm cube | 20 ns |
| C | mono_clamp_F{2,4,6,8,10,12} | force clamp along z, 30×30×80 nm (about 15k particles) | 100 ns each, stops at 95% contour |
| D | mono_vel0.5_s{1,2}, mono_ramp0.3_s{1,2} | constant velocity 0.5 nm/ns (k 10 pN/nm); ramp 0→30 pN at 0.3 pN/ns | 120 / 100 ns |

Rough time on one GPU: on the local 2070 SUPER (OpenCL) the 13.7k-particle zero-force run went at about
500 ns/day. The 3080 should give about 1000 ns/day for C and D, so C is about 0.6 day and D about 0.45 day.
A is about 0.3 day, mostly bare150_free.

## Inputs used on the MD PC (in run_batch.sh)
- Nucleosome 5 of `array/n12_l20_tw34.3` (straight 20 bp linkers, from build_array.py) with ±20 bp. The local
  test used `array/n12_l20_twostart_pair`, whose linkers are bent differently. The core and sequence are the same.
- DNA template from `array/n12_l20_Mg1mM/run1/cg_dna_template.pdb`, the x3dna template of the same sequence, so
  no new x3dna build is needed.
- Tails from the authors' group file.

## Analysis (local or MD PC, once the data are in Dropbox)
```
python model_flex/analyze_pull.py flex_runs/mono_clamp_F* flex_runs/mono_vel* flex_runs/mono_ramp* flex_runs/mono_free --out flex_runs/analysis --tails
python model_flex/dna_stiffness.py --free flex_runs/bare150_free --clamp flex_runs/bare200_F* --out flex_runs/analysis/dna
```
Compare with: rips at about 3 pN (outer turn) and 8–9 pN (inner turn) (Mihardja 2006), and with Lequieu 2016. The
simulated pulling is about 10^9× faster than the MT ramp, so rip forces from D are upper bounds. C (clamp)
is the closer comparison: look for the lowest force that unwraps the outer turn within 100 ns.
