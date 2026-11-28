# Local short tests: flexible-core explicit-ion model (2026-11-17, RTX 2070 SUPER, OpenCL, mixed precision)

Conditions: 150 mM NaCl + 2 mM MgCl2, 300 K, Langevin 0.1/ps, 10 fs.

Inputs:
- Nucleosome 5 of `array/n12_l20_twostart_pair` with ±20 bp flanks (187 bp).
- DNA template from `array/n12_l20_Mg1mM/run1/cg_dna_template.pdb`.
- Pair-coefficient file downloaded from the authors' repo at commit c38af2f (57,723 bytes).
- OpenABC tail definition. The authors' group file was not available on this PC; the MD PC uses it.

## 1. Finite-difference force check (`fd_check.json`)
- Setup: 8503 particles, 30×30×40 nm box, after minimisation. Reference platform, double precision, h = 1e-5 nm. The pulling force was on at 10 pN.
- Sample: 3 particles each from 9 classes (core CA, tail CA, DNA P/S/base, pulled end, Na, Mg, Cl), checked in every force group (0–16 and 20).
- Result: the largest relative error was **4.2e-6** (PME group 16, on ions), and there were **no non-finite forces**. Analytic forces match the energy everywhere, including the new dihedral and native-contact terms and the pulling term.
- Native-contact energy at the minimum: −1373 kcal/mol (2305 pairs × 2.5 kJ/mol, so the contacts sit at their native distances).

## 2. Zero-force stability, mononucleosome (`mono_free_*`)
- Setup: 13,663 particles, 40 nm cube, 10 ns at about 460 ns/day.

| interval | wrapped span (mean ± sd, min) | first wrapped bp / bp from end 2 | dimer–tetramer (mean, max) |
|---|---|---|---|
| 0–2 ns | 137 ± 4 bp (min 120) | 22 / 28 | 2.50 / 2.51 nm (max 2.60) |
| 2–5 ns | 138 ± 5 bp (min 112) | 23 / 26 | 2.50 / 2.51 nm (max 2.61) |
| 5–10 ns | 142 ± 4 bp (min 130) | 21 / 25 | 2.50 / 2.51 nm (max 2.62) |

- On the crystal the span is 143 bp, with flanks of 22 and 22 bp.
- The nucleosome stays wrapped without a rigid body and without added histone–DNA attraction. Only the ends breathe, by about 5–10 bp. The octamer stays intact.
- Tail partners (fraction of tail residues, 10 ns mean; categories are nucleosomal DNA / linker or unwrapped DNA / core / none):

| tail | nucleosomal DNA | linker or unwrapped DNA | core | none |
|---|---|---|---|---|
| H4 | 0.20–0.27 | 0.17–0.20 | 0.13–0.15 | about 0.44 |
| H3 | 0.11–0.12 | 0.35–0.36 | 0.05 | about 0.47 |
| H2A N | 0.22–0.26 | 0.25–0.27 | 0.16 | about 0.35 |
| H2A C | 0.12–0.19 | 0.28 | 0.21–0.23 | about 0.35 |
| H2B | 0.18–0.20 | 0.32–0.36 | 0.11–0.12 | about 0.35 |

  The H3 tail lies mostly on the flanking linker, as it exits there.
- Caveat: 10 ns says nothing about slow spontaneous unwrapping. Stage B on the MD PC repeats this for 20 ns.

## 3. Bare-DNA stiffness, 120 bp (`bare120_*`)
- Setup: 23,515 particles, 50 nm cube, 8 ns, started straight. The first 1 ns was discarded.
- Tangent correlation of the helical axis (10-bp running mean, 10 bp trimmed at each end):

| fit range | Lp | 3 blocks |
|---|---|---|
| s ≤ 15 nm | 81 nm | 163 / 66 / 61 |
| s ≤ 20 nm | 103 nm | 249 / 84 / 74 |

  The first block is still relaxing from the straight start, so it is inflated.
- Mean squared end-to-end distance, WLC with L = 39.4 nm:

| window | R | Lp |
|---|---|---|
| 1–3 ns | 37.6 nm | 141 nm |
| 3–5.5 ns | 36.4 nm | 80 nm |
| 5.5–8 ns | 36.4 nm | 80 nm |

  Lp = 50 nm would give R = 34.8 nm.
- **Provisional Lp ≈ 60–80 nm**, stiffer than the experimental 45–50 nm and the 3SPN.2C/DH value (about 50 nm).
- This number is not yet reliable:
  - 120 bp is shorter than Lp, so it is weakly constrained.
  - The relaxation from the straight start is not fully over.
- If it holds up, possible causes are the explicit-ion screening near DNA (dielectric 78 everywhere except ion–phosphate pairs) and the authors' P–P LJ.
- **Stage A on the MD PC settles it:** 150 bp free for 50 ns, plus 200 bp force clamps at 0.5–10 pN, compared with the WLC fit to the MT DNA-only curve.
- A stiffer DNA would make unwrapping easier, so rip forces should be read against this number.

## Fixes made during the tests
- `wrapped_summary` changed from "largest run after filling gaps ≤ 8 bp" to "span between the outermost supported contacts". The old definition split on internal gaps and gave spurious 30–80 bp drops. `analyze_pull.py` recomputes the span from `bound.u8`.
- Free mode no longer applies the extension stop, which ended the straight bare-DNA run at its first step.
- OpenABC SMOG parsing failed under pandas 3. The fix sets float mass and charge columns, which is harmless on the MD PC.
