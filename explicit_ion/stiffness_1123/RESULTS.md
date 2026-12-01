# DNA 강성 시험 결과 (2026-11-24, MD PC)

조건: 자유 150 bp bare DNA(601 서열 일부, 어레이 템플릿 bp 100–249), 150 mM Na + 2 mM Mg, 70 nm 상자, 300 K, Langevin 0.1/ps, 10 fs, seed 1. 실행 `stiff_run.sh`, 분석 `stiff_lp.sh`.

## Lp (굽힘)

| 계산 | 템플릿 + 규칙 | 분석 구간 | R² 맞춤 Lp (5블록 SEM) | 5블록 값 | 앞/뒤 절반 | 접선 상관 s ≤ 15 nm | 접선 상관 s ≤ 30 nm (3블록) |
|---|---|---|---|---|---|---|---|
| 3080 `bare150_authorsTpl_lammpsRules` | 저자 + 저자 | 5–150 ns (145 ns) | **74 ± 12 nm** | 89, 56, 74, 119, 57 | 68 / 81 | 70 nm | 81 nm (67, 109, 78) |
| 3060 `bare150_openabcTpl_lammpsRules` (23 ns에서 중지) | OpenABC + 저자 | 5–23 ns (18 ns) | 96 ± 57 nm | 112, 162, 38, 89, 369 | 99 / 93 | 98 nm | 107 nm (199, 46, 278) |
| 사무실 PC local run (그쪽 보고) | OpenABC + OpenABC | 50 ns | 67 ± 7 nm | 54–93 | – | 66 nm | – |

- R² 맞춤: `lp_robust.py --skip-ns 5 --trim 5 --kmin 10 --blocks 5` (사무실 PC 보고와 같은 스크립트·기본값). 앞/뒤 절반은 `--blocks 2`.
- 접선 상관: `dna_stiffness.py --free --skip-ns 5 --smax 30`. G1의 "짧은 거리 접선 상관 66 nm"은 lp_robust의 s ≤ 15 nm 값에 해당.
- 3060 18 ns 값은 블록이 38–369 nm로 흩어져 쓸 수 없음.

## 비틀림 (내가 새로 쓴 `twist_stiff.py`, 검증 안 됨)

| 계산 | 평균 step twist | step twist SD | C (Var 총 비틀림 = k h / C, k = 5–40) | 5블록 | 절반 |
|---|---|---|---|---|---|
| 3080 | 34.0° | 2.2° | 296 ± 4 nm | 288–311 | 296 / 296 |
| 3060 (18 ns) | 34.1° | 2.2° | 300 ± 28 nm | 230–375 | 317 / 286 |

- step = S(가닥 1)→S(가닥 2) 벡터를 국소 축(±6 bp bp 중심)에 수직으로 투영해 잰 각. 실험 C는 약 75–110 nm. 이 정의(당 기준점)로 잰 값이 실험 정의와 같은 양인지 확인 안 됨. G1에는 아직 적용 안 함.

## 파일
각 계산 폴더에 `macro.f32`(DNA CG 좌표, float32, 프레임 × 898 × 3 nm, 0.1 ns 간격), `cg_macro.pdb`(원자 순서), `setup.json`, `obs.csv`, `run.log`, `provenance/`. 분석 결과는 `analysis/<계산>/`. 체크포인트(state.chk)는 MD PC에만 있음.
