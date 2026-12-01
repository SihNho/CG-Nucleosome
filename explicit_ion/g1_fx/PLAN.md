# DNA stiffness check 보강: 맨 DNA force-extension으로 Lp 확인 (계획, 2026-11-24)

## 왜 하는가

요동 방식 Lp(힘 없이 150 bp가 스스로 휘는 정도)는 두 독립 분석에서 75–85 nm였다. 목표 45–55 nm보다 뻣뻣하다.
- MD PC `lp_robust.py`: 74 ± 12 nm
- 이 세션 `analysis/lp_independent.py`: 82 ± 11 nm (접선 83, 소각 87)

실험의 약 50 nm는 대부분 F-x를 WLC에 맞춘 값이다. 우리가 비교할 데이터도 MT F-x다. 그래서 같은 방식으로 한 번 더 재서 두 가지를 가린다.
1. 이 모델의 DNA가 실험 방식으로 재도 뻣뻣한가 (모델 문제)
2. 아니면 150 bp 요동 방식에서만 크게 나오는가 (길이·방법 문제. 150 bp = 51 nm < Lp라 Lp가 약하게 정해짐)

## 판정 기준 (계산 전에 고정)

| F-x Lp | 판정 | 다음 |
|---|---|---|
| 40–60 nm | DNA stiffness check 통과. 요동 값과의 차이는 짧은 사슬·방법 탓으로 기록 | 12-mer force–extension 진행 |
| 60–70 nm | 경계. 약 1.3배 뻣뻣함을 한계로 명시 | 사용자와 결정 |
| > 70 nm, 요동 값과 일치 | 모델 DNA가 뻣뻣함 확정 | 아래 "실패하면" |

함께 보는 값:
- 신장 탄성 S: 5–10 pN 구간 extensible WLC. 실험 약 1000–1500 pN. 이 힘 범위에서는 약하게만 정해지므로 참고값
- 같은 계산의 F = 0 창에서 구한 요동 Lp. 600 bp에서도 75–85 nm가 나오는지

## 계

- DNA: 맨 DNA 600 bp (윤곽 약 200 nm, 600 × 0.333 nm, Lp의 2.5배 이상)
  - 서열: n12_l20 배열 템플릿에서 잘라 씀 (`--bare 600 --bare-start <정할 값>`). 150 bp 시험과 같은 원천
  - 템플릿: 저자 염기 단계 표(`stiff_tpl.py`로 600 bp용 생성), 규칙 `lammps`. 지금 본 계산의 선택과 같음
- 이온: 150 mM NaCl + 2 mM MgCl2. MT 버퍼 조성은 아직 모름("Standard Buffer"). 확인되면 맞춤
- 300 K, Langevin 0.1/ps, 10 fs, PME. 150 bp 시험과 같음

## 당기기 방식

`model_flex/pull_mono.py --mode clamp` (일정한 힘, E = −F(z2 − z1)). 코드 변경 없이 가능.
- 끝 1은 고정 스프링(ka), 끝 2는 옆 방향 스프링(kxy 0.5 pN/nm)
- 상자: 40 × 40 × 235 nm (z = 윤곽 약 200 nm × 1.05 + 여유)
- 힘: 0.5, 1, 2, 3, 5, 7, 10 pN (7점)과 F = 0 한 점
  - 0.5 pN 아래는 사슬이 옆으로 많이 퍼져(kT/F > 8 nm) 40 nm 상자에서 주기 영상과 닿을 위험이 있다. 0.2–0.3 pN은 50 nm 상자로 따로 돌리는 선택지로 둔다
- 힘마다 60 ns, 처음 10 ns 버림. 신장 자기상관 시간을 보고 부족하면 늘림
- 맞춤:
  - Marko–Siggia 보간식, 윤곽 고정(0.333 nm/bp)과 자유 두 가지
  - 0.5–5 pN만 쓴 값과 전 구간 값 비교
  - 600 bp는 유한 길이 보정이 몇 % 수준이므로, 유한 WLC 식으로도 확인
  - 오차는 시간 블록(3블록)

## 비용 (3080 한 대, 3060 사용 불가)

- 입자 수 약 70k (150 bp 시험 63.8k, 상자 부피 비례). 약 480 ns/일 예상
- 8점 × 60 ns ≈ 480 ns → 약 1일
- 50 nm 상자 저힘 2점을 더하면 약 0.5일 추가

## 실험 비교 데이터 (11/24 "WT 조건 실험 결과 분석" 세션 답)

- 실험 DNA에 Lp·Lc·S를 맞춘 표는 없다. 원자료만 있다(LabVIEW, F:\Dropbox\Data\MT\). 아직 아무도 분석하지 않았다.
  - 가장 최근: "20261020/20261021 Kimlab - 50 bp 16X DNA only_Bead comparison"
  - 그 밖에 2024–25 "DNA control", "80bp DNA for force calibration", "16X 50bp WT_HEPES KCl MgCl2\BareDNA", 2022 Bare DNA(Origin 파일)
- 힘 보정 eWLC는 baseline(dC)만 보정하고 Lp는 맞추지 않는다.
- MT 분석 코드(V6 MT6WLC.m)의 식은 Odijk형 고힘 eWLC다: z = Lc(1 − ½√(kT/(F·Lp)) + F/S), Lc = bp × 0.34 nm, kT = 4.047 pN·nm(20 °C). 맞춤 범위는 1–10 pN.
- Meng stacking 맞춤(MT6StackModel)은 DNA를 Lp 50 nm, S 1200 pN으로 고정한다.
- 버퍼 조성은 기록이 없다. 폴더명에는 "HEPES KCl MgCl2", "MgCl2", "TE"가 나온다. 사용자 확인이 필요하다.

그래서 시뮬레이션 F-x 맞춤에는 Marko–Siggia와 함께 위 Odijk 식을 1–10 pN 범위로도 적용해 실험 분석과 같은 식의 값을 낸다. 비교 기준은 문헌값(약 45–50 nm)과 MT 코드의 고정값 50 nm다.

### 실험 lambda DNA 맞춤 (11/24, `lambda_mt_fit.py`)

힘 보정용 lambda DNA trace(Kimlab 2025-09-29 Batch2, 90 Hz와 150 Hz 각 1 bead)를 맞췄다. Z는 0.88 보정과 기준 bead 빼기가 이미 된 값이다. 자석을 멀리 뗀 plateau에서도 사슬이 표면에서 약 1 µm 떠 있어 절대 0점이 없으므로 오프셋 z0를 자유로 둔다. Lc는 48502 bp × 0.34 nm로 고정. 150 Hz bead는 18.7 pN에서 503 nm 점프가 있어 그 아래(≤ 16.8 pN)만 썼다.

| bead | 식 | 1–10 pN | 1–50 pN | 3–50 pN |
|---|---|---|---|---|
| 90 Hz | Odijk | 27 ± 2 | 40 ± 3 | 44 ± 4 |
| 90 Hz | Marko–Siggia | 31 ± 2 | 42 ± 3 | 45 ± 4 |
| 150 Hz | Odijk | 35 ± 0.3 | 40 ± 2 | 45 ± 3 |
| 150 Hz | Marko–Siggia | 39 ± 1 | 43 ± 2 | 47 ± 3 |

- 실험 Lp는 약 40–47 nm(3 pN 이상 포함 범위), 1–10 pN만 쓰면 27–39 nm. 문헌 약 50 nm보다 조금 낮다. 2–7 pN 힘 오차 15–20%가 Lp에 거의 같은 비율로 들어가므로 이 정도 차이는 보정 오차 범위다.
- S는 90 Hz 약 620 pN(1–50 pN에서 rms 45 nm로 맞춤이 나쁨), 150 Hz 약 1000 pN.
- 1–10 pN 범위는 점 5개에 매개변수 3개(z0, Lp, S)라 약하게 정해진다.
- 결론: 우리 장비의 lambda DNA는 약 40–47 nm로, 모델의 요동 Lp 75–85 nm와는 분명히 다르다. DNA stiffness check 판정 기준(40–60 통과)은 그대로 둔다. 시뮬레이션 F-x도 같은 오프셋 자유·같은 범위 조합으로 맞춰 나란히 비교한다.

주의: 12-mer force–extension 등에서 시뮬레이션 배열 F-x를 Meng 식으로 맞출 때 DNA Lp를 50 nm로 고정하면, 모델 DNA가 뻣뻣한 효과(약 80 nm)가 ΔG1, ΔG2, k로 흡수된다. 모델 자신의 F-x Lp를 넣어 맞추고, 50 nm 고정값과도 함께 보고한다.

## 실패하면 (Lp > 70 nm 확정)

1. 원 논문 확인: Lin & Zhang 2024와 3SPN.2C 원 논문이 이 이온 조건에서 Lp를 보고했는지. 저자 모델 자체 성질이면 "모델 한계"로 명시
2. 영향 평가: 쌍 PMF(링커 없음, 바깥 DNA 짧음)보다 배열과 F-x(12-mer force–extension, 링커 20/50 bp)에 영향이 큼
3. 선택지
   - 뻣뻣함을 한계로 두고 결론이 그 범위에서 유지되는지 보는 브래킷 방어
   - DNA 굽힘 항을 조정해 Lp를 맞춤. 저자 모델에서 벗어나므로 다시 검증 필요

## 순서 제안

F-x(약 1일)를 rules `lammps` pair PMF 60 ns 연장(약 2일)보다 먼저 돌린다. 연장은 DNA 강성과 거의 무관하지만, 12-mer force–extension으로 갈지는 이 결과로 정해진다. 실행은 사용자가 MD PC 세션에 직접 지시한다.
