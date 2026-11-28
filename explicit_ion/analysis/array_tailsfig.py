"""Figure of tail contributions in the 12-mer array (from array_tails.py outputs).
    python array_tailsfig.py <out dir> <png>
Left: fraction of time one tail (per type, 24 copies) touches an i+-1 or i+-2 partner (tails_by_type.csv).
Right: per i,i+-2 pair, mean bead-pair contacts split into core-partner DNA, tails by type, core-core
(pair_components.csv). DNA-DNA (<5 per pair) is left out.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
d, png = sys.argv[1], sys.argv[2]
T = pd.read_csv(f"{d}/tails_by_type.csv").set_index("tail")
P = pd.read_csv(f"{d}/pair_components.csv")
P = P[P.sep == 2].sort_values("i")
order = ["H3", "H2A-N", "H4", "H2A-C", "H2B"]
lab = {"H3": "H3", "H2A-N": "H2A N", "H4": "H4", "H2A-C": "H2A C", "H2B": "H2B"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw=dict(width_ratios=[1, 1.35]))
x = range(len(order)); w = 0.38
a1.bar([i - w / 2 for i in x], [T.loc[t, "oth_any_s1"] for t in order], w, color="#4d6b8f", label="i, i±1")
a1.bar([i + w / 2 for i in x], [T.loc[t, "oth_any_s2"] for t in order], w, color="#d95f0e", label="i, i±2")
a1.set_xticks(list(x)); a1.set_xticklabels([lab[t] for t in order])
a1.set_ylabel("상대에 닿은 시간 비율"); a1.set_title("꼬리 종류별 (꼬리 하나 기준)", fontsize=10)
a1.legend(frameon=False, fontsize=9); a1.spines[["top", "right"]].set_visible(False)
parts = [("core-DNA", "코어–상대 DNA", "#a0a0a0"), ("by_H2A-N", "H2A N", "#2e8b57"), ("by_H4", "H4", "#c03535"),
         ("by_H3", "H3", "#2b6cb0"), ("by_H2A-C", "H2A C", "#8e44ad"), ("by_H2B", "H2B", "#d99a26"),
         ("core-core", "코어–코어", "#262626")]
y = list(range(len(P)))[::-1]
left = [0.0] * len(P)
for col, name, c in parts:
    v = P[col].values if col in P else [0] * len(P)
    a2.barh(y, v, left=left, color=c, label=name, height=0.72)
    left = [l + vv for l, vv in zip(left, v)]
a2.set_yticks(y); a2.set_yticklabels([f"{i}–{j}" for i, j in zip(P.i, P.j)])
a2.set_xlabel("입자쌍 수 (프레임 평균)"); a2.set_title("i, i±2 쌍을 이루는 접촉 (꼬리는 종류별)", fontsize=10)
a2.spines[["top", "right"]].set_visible(False)
a2.legend(ncol=4, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
fig.tight_layout(); fig.savefig(png, dpi=150); print("wrote", png)
