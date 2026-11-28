"""Figures for tails_detail.py output (report tab 'histone tails').

    python tails_figs.py
writes into out/p601_150Na_2Mg/tails/:
  tail_density.png      where the tail beads sit around their own core (rho, z), far vs contact windows
  tail_own_site.png     where on its own DNA each tail binds (bp from the dyad)
  contact_classes.png   inter-nucleosome contact pairs by class, per window (ordered by <r>)
  tail_partner_site.png where on the partner DNA the tails land (bp from the dyad)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "p601_150Na_2Mg", "tails")
TAILS = ["H3", "H4", "H2A-N", "H2A-C", "H2B"]
TCOL = {"H3": "#2B6CB0", "H4": "#C0392B", "H2A-N": "#2D7A46", "H2A-C": "#8E44AD", "H2B": "#D98C26"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False})

# 1. density in the own-core frame
Z = np.load(os.path.join(D, "tail_density.npz"))
rb, zb = Z["rho_bins"], Z["z_bins"]
fig, axs = plt.subplots(2, 5, figsize=(12.5, 5.4), sharex=True, sharey=True)
for row, grp, lab in ((0, "far", "떨어진 창 (<r> > 115 Å)"), (1, "near", "접촉 창 (<r> < 80 Å)")):
    for col, n in enumerate(TAILS):
        H = Z[f"{grp}_{n}"]
        H = H / H.sum() if H.sum() else H
        ax = axs[row, col]
        ax.pcolormesh(rb, zb, H.T, cmap="Greys", vmin=0, vmax=np.percentile(H[H > 0], 99) if (H > 0).any() else 1)
        # schematic of the core cylinder and the DNA gyres (radius ~42 A, half height ~ 28 A)
        ax.add_patch(plt.Rectangle((0, -20), 33, 40, fill=False, ec="#888", lw=0.8, ls=":"))
        ax.add_patch(plt.Rectangle((37, -28), 14, 56, fill=False, ec="#888", lw=0.8, ls="--"))
        if row == 0:
            ax.set_title(n, color=TCOL[n], fontweight="bold")
        if col == 0:
            ax.set_ylabel(f"{lab}\nz: 원판 법선 방향 (Å)")
        if row == 1:
            ax.set_xlabel("ρ: 원판 축에서 거리 (Å)")
fig.text(0.5, -0.02, "점선 상자: 히스톤 코어, 파선 상자: 감긴 DNA (대략 위치). 꼬리 입자 분포, 뉴클레오솜 2개 × 사본 2개 합산.",
         ha="center", fontsize=8.5, color="#555")
fig.tight_layout()
fig.savefig(os.path.join(D, "tail_density.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# 2. own DNA binding site
O = pd.read_csv(os.path.join(D, "own_dna_site.csv"))
far = O[O.window.isin(["r120_t0", "r120_t90", "r130_t90"])]
fig, ax = plt.subplots(figsize=(7.6, 3.2))
bp = np.arange(75)
for n in TAILS:
    y = far[far["tail"] == n][[f"bp{b}" for b in bp]].mean().values
    ax.plot(bp / 10.2, y / 4, color=TCOL[n], lw=1.8, label=n)   # per tail copy (4 copies)
ax.set_xlabel("자기 DNA에서의 위치: 다이애드로부터 |SHL| (bp ÷ 10.2)")
ax.set_ylabel("꼬리 1개당 닿은 DNA 입자 수")
ax.axvspan(6.2, 7.3, color="#eee", zorder=0); ax.text(6.75, ax.get_ylim()[1] * 0.92, "DNA 말단\n(10 bp)", ha="center", fontsize=8, color="#666")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
ax.set_xlim(0, 7.3)
fig.savefig(os.path.join(D, "tail_own_site.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# 3. contact classes per window
C = pd.read_csv(os.path.join(D, "contact_classes.csv")).sort_values("r_mean_A")
cls = [("DNA-tail", "꼬리 → 상대 DNA", "#2B6CB0"), ("DNA-core", "코어 ↔ 상대 DNA", "#7FA7D4"),
       ("core-tail", "꼬리 → 상대 코어", "#C0392B"), ("tail-tail", "꼬리 ↔ 꼬리", "#E8A09A"),
       ("core-core", "코어 ↔ 코어", "#6B6B6B"), ("DNA-DNA", "DNA ↔ DNA", "#D98C26")]
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(C)); bottom = np.zeros(len(C))
for c, lab, col in cls:
    ax.bar(x, C[c], bottom=bottom, color=col, label=lab, width=0.78)
    bottom += C[c].values
ax.set_xticks(x, [f"{w}\n{r:.0f} Å" for w, r in zip(C.window, C.r_mean_A)], fontsize=7.5, rotation=0)
ax.set_ylabel("두 뉴클레오솜 사이 입자쌍 (< 10 Å)\n프레임 평균")
ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=8.5)
ax.set_xlim(-0.6, len(C) - 0.4)
fig.savefig(os.path.join(D, "contact_classes.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# 4. where tails land on the partner DNA
PS = pd.read_csv(os.path.join(D, "partner_dna_site.csv"))
near = PS[PS.window.isin(C[C.r_mean_A < 80].window)]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, sub, ttl in ((axs[0], near, "접촉 창 (<r> < 80 Å) 평균"), (axs[1], PS[PS.window == "r130_t0"], "r130_t0 (갇힘)")):
    for n in TAILS:
        y = sub[sub["tail"] == n][[f"bp{b}" for b in bp]].mean().values
        ax.plot(bp / 10.2, y, color=TCOL[n], lw=1.8, label=n)
    ax.axvspan(6.2, 7.3, color="#eee", zorder=0)
    ax.set_title(ttl); ax.set_xlim(0, 7.3)
    ax.set_xlabel("상대 DNA에서의 위치: 다이애드로부터 |SHL|")
axs[0].set_ylabel("꼬리–상대 DNA 입자쌍\n(프레임 평균, 사본 4개 합)")
axs[0].legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(1.05, 1.25))
fig.savefig(os.path.join(D, "tail_partner_site.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved")
