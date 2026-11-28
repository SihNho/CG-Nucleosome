"""Figures for tails.py output: contact heat map by window, and per-residue contact profile.

    python tails_plot.py [out/p601_150Na_2Mg/tails]
"""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "p601_150Na_2Mg", "tails")
W = pd.read_csv(os.path.join(D, "tails_windows.csv"))
R = pd.read_csv(os.path.join(D, "tails_residue.csv"))
TAILS = ["H3", "H4", "H2A-N", "H2A-C", "H2B"]
order = W.drop_duplicates("window").sort_values("r_mean_A")
labels = [f"{w}  <r> {r:.0f} Å" for w, r in zip(order.window, order.r_mean_A)]
plt.rcParams.update({"font.size": 9, "font.family": "Malgun Gothic", "axes.unicode_minus": False})

fig, axs = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True, gridspec_kw={"wspace": 0.05})
for ax, col, title in ((axs[0], "oth_dna", "상대 DNA와 접촉"), (axs[1], "oth_patch", "상대 산성 패치와 접촉")):
    M = np.array([[W[(W.window == w) & (W["tail"] == t)][col].iloc[0] for t in TAILS] for w in order.window])
    im = ax.imshow(M, vmin=0, vmax=0.6, cmap="Blues", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.35 else "#222")
    ax.set_xticks(range(len(TAILS)), TAILS); ax.set_title(title)
    ax.tick_params(length=0)
axs[0].set_yticks(range(len(labels)), labels)
fig.colorbar(im, ax=axs, shrink=0.6, label="프레임 비율 (꼬리 4개 평균, 숫자는 %)")
fig.savefig(os.path.join(D, "tails_contact_map.png"), dpi=200, bbox_inches="tight")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
off = {"H3": 0, "H4": 0}
for ax, t in zip(axs, ("H4", "H3")):
    for w, c in (("r60_t0", "#1F6F8B"), ("r80_t0", "#D98C26"), ("r130_t0", "#B3261E"), ("r120_t0", "#888888")):
        s = R[(R.window == w) & (R["tail"] == t)]
        ax.plot(s.bead + off[t], 100 * s.oth_contact, color=c, lw=1.6, label=w)
    ax.set_title(f"{t} N말단 꼬리: 잔기별 상대 뉴클레오솜 접촉"); ax.set_xlabel("잔기 번호")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("% 프레임 (꼬리 4개 평균)"); axs[0].legend(frameon=False)
fig.savefig(os.path.join(D, "tails_residue_profile.png"), dpi=200, bbox_inches="tight")
print("saved")
