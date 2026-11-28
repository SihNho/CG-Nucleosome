"""Our results drawn on Lin & Zhang, eLife 2024 (doi:10.7554/eLife.90073, CC BY 4.0) figure panels.

Pixel -> data calibration comes from the tick marks of the downloaded eLife images
(report/ppt_assets/paper/): Fig. 5C (x ticks 60..140 A at px 336..981; y 0..15 kT at px 1522..1088.5)
and Fig. 5-figure supplement 2A (x 60..140 A at px 318.5..807.5; y 0..400 at px 351.5..54.5).
The paper panel is drawn as the background image with that extent and our data plotted on top.

    python paper_overlay.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(HERE, "report", "ppt_assets")
PAPER = os.path.join(REP, "paper")
DATA = os.path.join(REP, "data_and_figures")
TAILS = os.path.join(HERE, "out", "p601_150Na_2Mg", "tails")
OUT = os.path.join(REP, "compare")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
OURS = "#D98C26"
NWIN = len(pd.read_csv(os.path.join(DATA, "windows.csv")))


def px2data(px0, px1, v0, v1):
    """linear map from pixel to data, given two calibration points"""
    s = (v1 - v0) / (px1 - px0)
    return lambda p: v0 + (p - px0) * s


def overlay(img, crop, fx, fy, ax):
    x0, y0, x1, y1 = crop
    sub = img.crop(crop)
    ax.imshow(sub, extent=(fx(x0), fx(x1), fy(y1), fy(y0)), aspect="auto", zorder=0)
    ax.set_xlim(fx(x0), fx(x1)); ax.set_ylim(fy(y1), fy(y0))
    ax.axis("off")


# --- Fig. 5C: 1D free energy ------------------------------------------------------------
fig5 = Image.open(os.path.join(PAPER, "elife90073_fig5.jpg")).convert("RGB")
fx = px2data(336.0, 981.0, 60.0, 140.0)
fy = px2data(1522.0, 1088.5, 0.0, 15.0)
P = pd.read_csv(os.path.join(DATA, "pmf1d.csv")).dropna(subset=["W_raw_kT"])
fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=200)
overlay(fig5, (0, 940, 1150, 1713), fx, fy, ax)
ax.fill_between(P.r_A, P.W_raw_kT - P.W_raw_sem, P.W_raw_kT + P.W_raw_sem, color=OURS, alpha=0.25, lw=0, zorder=2)
ax.plot(P.r_A, P.W_raw_kT, color=OURS, lw=2.4, zorder=3, label=f"이 계산 (raw, {NWIN}개 창, 40 ns)")
ax.plot(P.r_A, P.W_jac_kT, color=OURS, lw=1.3, ls="--", zorder=3, label="이 계산 (2kT ln r 보정)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
fig.savefig(os.path.join(OUT, "fig5C_overlay.png"), bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# --- Fig. 5B: 2D free energy, side by side in the paper's levels -------------------------
Q = pd.read_csv(os.path.join(DATA, "pmf2d.csv"))
rs, ts = np.sort(Q.r_A.unique()), np.sort(Q.theta_deg.unique())
F = Q.pivot(index="theta_deg", columns="r_A", values="F_raw_kT").reindex(index=ts, columns=rs).values
F = F - np.nanmin(F)
cols = ["#5b6fb5", "#9fb4dd", "#cdd8ee", "#efd4c8", "#f0a080", "#d9574a"]   # paper's 2 kT bands, 0-12
cmap = ListedColormap(cols); norm = BoundaryNorm(np.arange(0, 13, 2), cmap.N)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.05, 1]})
axs[0].imshow(fig5.crop((850, 0, 2000, 940))); axs[0].axis("off")
axs[0].set_title("논문 Fig. 5B (147 bp, 3개 독립 추정)", fontsize=10)
ax = axs[1]
Fm = np.ma.masked_invalid(F)
cs = ax.contourf(rs, ts, np.clip(Fm, 0, 11.99), levels=np.arange(0, 13, 2), cmap=cmap, norm=norm)
ax.contour(rs, ts, Fm, levels=np.arange(2, 13, 2), colors="k", linewidths=0.7)
W = pd.read_csv(os.path.join(DATA, "windows.csv"))
ax.scatter(W.r0_A, W.theta0_deg, s=18, facecolor="white", edgecolor="k", lw=0.8, zorder=4, label="창 중심 (r0, θ0)")
ax.set_xlim(50, 160); ax.set_ylim(0, 180)
ax.set_xlabel("r (Å)"); ax.set_ylabel("θ (도)")
ax.set_title(f"이 계산 (raw, {NWIN}개 창, 40 ns) — 같은 색 구간", fontsize=10)
ax.legend(loc="upper right", fontsize=8, frameon=True)
fig.colorbar(cs, ax=ax, label="자유에너지 (kT)", ticks=range(0, 13, 2))
fig.savefig(os.path.join(OUT, "fig5B_side.png"), bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

# --- Fig. 5-S2A: histone tail - DNA contacts across the pair -----------------------------
s2 = Image.open(os.path.join(PAPER, "elife90073_fig5s2.jpg")).convert("RGB")
fx = px2data(318.5, 807.5, 60.0, 140.0)
fy = px2data(351.5, 54.5, 0.0, 400.0)
C = pd.read_csv(os.path.join(TAILS, "contact_classes.csv")).sort_values("r_mean_A")
fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
overlay(s2, (0, 0, 1034, 425), fx, fy, ax)
ax.errorbar(C.r_mean_A, C["DNA-tail"], yerr=C["DNA-tail_sd"], fmt="o", ms=5, color=OURS, mec="k", mew=0.6,
            elinewidth=1.2, capsize=2, zorder=3, label="이 계산: 꼬리–상대 DNA\n입자쌍 (< 10 Å), 창별 평균 ± 블록 SD")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=9)
fig.savefig(os.path.join(OUT, "fig5S2A_overlay.png"), bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("saved to", OUT)
