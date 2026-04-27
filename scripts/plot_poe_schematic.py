"""
Schematic: Two concept experts feeding into one composed guidance field (PoE).
Slide 2 — Motivation from compositional diffusion.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# ---------- colour palette ----------
BG       = "#0d1117"
EXPERT1  = "#4C9BE8"   # blue
EXPERT2  = "#E87C4C"   # orange
COMPOSED = "#7CE87C"   # green
ARROW    = "#cccccc"
TEXT     = "#f0f0f0"
SUBTLE   = "#888888"
MATH     = "#e0e0e0"

fig, ax = plt.subplots(figsize=(10, 5.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.5)
ax.axis("off")

# ── helpers ──────────────────────────────────────────────────────────────────
def rounded_box(ax, cx, cy, w, h, color, label_top, label_math, alpha=0.18):
    box = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.12", linewidth=2,
        edgecolor=color, facecolor=color, alpha=alpha
    )
    ax.add_patch(box)
    ax.text(cx, cy + 0.18, label_top, ha="center", va="center",
            color=color, fontsize=11, fontweight="bold", fontfamily="DejaVu Sans")
    ax.text(cx, cy - 0.28, label_math, ha="center", va="center",
            color=MATH, fontsize=10, fontfamily="DejaVu Sans", style="italic")

def arrow(ax, x0, y0, x1, y1, color=ARROW):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.8, mutation_scale=18))

# ── noisy state x_t (left) ───────────────────────────────────────────────────
ax.text(1.0, 4.7, "noisy state", ha="center", va="center",
        color=SUBTLE, fontsize=9)
ax.text(1.0, 4.3, r"$x_t$", ha="center", va="center",
        color=TEXT, fontsize=20, style="italic")

# circle for x_t
circle = plt.Circle((1.0, 3.85), 0.38, color=TEXT, fill=False, lw=1.5, alpha=0.5)
ax.add_patch(circle)

# ── arrows from x_t to experts ───────────────────────────────────────────────
arrow(ax, 1.38, 4.1, 3.1, 4.55)
arrow(ax, 1.38, 3.6, 3.1, 3.05)

# ── Expert 1 box ─────────────────────────────────────────────────────────────
rounded_box(ax, 3.9, 4.6, 2.0, 0.9, EXPERT1,
            "Expert 1  (concept $c_1$)",
            r"$s_t(x_t;\,c_1) = \nabla_{x_t} \log p_t(x_t \mid c_1)$")

# ── Expert 2 box ─────────────────────────────────────────────────────────────
rounded_box(ax, 3.9, 3.0, 2.0, 0.9, EXPERT2,
            "Expert 2  (concept $c_2$)",
            r"$s_t(x_t;\,c_2) = \nabla_{x_t} \log p_t(x_t \mid c_2)$")

# ── arrows from experts to combiner ──────────────────────────────────────────
arrow(ax, 4.9, 4.6, 6.35, 4.0)
arrow(ax, 4.9, 3.0, 6.35, 3.6)

# ── combiner circle ──────────────────────────────────────────────────────────
comb_x, comb_y = 6.7, 3.8
combiner = plt.Circle((comb_x, comb_y), 0.42, color="#cccccc",
                       fill=True, facecolor="#1e2530", lw=1.8)
ax.add_patch(combiner)
ax.text(comb_x, comb_y, "+", ha="center", va="center",
        color=TEXT, fontsize=22, fontweight="bold")
ax.text(comb_x, comb_y - 0.72, "PoE\ncombiner", ha="center", va="center",
        color=SUBTLE, fontsize=8, linespacing=1.4)

# ── arrow to composed score ───────────────────────────────────────────────────
arrow(ax, 7.14, 3.8, 8.2, 3.8)

# ── Composed guidance box ────────────────────────────────────────────────────
comp_cx = 9.1
box2 = FancyBboxPatch(
    (comp_cx - 0.8, 3.8 - 0.72), 1.6, 1.44,
    boxstyle="round,pad=0.12", linewidth=2,
    edgecolor=COMPOSED, facecolor=COMPOSED, alpha=0.18
)
ax.add_patch(box2)
ax.text(comp_cx, 4.22, "Composed", ha="center", va="center",
        color=COMPOSED, fontsize=10, fontweight="bold")
ax.text(comp_cx, 3.92, "guidance field", ha="center", va="center",
        color=COMPOSED, fontsize=9)
ax.text(comp_cx, 3.55, r"$s_t^{\rm PoE}(x_t)$", ha="center", va="center",
        color=MATH, fontsize=10, style="italic")

# ── PoE equation at bottom ────────────────────────────────────────────────────
eq_y = 2.0
ax.text(5.0, eq_y + 0.42, "Product-of-Experts (PoE) composition:", ha="center",
        color=SUBTLE, fontsize=9)
ax.text(5.0, eq_y - 0.1,
        r"$s_t^{\rm PoE}(x_t) \;:=\; \nabla_{x_t} \log "
        r"\dfrac{p_t(x_t \mid c_1)\,p_t(x_t \mid c_2)}{p_t(x_t)}$",
        ha="center", va="center", color=TEXT, fontsize=13)

# horizontal rule
ax.plot([0.5, 9.5], [1.35, 1.35], color=SUBTLE, lw=0.8, alpha=0.5)

# ── caption ──────────────────────────────────────────────────────────────────
ax.text(5.0, 0.9,
        "Each expert scores $x_t$ conditioned on its own concept; "
        "PoE sums the log-likelihoods to form a joint conditional score.",
        ha="center", va="center", color=SUBTLE, fontsize=9,
        wrap=True)

# ── title ─────────────────────────────────────────────────────────────────────
ax.text(5.0, 5.25,
        "Bayes-style composition in diffusion",
        ha="center", va="center", color=TEXT, fontsize=14, fontweight="bold")

plt.tight_layout(pad=0.3)
out = "/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plots/poe_schematic.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out}")
