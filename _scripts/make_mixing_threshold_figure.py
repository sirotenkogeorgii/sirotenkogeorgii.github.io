#!/usr/bin/env python3
"""Generate assets/images/cheap-expensive-threshold.png for the post
"When is a cheap model worth using?".

Two-level control variate with optimal coefficient and allocation:
    cost(mix) / cost(expensive only) = (sqrt(1 - rho^2) + |rho| sqrt(c))^2,
where c = C_0 / C_1 is the cost ratio and rho the correlation.
Mixing wins iff |rho| > 2 sqrt(c) / (1 + c).

    python3 _scripts/make_mixing_threshold_figure.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

NAVY, RED, GREY = "#1f3a6e", "#c8553d", "#8a8f98"
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "images",
                   "cheap-expensive-threshold.png")


def ratio(rho, c):
    return (np.sqrt(1 - rho**2) + np.abs(rho) * np.sqrt(c)) ** 2


def threshold(c):
    return 2 * np.sqrt(c) / (1 + c)


# Sanity checks of the numbers quoted in the post.
for rho, factor in [(0.9, 2.5), (0.5, 14), (0.2, 98)]:
    s = np.sqrt(1 - rho**2)
    c_max = (1 - s) / (1 + s)
    assert abs(1 / c_max - factor) / factor < 0.03, (rho, 1 / c_max)
    assert abs(ratio(rho, c_max) - 1) < 1e-12
    assert abs(threshold(c_max) - rho) < 1e-12
assert abs(threshold(0.01) - 0.198) < 1e-3 and abs(threshold(0.5) - 0.943) < 1e-3

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=200)

# (a) Where mixing wins.
c = np.logspace(-4, 0, 600)
ax.fill_between(c, threshold(c), 1, color=NAVY, alpha=0.07, lw=0)
ax.plot(c, threshold(c), color=NAVY, lw=2.2)
ax.text(1.5e-4, 0.55, "mixing is cheaper", color=NAVY)
ax.text(0.045, 0.06, "expensive alone\nis cheaper", color=NAVY)
ax.annotate(r"$|\rho| = \dfrac{2\sqrt{c}}{1+c}$", xy=(0.03, threshold(0.03)),
            xytext=(1.2e-3, 0.27), color=NAVY, fontsize=11,
            arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
for r in (0.9, 0.5, 0.2):
    s = np.sqrt(1 - r**2)
    cm = (1 - s) / (1 + s)
    ax.plot(cm, r, "o", color=RED, ms=5, zorder=5)
    ax.annotate(f"1/{1 / cm:.0f}" if cm < 0.2 else f"1/{1 / cm:.1f}",
                xy=(cm, r), xytext=(6, -12), textcoords="offset points",
                color=RED, fontsize=8)
ax.set_xscale("log")
ax.set_xlim(1e-4, 1)
ax.set_ylim(0, 1)
ax.set_xlabel(r"cost ratio $c = C_0 / C_1$")
ax.set_ylabel(r"correlation $|\rho|$")
ax.set_title("(a) Where mixing wins", loc="left", fontsize=10)

# (b) How much it wins.
rho = np.linspace(0, 0.999, 800)
for cv, ls in [(0.5, ":"), (0.1, "-."), (0.01, "--"), (0.0, "-")]:
    lab = "$c=0$ (free)" if cv == 0 else f"$c={cv:g}$"
    bx.plot(rho, 1 / ratio(rho, cv), color=NAVY, ls=ls, lw=1.6, label=lab)
bx.axhline(1, color=RED, lw=0.9)
bx.text(0.02, 1.08, "break-even", color=RED, fontsize=8)
bx.set_yscale("log")
bx.set_yticks([0.5, 1, 2, 5, 10, 50])
bx.set_yticklabels(["0.5", "1", "2", "5", "10", "50"])
bx.minorticks_off()
bx.set_ylim(0.25, 60)
bx.set_xlim(0, 1)
bx.set_xlabel(r"correlation $|\rho|$")
bx.set_ylabel("speedup over expensive alone")
bx.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.02, 0.92))
bx.set_title("(b) How much it wins", loc="left", fontsize=10)

fig.tight_layout()
fig.savefig(OUT, facecolor="white")
print("wrote", os.path.normpath(OUT))
