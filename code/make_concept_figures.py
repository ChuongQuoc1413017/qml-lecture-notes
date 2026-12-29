"""Draws the explanatory diagrams of the notes (the experiment plots come from the numbered scripts)."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Arc
from common import *

PALE, PINK, MINT, LILAC = "#dbe6f4", "#f6dfdc", "#dcefe3", "#e7dff0"

def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off"); return fig, ax
def T(ax, x, y, s, c="k", fs=9, **k): ax.text(x, y, s, color=c, fontsize=fs, ha=k.pop("ha", "center"), va=k.pop("va", "center"), zorder=6, **k)
def box(ax, x, y, w, h, s="", fc=PALE, ec=BLUE, fs=9): ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=fc, ec=ec, lw=.9, zorder=3)); T(ax, x, y, s, fs=fs)
def arrow(ax, a, b, c="k", rad=0, lw=1.1): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=10, connectionstyle=f"arc3,rad={rad}"), zorder=2)
def wire(ax, y, x0, x1, lab=r"$|0\rangle$"): ax.plot([x0, x1], [y, y], color="k", lw=.8, zorder=1); T(ax, x0-.28, y, lab)
def meter(ax, x, y):
    ax.add_patch(Rectangle((x-.24, y-.2), .48, .4, fc="white", ec="k", lw=.8, zorder=3)); ax.add_patch(Arc((x, y-.09), .32, .32, theta1=0, theta2=180, lw=.8, zorder=4)); ax.plot([x, x+.13], [y-.09, y+.12], color="k", lw=.8, zorder=4)
def cz(ax, x, a, b): ax.plot([x, x], [a, b], color="k", lw=.8, zorder=2); ax.plot([x, x], [a, b], "o", color="k", ms=4, zorder=4)

# --- the hybrid loop
fig, ax = canvas(6.4, 2.3, (0, 12.8), (0, 4.6))
ax.add_patch(FancyBboxPatch((2.75, 2.25), 7.1, 2.1, boxstyle="round,pad=0,rounding_size=.1", fc="#f4f1f8", ec=VIOLET, lw=.8, ls="--")); T(ax, 9.7, 4.12, "quantum computer", VIOLET, 8, ha="right")
box(ax, 1.2, 3.1, 1.9, .9, "data $x$", "white", "k"); box(ax, 4.0, 3.1, 1.9, .9, "encode $S(x)$"); box(ax, 6.3, 3.1, 2.0, .9, r"trainable $W(\theta)$", LILAC, VIOLET, 8); box(ax, 8.7, 3.1, 1.8, .9, "measure $O$")
box(ax, 11.5, 3.1, 2.0, .9, r"estimate $f_\theta(x)$", "white", "k", 8); box(ax, 8.7, .8, 2.6, .9, r"loss $\mathcal{L}(\theta)$, gradient", MINT, GREEN, 8); box(ax, 4.6, .8, 2.6, .9, r"update $\theta$", MINT, GREEN); T(ax, 1.4, .8, "classical computer", GREEN, 8)
for a, b in (((2.15, 3.1), (3.05, 3.1)), ((4.95, 3.1), (5.3, 3.1)), ((7.3, 3.1), (7.8, 3.1)), ((9.6, 3.1), (10.5, 3.1)), ((7.4, .8), (5.9, .8))): arrow(ax, a, b)
arrow(ax, (11.5, 2.65), (10.0, .8), rad=-.35); arrow(ax, (4.9, 1.25), (6.1, 2.65), rad=-.15)
save_figure(fig, "hybrid-loop")

# --- data and device
fig, ax = canvas(4.7, 2.3, (-1.9, 7.5), (-.2, 4.4))
cells = [(0, 2, "CC", "machine learning", "white"), (3.6, 2, "CQ", "these notes", LILAC), (0, 0, "QC", "learning from\nmeasured quantum data", PALE), (3.6, 0, "QQ", "quantum memory,\ncoherent processing", MINT)]
for x, y, a, b, c in cells: ax.add_patch(Rectangle((x, y), 3.6, 2, fc=c, ec="k", lw=.9)); T(ax, x+1.8, y+1.4, a, fs=12); T(ax, x+1.8, y+.62, b, fs=8)
T(ax, 1.8, 4.2, "classical device"); T(ax, 5.4, 4.2, "quantum device"); T(ax, -.95, 3, "classical\ndata"); T(ax, -.95, 1, "quantum\ndata")
save_figure(fig, "data-device")

# --- encodings
fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.65), gridspec_kw=dict(width_ratios=(1, 1, 1.75)))
for a, xm in zip(axs, (3.0, 3.0, 5.6)): a.set_xlim(-.6, xm); a.set_ylim(-.75, 2.75); a.set_aspect("equal"); a.axis("off")
for i in range(3):
    y = 2-.9*i; wire(axs[0], y, 0, 2.6); box(axs[0], 1.3, y, 1.4, .62, rf"$R_Y(x_{i+1})$", fs=8)
wire(axs[1], 1.55, 0, 2.7); box(axs[1], .75, 1.55, 1.1, .62, "$R_Y(x_1)$", fs=7.5); box(axs[1], 2.0, 1.55, 1.1, .62, "$R_Z(x_2)$", fs=7.5)
wire(axs[1], .65, 0, 2.7); box(axs[1], .75, .65, 1.1, .62, "$R_Y(x_3)$", fs=7.5); box(axs[1], 2.0, .65, 1.1, .62, "$R_Z(x_4)$", fs=7.5)
for i in range(3):
    y = 2-.9*i; wire(axs[2], y, 0, 5.3); box(axs[2], .55, y, .55, .6, "$H$", "white", "k", 8); box(axs[2], 1.65, y, 1.2, .62, rf"$R_Z(x_{i+1})$", fs=7.5)
for (y, x, l) in ((1.55, 3.1, "$R_{ZZ}(x_1x_2)$"), (.65, 4.5, "$R_{ZZ}(x_2x_3)$")): box(axs[2], x, y, 1.35, 1.5, l, LILAC, VIOLET, 7)
for a, t, x in zip(axs, ("(a) angle", "(b) dense angle", "(c) IQP type"), (1.2, 1.2, 2.5)): T(a, x, -.55, t)
fig.tight_layout(w_pad=.4); save_figure(fig, "encodings")

# --- data re-uploading
fig, ax = canvas(5.6, .95, (-.7, 10.5), (-.75, 1.1)); wire(ax, .3, 0, 10.2)
xs = [.9, 2.3, 3.7, 5.1, 7.4, 8.8]; labs = [r"$W_0(\theta)$", "$S(x)$", r"$W_1(\theta)$", "$S(x)$", "$S(x)$", r"$W_L(\theta)$"]
for x, l in zip(xs, labs): box(ax, x, .3, 1.2, .8, l, PALE if "S(" in l else LILAC, BLUE if "S(" in l else VIOLET)
ax.plot([5.85, 6.65], [.3, .3], color="white", lw=2.5, zorder=2); T(ax, 6.25, .3, r"$\cdots$", fs=11); meter(ax, 9.85, .3); T(ax, 5.0, -.5, "$S(x)=e^{-ixH}$ is applied $L$ times", fs=8)
save_figure(fig, "reuploading")

# --- fidelity circuit
fig, ax = canvas(3.6, 1.5, (-.7, 5.4), (-.3, 2.3))
for y in (1.8, 1.0, .2): wire(ax, y, 0, 5.0); meter(ax, 4.6, y)
box(ax, 1.2, 1.0, 1.4, 2.2, "$S(x)$"); box(ax, 3.1, 1.0, 1.4, 2.2, "$S^\\dagger(x')$", LILAC, VIOLET)
save_figure(fig, "fidelity-circuit")

# --- feature map
rng = np.random.default_rng(3); fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.1))
t, r = rng.uniform(0, 2*np.pi, 80), np.r_[rng.uniform(0, .55, 40), rng.uniform(.85, 1.2, 40)]; x1, x2 = r*np.cos(t), r*np.sin(t)
for s, c in ((slice(0, 40), RED), (slice(40, 80), BLUE)): axs[0].plot(x1[s], x2[s], "o", ms=3, color=c); axs[1].plot(x1[s]**2, x2[s]**2, "o", ms=3, color=c)
axs[0].add_patch(Circle((0, 0), .7, fc="none", ec=GREEN, lw=1.2)); axs[0].set_aspect("equal"); axs[1].plot([0, .49], [.49, 0], color=GREEN, lw=1.2)
axs[0].set(xlabel="$x_1$", ylabel="$x_2$", title="input space"); axs[1].set(xlabel="$x_1^2$", ylabel="$x_2^2$", title="feature space")
fig.tight_layout(); save_figure(fig, "feature-map")

# --- IQP circuit
fig, ax = canvas(4.9, 1.5, (-.7, 7.6), (-.35, 2.4))
for y in (1.9, 1.0, .1): wire(ax, y, 0, 7.2); box(ax, .55, y, .55, .55, "$H$", "white", "k", 8); box(ax, 6.0, y, .55, .55, "$H$", "white", "k", 8); meter(ax, 6.85, y)
box(ax, 3.3, 1.0, 4.0, 2.4, r"$\exp\left(i\sum_j\theta_j\,Z^{g_j}\right)$", LILAC, VIOLET, 11); save_figure(fig, "iqp-circuit")

# --- trainability and simulability
fig, ax = canvas(5.0, 2.7, (-.9, 9.1), (-.75, 4.7))
for (x, y, c, t, s) in ((0, 2.1, PINK, "Flat landscape", "deep generic circuits,\nglobal costs, random start"), (4.5, 2.1, MINT, "The target", "few candidates: special structure,\nspecial starts, quantum data"),
                        (0, 0, "0.95", "No use", "flat, and simulable\n(e.g. product circuit, global cost)"), (4.5, 0, PALE, "Useful as classical methods", "small Lie algebra, shallow local\ncircuits, many QCNNs")):
    ax.add_patch(Rectangle((x, y), 4.4, 2.0, fc=c, ec="k", lw=.8)); T(ax, x+2.2, y+1.5, t, fs=9.5); T(ax, x+2.2, y+.65, s, fs=7.5)
T(ax, 2.2, 4.4, "gradients vanish"); T(ax, 6.7, 4.4, "gradients survive"); T(ax, -.45, 3.1, "no efficient\nsimulation known", fs=8, rotation=90); T(ax, -.45, 1.0, "classically\nsimulable", fs=8, rotation=90)
save_figure(fig, "landscape-map")
