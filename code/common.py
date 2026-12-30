"""Shared helpers: paths, plot style, a small Adam optimiser, intervals for paired comparisons, and result export."""
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.stats import t as student_t
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent.parent
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
VIOLET, BLUE, RED, GREEN, GREY = "#53257F", "#1f4e8c", "#b03a2e", "#2e7d4f", "0.55"
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True, "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.unicode_minus": False})


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    plt.close(fig)


def save_results(name, **values):
    """Store the numbers quoted in the notes, so text and code cannot drift apart."""
    (RESULTS / f"{name}.json").write_text(json.dumps(values, indent=2, default=float) + "\n")


def corrected_interval(differences, test_to_train):
    """Mean and 95% interval of a paired difference over random splits. The splits share training data, so the usual
    variance s^2/K is replaced by (1/K + n_test/n_train) s^2 (Nadeau and Bengio, 2003)."""
    d = np.asarray(differences, float); half = student_t.ppf(.975, len(d) - 1) * np.sqrt((1/len(d) + test_to_train) * d.var(ddof=1))
    return d.mean(), d.mean() - half, d.mean() + half


def adam(loss, params, steps, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    """Minimise loss(params) with Adam. Returns final parameters and the loss history."""
    value_and_grad = jax.value_and_grad(loss)

    def step(state, t):
        p, m, v = state
        value, g = value_and_grad(p)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        p = p - lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + eps)
        return (p, m, v), value

    init = (params, jnp.zeros_like(params), jnp.zeros_like(params))
    (params, _, _), history = jax.lax.scan(step, init, jnp.arange(1, steps + 1))
    return params, history
