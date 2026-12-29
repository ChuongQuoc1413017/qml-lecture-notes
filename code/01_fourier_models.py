# %% [markdown]
# # 1. Variational models are Fourier series
# A quantum model $f_\theta(x)=\langle 0|U^\dagger(x,\theta)\,O\,U(x,\theta)|0\rangle$ that uploads $x$ through
# $L$ Pauli rotations is a trigonometric polynomial of degree at most $L$ (Theorem "Fourier form" in the notes).
# We check the statement and then use it: a model cannot learn a frequency that its encoding does not contain.

# %%
import numpy as np
import jax, jax.numpy as jnp
import pennylane as qml
from common import *

# %%
# [snippet: reupload]
dev = qml.device("default.qubit", wires=1)

@qml.qnode(dev, interface="jax")
def model(theta, x):
    """Data re-uploading: trainable gates W_0, ..., W_L around L uploads of x."""
    qml.Rot(*theta[0], wires=0)
    for angles in theta[1:]:
        qml.RX(x, wires=0)            # upload x once more
        qml.Rot(*angles, wires=0)     # trainable rotation
    return qml.expval(qml.PauliZ(0))
# [end]

# %% [markdown]
# ### The spectrum of random models
# Sample $f$ on a grid and read off the Fourier coefficients with a discrete Fourier transform.

# %%
batched = jax.jit(jax.vmap(model, in_axes=(None, 0)))
rng = np.random.default_rng(0)
grid = 2 * np.pi * np.arange(32) / 32
spectra = {}
for L in (1, 3):
    coeffs = [np.abs(np.fft.fft(batched(jnp.array(rng.uniform(0, 2*np.pi, (L+1, 3))), grid))) / 32 for _ in range(100)]
    spectra[L] = np.array(coeffs)[:, :8]
    print(f"L={L}: largest |c_k| for k>L is {spectra[L][:, L+1:].max():.1e}")

# %% [markdown]
# ### Learning: enough and not enough frequencies
# The target contains the frequencies 1 and 3. Training data are noisy; the test error is measured on clean points.

# %%
target = lambda x: 0.5 * np.sin(x) + 0.35 * np.cos(3 * x)
x_train = rng.uniform(-np.pi, np.pi, 40)
y_train = target(x_train) + rng.normal(0, 0.05, 40)
x_test = np.linspace(-np.pi, np.pi, 200)

fits, test_mse = {}, {}
for L in (1, 3):
    loss = lambda th: jnp.mean((jax.vmap(model, (None, 0))(th, x_train) - y_train) ** 2)
    runs = []
    for seed in range(5):                         # several starts: the landscape is not convex
        start = jnp.array(np.random.default_rng(seed).uniform(0, 2*np.pi, (L+1, 3)))
        params, history = adam(loss, start, 400)
        runs.append((float(loss(params)), params))
    best = min(runs, key=lambda r: r[0])[1]       # selected on the training loss only
    fits[L] = np.array(batched(best, x_test))
    test_mse[L] = float(np.mean((fits[L] - target(x_test)) ** 2))
    print(f"L={L}: training losses {[round(r[0], 4) for r in runs]}, test MSE {test_mse[L]:.4f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for L, c, dx in ((1, RED, -.17), (3, BLUE, .17)):
    ax[0].bar(np.arange(8) + dx, spectra[L].mean(0), .32, color=c, label=f"$L={L}$")
    ax[1].plot(x_test, fits[L], color=c, label=f"$L={L}$")
ax[0].set(xlabel="frequency $k$", ylabel="mean $|c_k|$"); ax[0].legend()
ax[1].plot(x_test, target(x_test), "--", color=GREY, lw=1, label="target")
ax[1].plot(x_train, y_train, ".", color="k", ms=3); ax[1].set(xlabel="$x$", ylabel=r"$f_\theta(x)$", ylim=(-1.05, 1.35)); ax[1].legend(ncol=3, fontsize=8, loc="upper center")
fig.tight_layout(); save_figure(fig, "exp-fourier")
save_results("fourier", leak_L1=spectra[1][:, 2:].max(), leak_L3=spectra[3][:, 4:].max(), mse_L1=test_mse[1], mse_L3=test_mse[3])
