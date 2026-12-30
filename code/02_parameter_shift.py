# %% [markdown]
# # 2. Gradients from measurements
# For a gate $e^{-i\theta P/2}$ with $P^2=I$ the exact derivative is
# $\partial_\theta C = \frac{C(\theta+s)-C(\theta-s)}{2\sin s}$.
# We check it against automatic differentiation and then compare estimators at a fixed number of shots.

# %%
import numpy as np
import jax, jax.numpy as jnp
import pennylane as qml
from common import *

# %%
n = 4
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev, interface="jax")
def cost(theta):
    for layer in theta:
        for i in range(n):
            qml.RY(layer[i], wires=i)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))

# %%
# [snippet: shift]
def parameter_shift(f, theta, s=np.pi / 2):
    """Exact gradient of f from 2 evaluations per parameter (Pauli-rotation gates)."""
    grad = np.zeros(theta.shape)
    for k in np.ndindex(theta.shape):
        e = np.zeros(theta.shape); e[k] = s
        grad[k] = (f(theta + e) - f(theta - e)) / (2 * np.sin(s))
    return grad
# [end]

# %%
theta = np.random.default_rng(1).uniform(0, 2*np.pi, (3, n))
exact = np.array(jax.grad(cost)(jnp.array(theta)))
errors = {s: float(np.abs(parameter_shift(cost, theta, s) - exact).max()) for s in (np.pi/2, 1.0, 0.3)}
def shift_2022(f, theta, s=np.pi / 2):                     # the rule of the 2022 notes, with prefactor 1/sin(s)
    units = np.eye(theta.size).reshape(-1, *theta.shape)
    return np.array([(f(theta + s*e) - f(theta - s*e)) / np.sin(s) for e in units]).reshape(theta.shape)
wrong = float(np.abs(shift_2022(cost, theta) - exact).max())
print("max error of the shift rule:", errors); print("max error with prefactor 1/sin(s):", wrong)

# %% [markdown]
# ### Finite shots
# On hardware $C$ is estimated from $M$ shots. For an observable with outcomes $\pm1$ we sample the estimator directly
# from its exact binomial distribution. We take one parameter and measure the root-mean-square error of each estimator.

# %%
shots, repeats = 1000, 4000
k = np.unravel_index(np.argmax(np.abs(exact)), exact.shape)
rng = np.random.default_rng(2)

def rms(h, denominator):
    out = []
    for sign in (1, -1):
        e = np.zeros(theta.shape); e[k] = sign * h
        p = (1 + float(cost(jnp.array(theta + e)))) / 2
        out.append(2 * rng.binomial(shots, min(max(p, 0), 1), repeats) / shots - 1)
    return np.sqrt(np.mean(((out[0] - out[1]) / denominator - exact[k]) ** 2))

steps = np.logspace(-2.5, 0.45, 24)
fd = [rms(h, 2 * h) for h in steps]
ps = [rms(s, 2 * np.sin(s)) for s in steps]
ps_opt = rms(np.pi/2, 2.0)
print(f"parameter shift at pi/2: {ps_opt:.4f}; best finite difference {min(fd):.4f} at h={steps[int(np.argmin(fd))]:.2f}; FD at h=0.01: {rms(.01, .02):.2f}")

fig, ax = plt.subplots(figsize=(3.6, 2.5))
ax.loglog(steps, fd, "o-", ms=3, color=RED, label="central difference")
ax.loglog(steps, ps, "s-", ms=3, color=BLUE, label="parameter shift")
ax.axvline(np.pi/2, color=GREY, lw=.8, ls=":"); ax.text(1.45, 1.5, r"$s=\pi/2$", ha="right", fontsize=8)
ax.set(xlabel="step $h$ or shift $s$", ylabel="RMS error of gradient"); ax.legend(fontsize=8, loc="lower left"); save_figure(fig, "exp-shift")
save_results("shift", max_error=max(errors.values()), ps_opt=ps_opt, fd_best=min(fd), fd_small=rms(.01, .02), gradient=exact[k])
