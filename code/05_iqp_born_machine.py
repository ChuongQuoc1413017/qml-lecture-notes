# %% [markdown]
# # 5. A generative model that is trained classically
# An IQP circuit applies $U_\theta=\exp(i\sum_j\theta_jX^{g_j})$ to $|0^n\rangle$ and measures all qubits. Sampling is believed to be
# hard classically, but every expectation of a $Z$-string is a classical average (proof in the notes):
# $$\langle Z_a\rangle_\theta=\mathbb E_{z\sim\{0,1\}^n}\cos\Big(\sum_j\theta_j(-1)^{g_j\cdot z}\big(1-(-1)^{g_j\cdot a}\big)\Big).$$
# The maximum mean discrepancy with a Gaussian kernel only needs such expectations, so training needs no quantum computer.

# %%
import itertools
import numpy as np
import jax, jax.numpy as jnp
import pennylane as qml
from common import *

# %%
# [snippet: iqp]
def pair_generators(n):
    """Bit vectors g_j of all one- and two-body gates X_i and X_i X_k."""
    subsets = [s for k in (1, 2) for s in itertools.combinations(range(n), k)]
    G = np.zeros((len(subsets), n), int)
    for j, s in enumerate(subsets):
        G[j, list(s)] = 1
    return G

def z_expectations(theta, G, A, z):
    """Estimate <Z_a> for every row a of A by averaging over the rows of z."""
    phase = 1 - 2 * ((z @ G.T) % 2)            # (-1)^(g.z)
    flips = 2 * ((A @ G.T) % 2)                # 1 - (-1)^(g.a)
    return jnp.cos(phase @ (theta[:, None] * flips.T)).mean(0)

def mmd_loss(theta, G, data, key, sigma, n_a=256, n_z=512):
    """Squared MMD: mean squared error of <Z_a> over random strings a."""
    ka, kz = jax.random.split(key)
    p = (1 - np.exp(-1 / (2 * sigma**2))) / 2
    n = G.shape[1]
    A = jax.random.bernoulli(ka, p, (n_a, n)).astype(int)
    z = jax.random.bernoulli(kz, 0.5, (n_z, n)).astype(int)
    target = (1 - 2 * ((data @ A.T) % 2)).mean(0)
    return jnp.mean((z_expectations(theta, G, A, z) - target) ** 2)
# [end]

# %% [markdown]
# ### Check the formula against an exact simulation

# %%
def exact_distribution(theta, G):
    n = G.shape[1]
    @qml.qnode(qml.device("default.qubit", wires=n), diff_method=None)
    def circuit():
        for t, g in zip(theta, G):
            qml.MultiRZ(0, wires=0) if not g.any() else qml.PauliRot(-2 * t, "X" * int(g.sum()), wires=np.flatnonzero(g).tolist())
        return qml.probs(wires=range(n))
    return circuit()

n = 6; G = pair_generators(n); rng = np.random.default_rng(0)
theta = rng.uniform(-1, 1, len(G)); bits = np.array(list(itertools.product((0, 1), repeat=n)))
p_exact = exact_distribution(theta, G)
from_circuit = p_exact @ (1 - 2 * ((bits @ bits.T) % 2))
from_formula = np.array(z_expectations(jnp.array(theta), G, bits, bits))       # all z: the average is exact
gap = np.abs(from_circuit - from_formula).max()
print(f"largest difference over all {2**n} strings: {gap:.1e}")

# %% [markdown]
# ### Train 40 qubits on a laptop
# A state vector for 40 qubits would need about 18 TB. We never build one. Two data sets of 40-bit strings:
#
# * **chain**: spins of a one-dimensional Ising chain, where neighbouring bits tend to agree;
# * **patterns**: noisy copies of four random strings, with strong correlations of both signs between distant bits.
#
# The reference model has independent bits with the right marginals. A model that does not beat it has learned no correlations.

# %%
n = 40; G = pair_generators(n)
def chain(m, r, agree=0.85):
    flips = r.random((m, n)) > agree; flips[:, 0] = r.random(m) < 0.5
    return np.cumsum(flips, axis=1) % 2
def patterns(m, r):
    centres = np.random.default_rng(7).integers(0, 2, (4, n))
    return centres[r.integers(0, 4, m)] ^ (r.random((m, n)) < 0.05)

one = G.sum(1) == 1
pairs = np.array([np.flatnonzero(g) for g in G[~one]])
sigma = np.sqrt(n) / 2

def data_dependent_start(train, strength=0.8):
    """One-body angles from the marginals, two-body angles from the measured covariances."""
    s = 1 - 2 * train; cov = np.cov(s.T); start = np.zeros(len(G))
    start[one] = np.arccos(np.clip(s.mean(0), -1, 1)) / 2
    start[~one] = strength * cov[pairs[:, 0], pairs[:, 1]]
    return jnp.array(start)

@jax.jit
def train_iqp(start, train, key, lr=0.02):
    steps = 600; vg = jax.value_and_grad(mmd_loss)
    def step(state, key_t):
        key, t = key_t; p, m, v = state
        val, g = vg(p, G, train, key, sigma)
        m, v = .9*m + .1*g, .999*v + .001*g**2
        return (p - lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t)) + 1e-8), m, v), val
    (p, _, _), hist = jax.lax.scan(step, (start, 0*start, 0*start), (jax.random.split(key, steps), jnp.arange(1, steps+1)))
    return p, hist

# %% [markdown]
# ### Evaluation on held-out data
# We report the MMD of each model with a test set, and the root-mean-square error of all 780 two-body correlators. Sampling from the trained
# model would need a quantum computer, so we compare expectations, not samples. The training set itself gives the floor set by finite sampling.

# %%
def expectation_of_data(D, A): return (1 - 2 * ((D @ A.T) % 2)).mean(0)
ka, kz = jax.random.split(jax.random.PRNGKey(99))
prob = (1 - np.exp(-1 / (2 * sigma**2))) / 2
A_eval = np.array(jax.random.bernoulli(ka, prob, (1500, n))).astype(int); z_eval = np.array(jax.random.bernoulli(kz, .5, (3000, n))).astype(int)
two = G[~one]
results, curves = {}, {}
for name, sampler in (("chain", chain), ("patterns", patterns)):
    r = np.random.default_rng(1); train, test = sampler(1000, r), sampler(1000, r)
    start = data_dependent_start(train); params, hist = train_iqp(start, jnp.array(train), jax.random.PRNGKey(0))
    mean = (1 - 2 * train).mean(0)
    t_eval, t_two = expectation_of_data(test, A_eval), expectation_of_data(test, two)
    predictions = {
        "trained IQP": [np.array(z_expectations(params, G, A, z_eval)) for A in (A_eval, two)],
        "IQP at start": [np.array(z_expectations(start, G, A, z_eval)) for A in (A_eval, two)],
        "independent bits": [np.where(A == 1, mean, 1.0).prod(1) for A in (A_eval, two)],
        "training set (floor)": [expectation_of_data(train, A) for A in (A_eval, two)]}
    results[name] = {k: (float(np.mean((a - t_eval)**2)), float(np.sqrt(np.mean((b - t_two)**2)))) for k, (a, b) in predictions.items()}
    curves[name] = (t_two, predictions["independent bits"][1], predictions["trained IQP"][1])
    print(name); [print(f"   {k:22s} MMD^2 {a:.1e}   two-body RMS error {b:.3f}") for k, (a, b) in results[name].items()]

fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.8), sharey=True)
for a, (name, (t, ind, iqp)) in zip(ax, curves.items()):
    a.plot(t, ind, ".", color=RED, ms=3, alpha=.6, label="independent bits"); a.plot(t, iqp, ".", color=BLUE, ms=3, label="trained IQP")
    a.plot([-1, 1], [-1, 1], color=GREY, lw=.8); a.set(xlabel=r"$\langle Z_iZ_k\rangle$ in test data", title=name)
ax[0].set(ylabel=r"$\langle Z_iZ_k\rangle$ of the model"); ax[0].legend(fontsize=8, markerscale=2, loc="upper left")
fig.tight_layout(); save_figure(fig, "exp-iqp")
save_results("iqp", gap=gap, parameters=len(G), **results)
