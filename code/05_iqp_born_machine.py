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
    G = np.zeros((len(subsets), n))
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
    A = jax.random.bernoulli(ka, p, (n_a, n)).astype(float)
    z = jax.random.bernoulli(kz, 0.5, (n_z, n)).astype(float)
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
# Independent bits with the right marginals are the weakest reference: a model that does not beat them has learned no correlations. Two proper
# classical competitors follow below. Everything is repeated for five data sets of each kind.

# %%
n = 40; G = pair_generators(n)
def chain(m, r, agree=0.85):
    flips = r.random((m, n)) > agree; flips[:, 0] = r.random(m) < 0.5
    return np.cumsum(flips, axis=1) % 2
def patterns(m, r, centres):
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
# ### Two classical competitors
# A **Chow-Liu tree** joins the bits by the tree with the largest total mutual information; it has $2n-1=79$ parameters. A **mixture** of four
# product distributions is fitted with the EM algorithm; it has 163 parameters, and it is told the right number of patterns.
# Both can be sampled on any computer, and their $\langle Z_a\rangle$ can be computed exactly.

# %%
def chow_liu(train):
    """Returns a function that computes <Z_a> of the fitted tree for all rows a of A."""
    m = len(train); D = [1.0 - train, 1.0 * train]
    joint = np.array([[(D[u].T @ D[v] + .25) / (m + 1) for v in (0, 1)] for u in (0, 1)])      # P(x_i=u, x_k=v), slightly smoothed
    single = np.array([(d.sum(0) + .5) / (m + 1) for d in D])
    info = (joint * np.log(joint / (single[:, None, :, None] * single[None, :, None, :]))).sum((0, 1))
    np.fill_diagonal(info, -np.inf)
    order, parent = [0], {}
    while len(order) < n:                                  # Prim's algorithm
        rest = [i for i in range(n) if i not in order]; sub = info[np.ix_(rest, order)]
        i, k = np.unravel_index(sub.argmax(), sub.shape); parent[rest[i]] = order[k]; order.append(rest[i])
    def expectation(A):
        up = np.ones((n, 2, len(A))); up[:, 1] = 1 - 2 * A.T                                   # (-1)^(a_i x_i), then messages to the root
        for i in reversed(order[1:]):
            k = parent[i]; up[k] *= (joint[:, :, i, k] / joint[:, :, i, k].sum(0)).T @ up[i]
        return single[:, 0] @ up[0]
    return expectation

def mixture(train, components=4, starts=10, steps=100):
    """EM for a mixture of product distributions; the best of several starts by training likelihood."""
    best = (-np.inf, None, None)
    for seed in range(starts):
        r = np.random.default_rng(seed); w = np.full(components, 1/components); q = .25 + .5 * train[r.choice(len(train), components, replace=False)]
        for _ in range(steps):
            logp = np.log(w) + train @ np.log(q).T + (1 - train) @ np.log(1 - q).T
            top = logp.max(1, keepdims=True); resp = np.exp(logp - top); total = resp.sum(1, keepdims=True); resp /= total
            w = (resp.sum(0) + 1e-3) / (len(train) + components * 1e-3); q = (resp.T @ train + .05) / (resp.sum(0)[:, None] + .1)
        if (likelihood := float((top + np.log(total)).sum())) > best[0]: best = (likelihood, w, q)
    _, w, q = best
    return lambda A: sum(wc * np.where(A == 1, 1 - 2*qc, 1.0).prod(1) for wc, qc in zip(w, q))

# %% [markdown]
# ### Evaluation on held-out data
# We report the MMD of each model with a test set, and the root-mean-square error of all 780 two-body correlators. Sampling from the trained
# model would need a quantum computer, so we compare expectations, not samples. Two rows give the scale: the training set itself, and the true
# distribution, whose expectations are known in closed form. The latter is the floor: its error comes only from the finite test set.
# The MMD is averaged over five independent draws of the strings $a$ and $z$, because a single draw fluctuates.

# %%
def expectation_of_data(D, A): return (1 - 2 * ((D @ A.T) % 2)).mean(0)
def true_chain(A, agree=0.85):
    """<Z_a>: the ones of a pair up along the chain, and a pair at distance r contributes (2 agree - 1)^r."""
    parity = np.cumsum(A, axis=1) % 2                      # 1 on every bond between the two members of a pair
    return np.where(parity[:, -1] == 1, 0.0, (2*agree - 1.0) ** parity.sum(1))
def true_patterns(A, centres): return (1 - 2 * ((A @ centres.T) % 2)).mean(1) * 0.9 ** A.sum(1)

prob = (1 - np.exp(-1 / (2 * sigma**2))) / 2
draws = []
for key in jax.random.split(jax.random.PRNGKey(99), 5):
    ka, kz = jax.random.split(key)
    draws.append((np.array(jax.random.bernoulli(ka, prob, (1500, n))).astype(float), np.array(jax.random.bernoulli(kz, .5, (3000, n))).astype(float)))
two = G[~one]; REPEATS = 5
raw, curves, fluctuation = {}, {}, []
for name in ("chain", "patterns"):
    raw[name] = {}
    for repeat in range(REPEATS):                          # new data (and new patterns) and a new training run every time
        r = np.random.default_rng(1 + repeat); centres = np.random.default_rng(7 + repeat).integers(0, 2, (4, n))
        sampler, truth = (chain, true_chain) if name == "chain" else (lambda m, r: patterns(m, r, centres), lambda A: true_patterns(A, centres))
        train, test = 1.0 * sampler(1000, r), 1.0 * sampler(1000, r)
        start = data_dependent_start(train); params, hist = train_iqp(start, jnp.array(train), jax.random.PRNGKey(repeat))
        mean, tree, mix = (1 - 2 * train).mean(0), chow_liu(train), mixture(train)
        models = {
            "trained IQP": lambda A, z: np.array(z_expectations(params, G, A, z)),
            "IQP at start": lambda A, z: np.array(z_expectations(start, G, A, z)),
            "independent bits": lambda A, z: np.where(A == 1, mean, 1.0).prod(1),
            "Chow-Liu tree": lambda A, z: tree(A),
            "mixture of 4 products": lambda A, z: mix(A),
            "training set": lambda A, z: expectation_of_data(train, A),
            "true distribution (floor)": lambda A, z: truth(A)}
        t_two = expectation_of_data(test, two); on_two = {k: f(two, draws[0][1]) for k, f in models.items()}
        for k, f in models.items():
            mmd = [np.mean((f(A, z) - expectation_of_data(test, A))**2) for A, z in draws]
            raw[name].setdefault(k, []).append((float(np.mean(mmd)), float(np.sqrt(np.mean((on_two[k] - t_two)**2)))))
            if k == "trained IQP": fluctuation.append(np.std(mmd, ddof=1) / np.mean(mmd))
        if repeat == 0: curves[name] = (t_two, on_two["independent bits"], on_two["trained IQP"], on_two["Chow-Liu tree"])

# mean and standard deviation over the five data sets
summary = {name: {k: dict(mmd=(np.mean(v, 0)[0], np.std(v, 0, ddof=1)[0]), two_body=(np.mean(v, 0)[1], np.std(v, 0, ddof=1)[1])) for k, v in rows.items()} for name, rows in raw.items()}
drop = {name: [1 - a[0]/b[0] for a, b in zip(rows["trained IQP"], rows["IQP at start"])] for name, rows in raw.items()}
drop_two = {name: [1 - a[1]/b[1] for a, b in zip(rows["trained IQP"], rows["IQP at start"])] for name, rows in raw.items()}
for name, rows in summary.items():
    print(name); [print(f"   {k:26s} 1000 MMD^2 {1000*v['mmd'][0]:5.1f} +- {1000*v['mmd'][1]:.1f}   two-body error {v['two_body'][0]:.3f} +- {v['two_body'][1]:.3f}") for k, v in rows.items()]
    print("   training lowers MMD^2 by", [f"{d:.0%}" for d in drop[name]], "and the two-body error by", [f"{d:.0%}" for d in drop_two[name]])
print(f"relative fluctuation of the MMD^2 between draws of a and z: {np.mean(fluctuation):.0%}")

fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.8), sharey=True)
for a, (name, (t, ind, iqp, tree)) in zip(ax, curves.items()):
    a.plot(t, ind, ".", color=RED, ms=3, alpha=.6, label="independent bits"); a.plot(t, tree, "x", color=GREEN, ms=2.5, mew=.6, alpha=.8, label="Chow-Liu tree")
    a.plot(t, iqp, "^", color=BLUE, ms=2.2, label="trained IQP")
    a.plot([-1, 1], [-1, 1], color=GREY, lw=.8); a.set(xlabel=r"$\langle Z_iZ_k\rangle$ in test data", title=name)
ax[0].set(ylabel=r"$\langle Z_iZ_k\rangle$ of the model"); ax[0].legend(fontsize=8, markerscale=2, loc="upper left")
fig.tight_layout(); save_figure(fig, "exp-iqp")
save_results("iqp", gap=gap, parameters=len(G), summary=summary, raw=raw, mmd_drop=drop, two_body_drop=drop_two, fluctuation=np.mean(fluctuation))
