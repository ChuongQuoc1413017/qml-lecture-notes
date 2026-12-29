# %% [markdown]
# # 3. Barren plateaus
# Three exact statements from the notes, each compared with simulation:
#
# 1. product circuit, global cost: $\mathrm{Var}=(3/8)^n-(1/4)^n$; local cost: $\mathrm{Var}=1/(8n)$;
# 2. deep unstructured circuit (2-design), Pauli observable: $\mathrm{Var}=1/(2^n+1)$;
# 3. deep matchgate circuit, $\mathfrak g=\mathfrak{so}(2n)$, $O=Z_1$: $\mathrm{Var}=1/(2n-1)$ for $n\ge3$.

# %%
import numpy as np
import pennylane as qml
from joblib import Parallel, delayed
from common import *

# %% [markdown]
# ### Global and local cost of a product circuit

# %%
rng = np.random.default_rng(0)
ns_product = np.arange(1, 13)
global_mc, local_mc = [], []
for n in ns_product:
    p0 = np.cos(rng.uniform(0, 2*np.pi, (400_000, n)) / 2) ** 2     # probability of outcome 0 on each qubit
    global_mc.append(np.var(1 - p0.prod(1))); local_mc.append(np.var(1 - p0.mean(1)))

# %% [markdown]
# ### Deep circuits, with and without structure

# %%
# [snippet: ansatze]
def hardware_efficient(theta, n, ring=False):
    """Generic layers. On an open chain they generate all of su(2^n)."""
    for layer in theta:
        for i in range(n):
            qml.RY(layer[i, 0], wires=i)
            qml.RZ(layer[i, 1], wires=i)
        for i in range(n if ring else n - 1):
            qml.CZ(wires=[i, (i + 1) % n])

def matchgate(theta, n):
    """Generators Z_i and X_i X_{i+1} only. They produce so(2n)."""
    for layer in theta:
        for i in range(n):
            qml.RZ(layer[i, 0], wires=i)
        for i in range(n - 1):
            qml.IsingXX(layer[i, 1], wires=[i, i + 1])
# [end]

def sample_cost(ansatz, n, depth, samples, seed, **options):
    """Cost <Z_0> at random parameters; all samples are simulated at once (parameter broadcasting)."""
    @qml.qnode(qml.device("default.qubit", wires=n), diff_method=None)
    def cost(theta):
        ansatz(theta, n, **options)
        return qml.expval(qml.PauliZ(0))

    return cost(np.random.default_rng(seed).uniform(0, 2*np.pi, (depth, n, 2, samples)))

ns_deep = [2, 3, 4, 5, 6, 7, 8]
samples = lambda n: 20_000 if n <= 5 else 4_000 if n <= 7 else 2_000
def run(name, n):
    ansatz, depth, options = {"generic": (hardware_efficient, 10*n, {}), "matchgate": (matchgate, 6*n, {}),
                              "ring": (hardware_efficient, 6*n, {"ring": True})}[name]
    return sample_cost(ansatz, n, depth, samples(n), n, **options)

jobs = [("generic", n) for n in reversed(ns_deep)] + [("matchgate", n) for n in reversed(ns_deep) if n >= 3] + [("ring", n) for n in (3, 4, 5)]
costs = dict(zip(jobs, Parallel(n_jobs=4)(delayed(run)(*job) for job in jobs)))

def variance_and_error(c):
    """Sample variance and its bootstrap standard error."""
    idx = np.random.default_rng(0).integers(0, len(c), (300, len(c)))
    return c.var(), c[idx].var(1).std()

table = {name: {n: variance_and_error(c) for (key, n), c in sorted(costs.items()) if key == name} for name in ("generic", "matchgate", "ring")}
for n in ns_deep: print(n, "generic %.4f +- %.4f" % table["generic"][n], "theory %.4f" % (1/(2**n+1)), *( ["| matchgate %.4f +- %.4f" % table["matchgate"][n], "theory %.4f" % (1/(2*n-1))] if n >= 3 else []))

for n in table["ring"]: print(n, "ring %.4f +- %.4f" % table["ring"][n], "theory %.4f" % (1/(2**n - (-1)**n)))

# %% [markdown]
# How deep is deep enough? The generic circuit approaches its limit only gradually.

# %%
depth_scan = {d: variance_and_error(c) for d, c in zip((10, 30, 50), Parallel(n_jobs=3)(
    delayed(sample_cost)(hardware_efficient, 5, d, 20_000, d) for d in (10, 30, 50)))}
print("n=5, limit %.4f:" % (1/33), {d: "%.4f +- %.4f" % v for d, v in depth_scan.items()})

# %% [markdown]
# ### The dimension of the dynamical Lie algebra
# Take commutators with the generators until nothing new appears. For Pauli words this is bookkeeping: two words either commute, or
# their commutator is again a Pauli word (up to a factor). We store a word as two bit masks, one for its X part and one for its Z part.
#
# The fixed CZ layer $W$ enters through the conjugated generators $W P W$: here $X_i\mapsto X_i\prod_{k\sim i}Z_k$, over the neighbours $k$ of $i$.

# %%
# [snippet: dla]
def dla(generators):
    """All Pauli words reached by nested commutators. A word is a pair (x, z) of bit masks."""
    anticommute = lambda p, q: ((p[0] & q[1]).bit_count() + (p[1] & q[0]).bit_count()) % 2
    found, frontier = set(generators), list(generators)
    while frontier:
        p = frontier.pop()
        for g in generators:
            q = (p[0] ^ g[0], p[1] ^ g[1])
            if anticommute(p, g) and q not in found:
                found.add(q); frontier.append(q)
    return found
# [end]

bit = lambda *sites: sum(1 << i for i in sites)
def matchgate_set(n): return [(0, bit(i)) for i in range(n)] + [(bit(i, i+1), 0) for i in range(n-1)]
def layered_set(n, ring):
    bonds = [(i, (i+1) % n) for i in range(n if ring else n-1)]
    neighbours = lambda i: [b if a == i else a for a, b in bonds if i in (a, b)]
    single = [(bit(i), bit(i)) for i in range(n)] + [(0, bit(i)) for i in range(n)]        # Y_i and Z_i
    return single + [(bit(i), bit(*neighbours(i))) for i in range(n)]                      # X_i times neighbouring Z's
dims = {n: dict(matchgate=len(dla(matchgate_set(n))), chain=len(dla(layered_set(n, False))), ring=len(dla(layered_set(n, True)))) for n in (3, 4, 5)}
word = lambda p, n: qml.pauli.PauliSentence({qml.pauli.PauliWord({i: "IXZY"[(p[0] >> i & 1) + 2*(p[1] >> i & 1)] for i in range(n) if (p[0] | p[1]) >> i & 1}): 1.0})
check = len(qml.lie_closure([word(p, 3) for p in layered_set(3, True)], pauli=True))
print("dimensions:", dims, "| PennyLane lie_closure, ring n=3:", check)

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
nn = np.linspace(1, 12, 100)
ax[0].semilogy(nn, (3/8)**nn - (1/4)**nn, color=RED); ax[0].semilogy(ns_product, global_mc, "o", color=RED, ms=4, label="global cost")
ax[0].semilogy(nn, 1/(8*nn), color=BLUE); ax[0].semilogy(ns_product, local_mc, "s", color=BLUE, ms=4, label="local cost")
nd = np.linspace(2, 8, 100)
for key, theory, c, m, lab in (("generic", 1/(2**nd+1), RED, "o", "generic, $1/(2^n+1)$"), ("matchgate", 1/(2*nd-1), BLUE, "s", "matchgate, $1/(2n-1)$")):
    t = table[key]; sel = nd >= (3 if key == "matchgate" else 2)
    ax[1].semilogy(nd[sel], theory[sel], color=c); ax[1].errorbar(list(t), [v[0] for v in t.values()], [2*v[1] for v in t.values()], fmt=m, color=c, ms=4, capsize=2, label=lab)
ax[0].set(xlabel="qubits $n$", ylabel="variance of the cost", title="product circuit"); ax[1].set(xlabel="qubits $n$", title="deep circuit")
for a in ax: a.legend(fontsize=8, loc="lower left")
fig.tight_layout(); save_figure(fig, "exp-plateaus")
save_results("plateaus", global_mc=global_mc, local_mc=local_mc, generic={k: v for k, v in table["generic"].items()}, matchgate={k: v for k, v in table["matchgate"].items()}, ring={k: v for k, v in table["ring"].items()}, dla=dims, dla_check=check, depth={k: v for k, v in depth_scan.items()})
