# %% [markdown]
# # 4. Quantum kernels
# We build the fidelity kernel, check it against its circuit and its closed form, train a support vector machine without
# leaking test data, and look at exponential concentration.

# %%
import numpy as np
import pennylane as qml
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import *

# %%
# [snippet: kernel]
def angle_map(x):
    """One feature per qubit, no entanglement."""
    n = x.shape[-1]
    for i in range(n):
        qml.RY(x[..., i], wires=i)

def iqp_map(x):
    """Two rounds of Hadamards and data-dependent diagonal gates, with entanglement."""
    n = x.shape[-1]
    for _ in range(2):
        for i in range(n):
            qml.Hadamard(wires=i)
            qml.RZ(x[..., i], wires=i)
        for i in range(n - 1):
            qml.IsingZZ(x[..., i] * x[..., i + 1], wires=[i, i + 1])

def feature_states(feature_map, X):
    """All N states with one broadcast simulation: N runs instead of N^2."""
    dev = qml.device("default.qubit", wires=X.shape[1])

    @qml.qnode(dev, diff_method=None)
    def state(x):
        feature_map(x)
        return qml.state()
    return state(X)

def fidelity_kernel(feature_map, scale=1.0):
    def kernel(A, B):
        psi_a = feature_states(feature_map, scale * A)
        psi_b = feature_states(feature_map, scale * B)
        return np.abs(psi_a.conj() @ psi_b.T) ** 2
    return kernel
# [end]

# %% [markdown]
# ### Three ways to get the same number
# On hardware one runs $S(x)$ and then $S^\dagger(x')$ and records how often all qubits return 0. For the angle map the
# answer is also known in closed form, $\prod_i\cos^2\frac{x_i-x_i'}{2}$: this kernel needs no quantum computer.

# %%
rng = np.random.default_rng(0)

def inversion_test(feature_map, x, y):
    @qml.qnode(qml.device("default.qubit", wires=len(x)), diff_method=None)
    def circuit():
        feature_map(x); qml.adjoint(feature_map)(y)
        return qml.probs(wires=range(len(x)))
    return circuit()[0]

P = rng.uniform(-np.pi, np.pi, (6, 3))
closed_form = np.prod(np.cos((P[:, None] - P[None]) / 2) ** 2, axis=-1)
gap_circuit = max(abs(inversion_test(m, P[i], P[j]) - fidelity_kernel(m)(P, P)[i, j]) for m in (angle_map, iqp_map) for i in range(3) for j in range(3))
gap_closed = np.abs(fidelity_kernel(angle_map)(P, P) - closed_form).max()
smallest = min(np.linalg.eigvalsh(fidelity_kernel(m)(P, P)).min() for m in (angle_map, iqp_map))
print(f"circuit vs overlap {gap_circuit:.1e}; closed form vs overlap {gap_closed:.1e}; smallest eigenvalue {smallest:.2e}")

# %% [markdown]
# ### A fair classification test
# The two classes of iris used in the 2022 notes (setosa and versicolor) are linearly separable, so every method scores 100%.
# We use the harder pair, versicolor and virginica. The scaler sits inside the pipeline, so it never sees test data, and every
# model gets the same small grid for its regularisation $C$ and its length scale.

# %%
data = load_iris(); keep = data.target > 0
X, y = data.data[keep], data.target[keep]
scales = [0.1, 0.3, 1.0]
folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)
models = {
    "Linear SVM": (SVC(kernel="linear"), {"svc__C": [.1, 1, 10]}),
    "Gaussian SVM": (SVC(kernel="rbf"), {"svc__C": [.1, 1, 10], "svc__gamma": [s**2/2 for s in scales]}),
    "Angle kernel (product)": (SVC(), {"svc__C": [.1, 1, 10], "svc__kernel": [fidelity_kernel(angle_map, s) for s in scales]}),
    "IQP kernel (entangled)": (SVC(), {"svc__C": [.1, 1, 10], "svc__kernel": [fidelity_kernel(iqp_map, s) for s in scales]}),
}
scores, splits = {}, {}
for name, (svc, grid) in models.items():
    search = GridSearchCV(make_pipeline(StandardScaler(), svc), grid, cv=3)     # inner loop: tuning
    s = cross_val_score(search, X, y, cv=folds)                                 # outer loop: testing
    scores[name] = (s.mean(), s.std()); splits[name] = list(s)
    print(f"{name:24s} {s.mean():.3f} +- {s.std():.3f}")

# %% [markdown]
# The standard deviation over splits says how much a single accuracy varies, not how well a difference between two models is known.
# For that we compare the models split by split, with an interval that is corrected for the overlap of the training sets.

# %%
gains = {name: corrected_interval(np.array(s) - np.array(splits["Linear SVM"]), 1/4) for name, s in splits.items() if name != "Linear SVM"}
gains["IQP minus angle kernel"] = corrected_interval(np.array(splits["IQP kernel (entangled)"]) - np.array(splits["Angle kernel (product)"]), 1/4)
for name, (m, lo, hi) in gains.items(): print(f"{name:24s} {m:+.3f}  95% interval [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# ### Concentration
# For uniformly random inputs the angle kernel has mean $2^{-n}$ and variance $(3/8)^n-(1/4)^n$. We compare with the entangled
# map, and with a map whose inputs are shrunk by $1/\sqrt n$ (bandwidth tuning).

# %%
ns = np.arange(2, 11)
def off_diagonal(feature_map, n, scale=1.0, points=120):
    X = scale * np.random.default_rng(n).uniform(-np.pi, np.pi, (points, n))
    K = fidelity_kernel(feature_map)(X, X)
    return K[np.triu_indices(points, 1)]
curves = {"angle": [off_diagonal(angle_map, n) for n in ns], "iqp": [off_diagonal(iqp_map, n) for n in ns],
          "scaled": [off_diagonal(angle_map, n, 1/np.sqrt(n)) for n in ns]}

fig, ax = plt.subplots(figsize=(3.7, 2.6))
ax.semilogy(ns, (3/8)**ns - (1/4)**ns, color=RED, lw=1)
for key, c, m, lab in (("angle", RED, "o", "angle map"), ("iqp", VIOLET, "^", "entangled map"), ("scaled", BLUE, "s", r"angle map, inputs$/\sqrt{n}$")):
    ax.semilogy(ns, [np.var(k) for k in curves[key]], m, ls="" if key == "angle" else ":", color=c, ms=4, label=lab)
ax.set(xlabel="qubits $n$", ylabel="variance of $k(x,x')$", ylim=(1e-7, 1)); ax.legend(fontsize=8, loc="lower left"); save_figure(fig, "exp-concentration")
save_results("kernels", scores=scores, splits=splits, gains=gains, gap_circuit=gap_circuit, gap_closed=gap_closed, smallest=smallest,
             variances={k: [np.var(v) for v in c] for k, c in curves.items()}, means={k: [np.mean(v) for v in c] for k, c in curves.items()})
