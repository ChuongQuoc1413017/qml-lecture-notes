# %% [markdown]
# # 6. An honest benchmark
# Is the quantum model any good, and is it the *quantum* part that helps? Two controls answer this: classical models on the same splits, and the same
# circuit with its entangling gates removed. Every model uses fixed default settings, and all
# numbers are test accuracies over ten random splits. The quantum models are trained from three random starts on every split.

# %%
import numpy as np
import jax, jax.numpy as jnp
import pennylane as qml
from sklearn.datasets import load_breast_cancer, load_iris, make_moons
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import *

# %%
# [snippet: vqc]
def make_classifier(n, entangled):
    @qml.qnode(qml.device("default.qubit", wires=n), interface="jax")
    def f(params, x):
        for layer in params["w"]:                          # re-uploading layers
            for i in range(n):
                qml.RY(params["s"][i] * x[i], wires=i)     # trainable input scale
                qml.Rot(*layer[i], wires=i)
            if entangled:
                for i in range(n - 1):
                    qml.CZ(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]
    return lambda p, x: jnp.dot(jnp.stack(f(p, x)), p["v"]) + p["b"]
# [end]

LAYERS, STEPS, STARTS = 3, 200, 3

def fit_and_score(n, entangled):
    f = jax.vmap(make_classifier(n, entangled), (None, 0))
    loss = lambda p, X, y: jnp.mean(jnp.logaddexp(0, -y * f(p, X)))       # logistic loss, y = +-1
    vg = jax.value_and_grad(loss)
    @jax.jit
    def train(p, X, y):
        zero = jax.tree.map(jnp.zeros_like, p)
        def step(state, t):
            p, m, v = state; _, g = vg(p, X, y)
            m = jax.tree.map(lambda a, b: .9*a + .1*b, m, g); v = jax.tree.map(lambda a, b: .999*a + .001*b**2, v, g)
            p = jax.tree.map(lambda q, a, b: q - .05*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t)) + 1e-8), p, m, v)
            return (p, m, v), None
        return jax.lax.scan(step, (p, zero, zero), jnp.arange(1, STEPS+1))[0][0]
    train_all = jax.jit(jax.vmap(train, (0, None, None)))                 # all starts at once
    predict = jax.jit(jax.vmap(lambda p, X: jnp.sign(f(p, X)), (0, None)))
    def run(Xa, ya, Xb, yb, seed):
        w = np.random.default_rng(seed).normal(0, .3, (STARTS, LAYERS, n, 3))
        p = {"w": jnp.array(w), "s": jnp.ones((STARTS, n)), "v": jnp.ones((STARTS, n)), "b": jnp.zeros(STARTS)}
        p = train_all(p, jnp.array(Xa), jnp.array(ya))
        return np.mean(np.array(predict(p, jnp.array(Xb))) == yb, axis=1)  # one accuracy per start
    return run

# %%
iris, cancer = load_iris(), load_breast_cancer(); keep = iris.target > 0
datasets = {
    "Two moons": (*make_moons(200, noise=.25, random_state=0), None),
    "Iris (hard pair)": (iris.data[keep], iris.target[keep], None),
    "Breast cancer (4 PCA)": (cancer.data, cancer.target, 4),
}
SEEDS = 10
table, splits, gains, start_spread = {}, {}, {}, {}
for name, (X, y, pca) in datasets.items():
    y = 2 * (y == y.max()) - 1; dim = pca or X.shape[1]
    runners = {"VQC": fit_and_score(dim, True), "VQC, no entanglement": fit_and_score(dim, False)}
    acc = {k: [] for k in (*runners, "Logistic regression", "Gaussian SVM")}
    for seed in range(SEEDS):
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
        prep = make_pipeline(StandardScaler(), *( [PCA(pca, whiten=True)] if pca else [])).fit(Xa)      # fitted on training data only
        Xa, Xb = prep.transform(Xa), prep.transform(Xb)
        for k, run in runners.items(): acc[k].append(list(run(Xa, ya, Xb, yb, seed)))
        acc["Logistic regression"].append(LogisticRegression().fit(Xa, ya).score(Xb, yb))
        acc["Gaussian SVM"].append(SVC().fit(Xa, ya).score(Xb, yb))
    splits[name] = acc; per_split = {k: np.array([np.mean(a) for a in v]) for k, v in acc.items()}      # starts are averaged first
    table[name] = {k: (v.mean(), v.std(ddof=1)) for k, v in per_split.items()}
    start_spread[name] = {k: np.mean([np.std(a, ddof=1) for a in acc[k]]) for k in runners}
    gains[name] = {"entanglement": corrected_interval(per_split["VQC"] - per_split["VQC, no entanglement"], 3/7),
                   **{k: corrected_interval(per_split["VQC"] - per_split[k], 3/7) for k in ("Logistic regression", "Gaussian SVM")}}
    print(name); [print(f"   {k:22s} {m:.3f} +- {s:.3f}") for k, (m, s) in table[name].items()]
    [print(f"   VQC minus {k:22s} {m:+.3f}  95% interval [{lo:+.3f}, {hi:+.3f}]") for k, (m, lo, hi) in gains[name].items()]
    print("   spread over starts:", {k: round(float(v), 3) for k, v in start_spread[name].items()})
save_results("benchmark", scores=table, gains=gains, start_spread=start_spread)
save_results("benchmark_splits", **splits)      # accuracy of every split (and start)
