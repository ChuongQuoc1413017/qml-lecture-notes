# %% [markdown]
# # 6. An honest benchmark
# Is the quantum model any good, and is it the *quantum* part that helps? Two controls answer this: classical models on the same splits, and the same
# circuit with its entangling gates removed. Every model uses fixed default settings, and all numbers are test accuracies over ten random splits.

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

LAYERS, STEPS = 3, 200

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
    predict = jax.jit(lambda p, X: jnp.sign(f(p, X)))
    def run(Xa, ya, Xb, yb, seed):
        r = np.random.default_rng(seed)
        p = {"w": jnp.array(r.normal(0, .3, (LAYERS, n, 3))), "s": jnp.ones(n), "v": jnp.ones(n), "b": jnp.array(0.)}
        p = train(p, jnp.array(Xa), jnp.array(ya))
        return float(np.mean(np.array(predict(p, jnp.array(Xb))) == yb))
    return run

# %%
iris, cancer = load_iris(), load_breast_cancer(); keep = iris.target > 0
datasets = {
    "Two moons": (*make_moons(200, noise=.25, random_state=0), None),
    "Iris (hard pair)": (iris.data[keep], iris.target[keep], None),
    "Breast cancer (4 PCA)": (cancer.data, cancer.target, 4),
}
SEEDS = 10
table = {}
for name, (X, y, pca) in datasets.items():
    y = 2 * (y == y.max()) - 1; dim = pca or X.shape[1]
    runners = {"VQC": fit_and_score(dim, True), "VQC, no entanglement": fit_and_score(dim, False)}
    acc = {k: [] for k in (*runners, "Logistic regression", "Gaussian SVM")}
    for seed in range(SEEDS):
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
        prep = make_pipeline(StandardScaler(), *( [PCA(pca, whiten=True)] if pca else [])).fit(Xa)      # fitted on training data only
        Xa, Xb = prep.transform(Xa), prep.transform(Xb)
        for k, run in runners.items(): acc[k].append(run(Xa, ya, Xb, yb, seed))
        acc["Logistic regression"].append(LogisticRegression().fit(Xa, ya).score(Xb, yb))
        acc["Gaussian SVM"].append(SVC().fit(Xa, ya).score(Xb, yb))
    table[name] = {k: (np.mean(v), np.std(v, ddof=1)) for k, v in acc.items()}
    diff = np.array(acc["VQC"]) - np.array(acc["VQC, no entanglement"])
    table[name]["entanglement gain"] = (diff.mean(), diff.std(ddof=1))
    print(name); [print(f"   {k:22s} {m:.3f} +- {s:.3f}") for k, (m, s) in table[name].items()]
save_results("benchmark", **table)
