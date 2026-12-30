"""Checks of the formulas and quoted numbers with independent code, and of the listings themselves.   Run:  pytest -q"""
import itertools
import json
import re
from pathlib import Path
import numpy as np
import pytest

rng = np.random.default_rng(0)
I, X, Y, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])
rot = lambda P, t: np.cos(t/2) * np.eye(len(P)) - 1j * np.sin(t/2) * P
results = lambda name: json.loads((Path(__file__).parent.parent / "results" / f"{name}.json").read_text())

def haar(d, m):
    a = rng.normal(size=(m, d, d)) + 1j * rng.normal(size=(m, d, d)); q, r = np.linalg.qr(a)
    ph = np.einsum("mii->mi", r); return q * (ph / abs(ph))[:, None, :]

def test_parameter_shift_any_s():
    U, O = haar(2, 1)[0], Z; C = lambda t: (rot(X, t) @ U[:, 0]).conj() @ O @ (rot(X, t) @ U[:, 0])
    t, h = 0.7, 1e-6; d = (C(t+h) - C(t-h)) / (2*h)
    for s in (0.3, 1.1, np.pi/2): assert np.isclose((C(t+s) - C(t-s)) / (2*np.sin(s)), d, atol=1e-7)

def test_dense_angle_encoding_is_normalised_and_distinct():
    a, b = rng.uniform(0, np.pi, 2); v = rot(Z, b) @ rot(Y, a) @ np.array([1, 0])
    assert np.allclose(v, np.exp(-1j*b/2) * np.array([np.cos(a/2), np.exp(1j*b) * np.sin(a/2)])) and np.isclose(np.linalg.norm(v), 1)

def test_haar_variance():
    n = 3; d = 2**n; O = np.kron(Z, np.eye(4)); c = np.einsum("mi,ij,mj->m", (u := haar(d, 40000)[:, :, 0]).conj(), O, u).real
    assert abs(c.mean()) < .01 and np.isclose(c.var(), 1/(d+1), rtol=.05)

def test_product_variances():
    for n in (1, 2, 4):
        p = np.cos(rng.uniform(0, 2*np.pi, (400000, n))/2)**2
        assert np.isclose(np.var(p.prod(1)), (3/8)**n - (1/4)**n, rtol=.03) and np.isclose(np.var(p.mean(1)), 1/(8*n), rtol=.03)

def test_dla_dimensions_and_variances():
    r = results("plateaus")
    for n, d in r["dla"].items():
        n = int(n); assert d == {"matchgate": n*(2*n-1), "chain": 4**n-1, "ring": (4**n-(-2)**n)//2}
    assert r["dla_check"] == 36
    for name, f in (("generic", lambda n: 1/(2**n+1)), ("matchgate", lambda n: 1/(2*n-1)), ("ring", lambda n: 1/(2**n-(-1)**n))):
        for n, (v, e) in r[name].items(): assert abs(v - f(int(n))) < 4*e, (name, n)

def test_kernel_is_positive_and_matches_theory():
    r = results("kernels"); assert r["gap_circuit"] < 1e-12 and r["gap_closed"] < 1e-12 and r["smallest"] > -1e-10
    x = rng.uniform(-np.pi, np.pi, (2, 300000, 3)); k = np.prod(np.cos((x[0]-x[1])/2)**2, axis=1)
    assert np.isclose(k.mean(), 1/8, rtol=.02) and np.isclose(k.var(), (3/8)**3-(1/4)**3, rtol=.04)

def test_iqp_formula_from_matrices():
    n = 3; G = np.array([[1,0,0],[0,1,1],[1,1,1],[1,0,1]]); th = rng.uniform(-2, 2, 4); word = lambda g, P: np.kron(np.kron(*(P if b else I for b in g[:2])), P if g[2] else I)
    U = np.eye(8, dtype=complex)
    for t, g in zip(th, G): U = (np.cos(t)*np.eye(8) + 1j*np.sin(t)*word(g, X)) @ U
    zs = np.array(list(itertools.product((0, 1), repeat=n))); psi = U[:, 0]
    for a in zs:
        lhs = (psi.conj() @ word(a, Z) @ psi).real
        rhs = np.mean(np.cos(((-1.)**(zs @ G.T)) @ (th * (1 - (-1.)**(G @ a)))))
        assert np.isclose(lhs, rhs)

def test_mmd_is_an_average_of_z_strings():
    n, sigma = 3, 1.3; zs = np.array(list(itertools.product((0, 1), repeat=n))); p, q = rng.dirichlet(np.ones(8), 2)
    K = np.exp(-(zs[:, None] ^ zs[None]).sum(-1) / (2*sigma**2)); b = (1 - np.exp(-1/(2*sigma**2)))/2
    w = b**zs.sum(1) * (1-b)**(n - zs.sum(1)); S = (-1.)**(zs @ zs.T)
    assert np.isclose((p-q) @ K @ (p-q), w @ (S @ (p-q))**2)

def test_fourier_cutoff():
    r = results("fourier"); assert max(r["leak_L1"], r["leak_L3"]) < 1e-12 and r["mse_L3"] < r["mse_L1"]

def test_numbers_quoted_in_the_text():
    f, s, p, q = (results(n) for n in ("fourier", "shift", "plateaus", "iqp")); r = lambda x, k: round(x, k)
    assert (r(f["mse_L1"], 3), r(f["mse_L3"], 4)) == (0.067, 0.0012)
    assert (r(s["ps_opt"], 3), r(s["fd_best"], 3), r(s["fd_small"], 1)) == (0.010, 0.052, 2.1)
    assert abs(p["depth"]["10"][0] - .079) < .001 and abs(p["depth"]["30"][0] - .032) < .001 and abs(p["depth"]["50"][0] - 1/33) < .0012
    assert q["parameters"] == 820 and q["gap"] < 5e-14
    t = {d: {k: r(v["two_body"][0], 3) for k, v in rows.items()} for d, rows in q["summary"].items()}
    assert t["chain"]["Chow-Liu tree"] < 1.1 * t["chain"]["true distribution (floor)"] and t["chain"]["trained IQP"] > 2 * t["chain"]["Chow-Liu tree"]
    assert t["patterns"]["mixture of 4 products"] <= t["patterns"]["training set"] and abs(t["patterns"]["trained IQP"] - t["patterns"]["Chow-Liu tree"]) < .014
    assert (r(min(q["mmd_drop"]["chain"]), 2), r(max(q["mmd_drop"]["chain"]), 2)) == (.07, .33) and r(q["fluctuation"], 2) == .10
    assert (r(min(q["two_body_drop"]["chain"]), 2), r(max(q["two_body_drop"]["chain"]), 2)) == (.21, .30)
    b, k = results("benchmark"), results("kernels")
    assert [r(v, 3) for v in b["gains"]["Two moons"]["Logistic regression"]] == [.106, .027, .185]
    assert all(lo < 0 < hi for d, g in b["gains"].items() for m, (_, lo, hi) in g.items() if (d, m) != ("Two moons", "Logistic regression"))
    assert max(v for g in b["start_spread"].values() for v in g.values()) < .0205
    assert [r(v, 3) for v in k["gains"]["IQP minus angle kernel"]] == [-.010, -.040, .020] and all(lo < 0 < hi for _, lo, hi in k["gains"].values())

def test_type_of_the_ring_algebra():
    for n in (3, 4):
        kron = lambda ms: ms[0] if len(ms) == 1 else np.kron(ms[0], kron(ms[1:])); J = kron([Y]*n); assert np.allclose(J.T, (-1)**n * J)
        for w in itertools.product((I, X, Y, Z), repeat=n):
            P = kron(list(w)); assert np.allclose(P.T @ J + J @ P, 0) == (sum(m is not I for m in w) % 2 == 1)

def test_solution_of_the_matchgate_exercise():
    n, m = 3, 40000; z = 1 - 2*np.array(list(itertools.product((0, 1), repeat=n))); psi = np.zeros((m, 8), complex); psi[:, 0] = 1
    for _ in range(18):
        psi *= np.exp(-.5j * rng.uniform(0, 2*np.pi, (m, n)) @ z.T)
        for flip in (6, 3): t = rng.uniform(0, np.pi, (m, 1)); psi = np.cos(t)*psi - 1j*np.sin(t)*psi[:, np.arange(8) ^ flip]
    assert np.isclose((abs(psi)**2 @ (z[:, 0]*z[:, 1])).var(), 1/5, rtol=.04)

def test_classical_competitors():
    source = (Path(__file__).parent / "05_iqp_born_machine.py").read_text(); n = 4
    space = dict(np=np, n=n); exec(source[source.index("def chow_liu"):source.index("# %% [markdown]\n# ### Evaluation")], space)
    A = np.array(list(itertools.product((0, 1), repeat=n))); m = 100000
    flips = rng.random((m, n)) > .85; flips[:, 0] = rng.random(m) < .3; chain = np.cumsum(flips, 1) % 2
    c = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 1, 0]]); patterns = c[rng.integers(0, 4, m)] ^ (rng.random((m, n)) < .05)
    truth = lambda D: (1 - 2*((D @ A.T) % 2)).mean(0)
    assert np.abs(space["chow_liu"](chain)(A) - truth(chain)).max() < .012
    assert np.abs(space["mixture"](patterns[:5000], starts=5)(A) - truth(patterns)).max() < .06

def test_corrected_interval():
    space = {}; source = (Path(__file__).parent / "common.py").read_text(); from scipy.stats import t
    exec(source[source.index("def corrected_interval"):source.index("def adam")], dict(np=np, student_t=t), space)
    m, lo, hi = space["corrected_interval"]([0., 1., 2.], .5); half = 4.302653 * np.sqrt((1/3 + .5) * 1.); assert np.allclose((m, lo, hi), (1, 1-half, 1+half))


# --- The code of the listings, compared with the independent formulas above ---
HERE = Path(__file__).parent

def listing(name):
    """Run listings/<name>.py and return what it defines."""
    import jax, jax.numpy as jnp, pennylane as qml
    jax.config.update("jax_enable_x64", True)
    space = dict(np=np, jax=jax, jnp=jnp, qml=qml, itertools=itertools)
    exec((HERE.parent / "listings" / f"{name}.py").read_text(), space); return space

def test_listings_are_extracted_from_the_scripts():
    found = {}
    for path in HERE.glob("0*.py"): found.update(re.findall(r"# \[snippet: (\w+)\]\n(.*?)# \[end\]", path.read_text(), re.S))
    assert set(found) == {p.stem for p in (HERE.parent / "listings").glob("*.py")}
    for name, body in found.items(): assert (HERE.parent / "listings" / f"{name}.py").read_text() == body.rstrip() + "\n", name

def test_listing_reupload():
    model = listing("reupload")["model"]; grid = 2*np.pi*np.arange(16)/16
    for L in (1, 2):
        th = rng.uniform(0, 2*np.pi, (L+1, 3)); c = np.abs(np.fft.fft([float(model(th, x)) for x in grid])) / 16
        assert c[L+1:16-L].max() < 1e-12 and c[L] > 1e-6

def test_listing_shift():
    f = lambda t: np.cos(t[0, 0]) * np.sin(t[0, 1]) + np.cos(t[1, 0]) * np.cos(t[1, 1]); t = rng.uniform(0, 6, (2, 2))
    exact = np.array([[-np.sin(t[0, 0])*np.sin(t[0, 1]), np.cos(t[0, 0])*np.cos(t[0, 1])], [-np.sin(t[1, 0])*np.cos(t[1, 1]), -np.cos(t[1, 0])*np.sin(t[1, 1])]])
    for s in (0.3, np.pi/2): assert np.allclose(listing("shift")["parameter_shift"](f, t, s), exact)

def test_listing_ansatze():
    space = listing("ansatze"); qml = space["qml"]; n = 3; th = rng.uniform(0, 6, (2, n, 2)); word = lambda ops: np.kron(np.kron(*ops[:2]), ops[2])
    on = lambda P, *sites: word([P if i in sites else I for i in range(n)])
    cz = lambda a, b: (np.eye(8) + on(Z, a) + on(Z, b) - on(Z, a) @ on(Z, b)) / 2
    for name, ring in (("hardware_efficient", False), ("hardware_efficient", True), ("matchgate", None)):
        U = np.eye(8)
        for layer in th:
            for i in range(n): U = (rot(on(Z, i), layer[i, 0]) if ring is None else rot(on(Z, i), layer[i, 1]) @ rot(on(Y, i), layer[i, 0])) @ U
            for i in range(n if ring else n-1): U = (rot(on(X, i, i+1), layer[i, 1]) if ring is None else cz(i, (i+1) % n)) @ U
        circuit = (lambda: space[name](th, n)) if ring is None else (lambda: space[name](th, n, ring=ring))
        assert np.allclose(qml.matrix(circuit, wire_order=range(n))(), U), (name, ring)

def test_listing_dla_ring_has_all_odd_words():
    dla = listing("dla")["dla"]
    for n in (3, 6, 7):
        b = lambda i: 1 << (i % n); local = [(b(i), b(i)) for i in range(n)] + [(0, b(i)) for i in range(n)]
        words = dla(local + [(b(i), b(i-1) | b(i+1)) for i in range(n)])
        assert len(words) == (4**n - (-2)**n)//2 and all((x | z).bit_count() % 2 for x, z in words)
        assert dla(local + [(b(i), b(i-1) | b(i+1)) for i in range(1, n-1)]) == words       # the proof uses consecutive triples only

def test_listing_kernel():
    space = listing("kernel"); x = rng.uniform(-3, 3, (5, 3)); s = .7
    assert np.allclose(space["fidelity_kernel"](space["angle_map"], s)(x, x), np.prod(np.cos(s*(x[:, None]-x[None])/2)**2, -1))
    H = (X + Z)/np.sqrt(2); H3 = np.kron(np.kron(H, H), H); z = 1 - 2*np.array(list(itertools.product((0, 1), repeat=3)))
    def state(v):
        D = np.exp(-.5j*(z @ v + z[:, 0]*z[:, 1]*v[0]*v[1] + z[:, 1]*z[:, 2]*v[1]*v[2])); return D * (H3 @ (D * H3[:, 0]))
    psi = np.array([state(v) for v in x])
    assert np.allclose(space["fidelity_kernel"](space["iqp_map"])(x, x), abs(psi.conj() @ psi.T)**2)

def test_listing_iqp():
    space = listing("iqp"); n = 3; G = space["pair_generators"](n); assert sorted(map(tuple, G)) == sorted(g for g in itertools.product((0, 1), repeat=n) if sum(g) in (1, 2))
    th = rng.uniform(-1, 1, len(G)); zs = np.array(list(itertools.product((0, 1), repeat=n))); psi = np.eye(8, dtype=complex)[0]
    for t, g in zip(th, G): psi = np.cos(t)*psi + 1j*np.sin(t)*np.kron(np.kron(*(X if b else I for b in g[:2])), X if g[2] else I) @ psi
    p = abs(psi)**2; signs = (-1.)**(zs @ zs.T)
    assert np.allclose(space["z_expectations"](th, G, zs, zs), signs @ p)
    data = zs[rng.choice(8, 200, p=rng.dirichlet(np.ones(8)))]; q = np.bincount(data @ [4, 2, 1], minlength=8)/200; sigma = 1.1
    K = np.exp(-(zs[:, None] ^ zs[None]).sum(-1) / (2*sigma**2)); exact = (p-q) @ K @ (p-q)
    est = np.mean([space["mmd_loss"](th, G, data, space["jax"].random.PRNGKey(k), sigma, 2000, 20000) for k in range(5)])
    assert np.isclose(est, exact, rtol=.1)

def test_listing_vqc():
    make = listing("vqc")["make_classifier"]; n = 2; w = rng.uniform(-2, 2, (2, n, 3)); s, v, x = rng.uniform(-1, 1, (3, n)); CZ = np.diag([1, 1, 1, -1.])
    for entangled in (False, True):
        psi = np.eye(4, dtype=complex)[0]
        for layer in w:
            psi = np.kron(*(rot(Z, l[2]) @ rot(Y, l[1]) @ rot(Z, l[0]) @ rot(Y, si*xi) for l, si, xi in zip(layer, s, x))) @ psi
            if entangled: psi = CZ @ psi
        z = [(psi.conj() @ np.kron(*o) @ psi).real for o in ((Z, I), (I, Z))]
        assert np.isclose(float(make(n, entangled)(dict(w=w, s=s, v=v, b=.3), x)), v @ z + .3)
