"""Checks of the formulas in the notes that do not reuse the code of the notebooks.   Run:  pytest -q"""
import itertools
import json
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
