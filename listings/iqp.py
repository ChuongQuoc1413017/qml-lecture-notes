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
