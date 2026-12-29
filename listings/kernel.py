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
