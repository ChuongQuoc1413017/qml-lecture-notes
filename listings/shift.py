def parameter_shift(f, theta, s=np.pi / 2):
    """Exact gradient of f from 2 evaluations per parameter (Pauli-rotation gates)."""
    grad = np.zeros(theta.shape)
    for k in np.ndindex(theta.shape):
        e = np.zeros(theta.shape); e[k] = s
        grad[k] = (f(theta + e) - f(theta - e)) / (2 * np.sin(s))
    return grad
