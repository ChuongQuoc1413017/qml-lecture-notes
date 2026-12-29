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
