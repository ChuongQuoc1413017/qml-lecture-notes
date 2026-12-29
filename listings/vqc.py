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
