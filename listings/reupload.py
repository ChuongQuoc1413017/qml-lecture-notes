dev = qml.device("default.qubit", wires=1)

@qml.qnode(dev, interface="jax")
def model(theta, x):
    """Data re-uploading: trainable gates W_0, ..., W_L around L uploads of x."""
    qml.Rot(*theta[0], wires=0)
    for angles in theta[1:]:
        qml.RX(x, wires=0)            # upload x once more
        qml.Rot(*angles, wires=0)     # trainable rotation
    return qml.expval(qml.PauliZ(0))
