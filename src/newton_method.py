import numpy as np


def newton_method(X, y, iterations=10, damping=1.0):
    m, n = X.shape
    theta = np.zeros(n)
    losses = []

    for _ in range(iterations):
        gradient = (1.0 / m) * (X.T @ (X @ theta - y))
        hessian = (1.0 / m) * (X.T @ X)
        step = np.linalg.pinv(hessian) @ gradient
        theta = theta - damping * step
        preds = X @ theta
        loss = (1.0 / m) * np.sum((preds - y) ** 2)
        losses.append(loss)

    return theta, np.array(losses)
