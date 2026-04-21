import numpy as np


def gradient_descent(X, y, lr=0.01, epochs=1000):
    m, n = X.shape
    theta = np.zeros(n)
    losses = []

    for _ in range(epochs):
        gradient = (1.0 / m) * (X.T @ (X @ theta - y))
        theta = theta - lr * gradient
        preds = X @ theta
        loss = (1.0 / m) * np.sum((preds - y) ** 2)
        losses.append(loss)

    return theta, np.array(losses)
