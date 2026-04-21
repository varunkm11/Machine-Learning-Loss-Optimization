import numpy as np


def add_intercept(X):
    m = X.shape[0]
    return np.hstack([np.ones((m, 1)), X])


def mse(y_true, y_pred):
    m = y_true.shape[0]
    return (1.0 / m) * np.sum((y_pred - y_true) ** 2)


def prepare_features(df, target_col):
    y = df[target_col].to_numpy(dtype=float)
    X = df.drop(columns=[target_col]).to_numpy(dtype=float)
    X = add_intercept(X)
    return X, y
