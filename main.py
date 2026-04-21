import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression

from src.gradient_descent import gradient_descent
from src.newton_method import newton_method
from src.model import mse, prepare_features


def load_data(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        if "y" in df.columns:
            target_col = "y"
        elif "target" in df.columns:
            target_col = "target"
        else:
            target_col = df.columns[-1]
        X, y = prepare_features(df, target_col)
        return X, y

    X_raw, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
    X = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Compare Gradient Descent vs Newton's Method")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV file")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate for GD")
    parser.add_argument("--epochs", type=int, default=1000, help="Epochs for GD")
    parser.add_argument("--newton-iter", type=int, default=10, help="Iterations for Newton")
    args = parser.parse_args()

    X, y = load_data(args.csv)

    theta_gd, loss_gd = gradient_descent(X, y, lr=args.lr, epochs=args.epochs)
    theta_nm, loss_nm = newton_method(X, y, iterations=args.newton_iter)

    y_pred_gd = X @ theta_gd
    y_pred_nm = X @ theta_nm

    print("GD Loss:", mse(y, y_pred_gd))
    print("Newton Loss:", mse(y, y_pred_nm))
    print("GD Theta:", theta_gd)
    print("Newton Theta:", theta_nm)


if __name__ == "__main__":
    main()
