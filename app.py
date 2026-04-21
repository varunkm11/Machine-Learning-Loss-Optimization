import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import make_regression

from src.gradient_descent import gradient_descent
from src.newton_method import newton_method
from src.model import mse, prepare_features


st.set_page_config(page_title="Machine Learning Loss Optimization", layout="centered")
st.title("Machine Learning Loss Optimization")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    use_synthetic = st.checkbox("Use synthetic data", value=uploaded is None)

    st.header("Gradient Descent")
    lr = st.number_input("Learning rate", min_value=1e-5, max_value=1.0, value=0.01, step=0.01, format="%.5f")
    epochs = st.number_input("Epochs", min_value=10, max_value=10000, value=1000, step=10)

    st.header("Newton Method")
    newton_iter = st.number_input("Iterations", min_value=1, max_value=200, value=10, step=1)
    damping = st.number_input("Damping", min_value=0.1, max_value=1.0, value=1.0, step=0.1)


def load_data():
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "y" in df.columns:
            target_col = "y"
        elif "target" in df.columns:
            target_col = "target"
        else:
            target_col = df.columns[-1]
        X, y = prepare_features(df, target_col)
        return X, y, df, target_col

    X_raw, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
    df = pd.DataFrame({"x": X_raw.flatten(), "y": y})
    X, y = prepare_features(df, "y")
    return X, y, df, "y"


X, y, df, target_col = load_data()

theta_gd, loss_gd = gradient_descent(X, y, lr=lr, epochs=int(epochs))
theta_nm, loss_nm = newton_method(X, y, iterations=int(newton_iter), damping=float(damping))

y_pred_gd = X @ theta_gd
y_pred_nm = X @ theta_nm

col1, col2, col3 = st.columns(3)
col1.metric("GD Final Loss", f"{mse(y, y_pred_gd):.4f}")
col2.metric("Newton Final Loss", f"{mse(y, y_pred_nm):.4f}")
col3.metric("Features", f"{X.shape[1] - 1}")

st.subheader("Theta Values")
st.write({"Gradient Descent": theta_gd, "Newton": theta_nm})

st.subheader("Convergence")
fig1, ax1 = plt.subplots(figsize=(5, 3))
ax1.plot(loss_gd, label="Gradient Descent")
ax1.plot(np.arange(len(loss_nm)) * max(1, int(len(loss_gd) / max(1, len(loss_nm)))), loss_nm, label="Newton Method")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("MSE")
ax1.legend()
st.pyplot(fig1, use_container_width=False)

st.subheader("Predictions")
if X.shape[1] == 2:
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    ax2.scatter(df.drop(columns=[target_col]).to_numpy(), y, label="Data")
    ax2.plot(df.drop(columns=[target_col]).to_numpy(), y_pred_gd, color="red", label="Gradient Descent")
    ax2.plot(df.drop(columns=[target_col]).to_numpy(), y_pred_nm, color="green", label="Newton Method")
    ax2.legend()
    st.pyplot(fig2, use_container_width=False)
else:
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    ax2.scatter(y, y_pred_gd, label="GD", alpha=0.7)
    ax2.scatter(y, y_pred_nm, label="Newton", alpha=0.7)
    ax2.plot([y.min(), y.max()], [y.min(), y.max()], color="black", linewidth=1)
    ax2.set_xlabel("Actual")
    ax2.set_ylabel("Predicted")
    ax2.legend()
    st.pyplot(fig2, use_container_width=False)

st.subheader("Download Predictions")
out_df = df.copy()
out_df["pred_gd"] = y_pred_gd
out_df["pred_newton"] = y_pred_nm
csv_buffer = io.StringIO()
out_df.to_csv(csv_buffer, index=False)
st.download_button("Download CSV", csv_buffer.getvalue(), file_name="predictions.csv", mime="text/csv")
