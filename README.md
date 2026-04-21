# Loss Optimization in Machine Learning using Newton's Method

## Overview
This project compares Gradient Descent and Newton's Method for minimizing mean squared error (MSE) in linear regression. It includes a CLI workflow and a Streamlit frontend for uploading data and visualizing convergence.

## Project Structure
```
loss-optimization-newton/
├── data/
│   └── sample_dataset.csv
├── src/
│   ├── gradient_descent.py
│   ├── newton_method.py
│   └── model.py
├── notebooks/
│   └── comparison.ipynb
├── results/
│   └── graphs.png
├── app.py
├── main.py
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt
```

## Run CLI Demo
```bash
python main.py
```

## Run Streamlit Frontend
```bash
streamlit run app.py
```

## Run Web Frontend (Vercel-ready)
This repo now also includes a Next.js web frontend under `web/` that reproduces the Streamlit UI (upload CSV, tune GD/Newton params, view convergence + prediction plots, download predictions).

```bash
cd web
npm install
npm run dev
```

Then open:
- http://localhost:3000

## Deploy to Vercel
Vercel does not run Streamlit servers directly, so deploy the `web/` frontend.

1) Push this repository to GitHub.
2) In Vercel: **New Project** → import the repo.
3) Set **Root Directory** to `web`.
4) Keep defaults:
	- Build Command: `npm run build`
	- Output: (auto)
	- Install Command: `npm install`
5) Deploy.

## CSV Format
- Your CSV should include numeric feature columns and a numeric target column.
- If a column named `y` or `target` exists, it is used as the target.
- Otherwise, the last column is treated as the target.
