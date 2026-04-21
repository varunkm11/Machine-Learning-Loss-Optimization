import { Matrix, SingularValueDecomposition } from "ml-matrix";

export function gradientDescent(
  X: number[][],
  y: number[],
  lr: number,
  epochs: number
): { theta: number[]; losses: number[] } {
  const m = X.length;
  const n = X[0]?.length ?? 0;
  if (m === 0 || n === 0) throw new Error("Empty X");
  if (y.length !== m) throw new Error("X/y size mismatch");

  const Xmat = new Matrix(X);
  const yVec = Matrix.columnVector(y);

  let theta = Matrix.zeros(n, 1);
  const losses: number[] = [];

  for (let e = 0; e < epochs; e++) {
    // gradient = (1/m) * X^T (X theta - y)
    const preds = Xmat.mmul(theta);
    const diff = preds.sub(yVec);
    const gradient = Xmat.transpose().mmul(diff).mul(1 / m);

    theta = theta.sub(gradient.mul(lr));

    const preds2 = Xmat.mmul(theta);
    const diff2 = preds2.sub(yVec);
    const loss = diff2.clone().apply((i, j) => {
      const v = diff2.get(i, j);
      return v * v;
    });
    losses.push(loss.sum() / m);
  }

  return { theta: theta.to1DArray(), losses };
}

export function newtonMethod(
  X: number[][],
  y: number[],
  iterations: number,
  damping: number
): { theta: number[]; losses: number[] } {
  const m = X.length;
  const n = X[0]?.length ?? 0;
  if (m === 0 || n === 0) throw new Error("Empty X");
  if (y.length !== m) throw new Error("X/y size mismatch");

  const Xmat = new Matrix(X);
  const yVec = Matrix.columnVector(y);

  let theta = Matrix.zeros(n, 1);
  const losses: number[] = [];

  for (let it = 0; it < iterations; it++) {
    const preds = Xmat.mmul(theta);
    const diff = preds.sub(yVec);

    const gradient = Xmat.transpose().mmul(diff).mul(1 / m);
    const hessian = Xmat.transpose().mmul(Xmat).mul(1 / m);

    const step = pinv(hessian).mmul(gradient);
    theta = theta.sub(step.mul(damping));

    const preds2 = Xmat.mmul(theta);
    const diff2 = preds2.sub(yVec);
    const loss = diff2.clone().apply((i, j) => {
      const v = diff2.get(i, j);
      return v * v;
    });
    losses.push(loss.sum() / m);
  }

  return { theta: theta.to1DArray(), losses };
}

function pinv(A: Matrix, tol = 1e-12): Matrix {
  const svd = new SingularValueDecomposition(A, { autoTranspose: true });
  const U = svd.leftSingularVectors;
  const V = svd.rightSingularVectors;
  const s = svd.diagonal;

  // Build S^+ (pseudo-inverse of diagonal)
  const Sinv = Matrix.zeros(V.columns, U.columns);
  for (let i = 0; i < s.length; i++) {
    const si = s[i] ?? 0;
    if (Math.abs(si) > tol) Sinv.set(i, i, 1 / si);
  }

  return V.mmul(Sinv).mmul(U.transpose());
}
