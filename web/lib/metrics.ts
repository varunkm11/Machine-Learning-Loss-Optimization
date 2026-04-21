export function mse(yTrue: number[], yPred: number[]): number {
  const m = yTrue.length;
  if (m === 0) return NaN;
  let sum = 0;
  for (let i = 0; i < m; i++) {
    const d = (yPred[i] ?? 0) - (yTrue[i] ?? 0);
    sum += d * d;
  }
  return sum / m;
}
