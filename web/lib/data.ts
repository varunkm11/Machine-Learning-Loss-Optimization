export type DataRow = Record<string, number>;
export type DataRows = DataRow[];

export type PreparedDataset = {
  X: number[][];
  y: number[];
  rows: DataRows;
  targetCol: string;
  featureCols: string[];
};

export function prepareFromRows(rows: DataRows, targetCol: string): PreparedDataset {
  if (!rows.length) throw new Error("No rows");
  const cols = Object.keys(rows[0] ?? {});
  if (cols.length < 2) throw new Error("Need at least 1 feature and 1 target");

  const featureCols = cols.filter((c) => c !== targetCol);
  if (!featureCols.length) throw new Error("No feature columns");

  const X: number[][] = new Array(rows.length);
  const y: number[] = new Array(rows.length);

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    const row: number[] = new Array(featureCols.length + 1);
    row[0] = 1; // intercept

    for (let j = 0; j < featureCols.length; j++) {
      const col = featureCols[j]!;
      const v = r[col];
      if (!Number.isFinite(v)) throw new Error(`Non-numeric value in feature column: ${col}`);
      row[j + 1] = v;
    }

    const t = r[targetCol];
    if (!Number.isFinite(t)) throw new Error(`Non-numeric value in target column: ${targetCol}`);

    X[i] = row;
    y[i] = t;
  }

  return { X, y, rows, targetCol, featureCols };
}

export function synthesizeRegressionRows(
  nSamples: number,
  nFeatures: number,
  noiseStd: number,
  seed: number
): { rows: DataRows; targetCol: string } {
  const rng = mulberry32(seed >>> 0);

  // Create a random true theta (including intercept)
  const trueTheta: number[] = new Array(nFeatures + 1);
  trueTheta[0] = randn(rng) * 2; // intercept
  for (let j = 1; j < trueTheta.length; j++) trueTheta[j] = randn(rng) * 5;

  const rows: DataRows = [];
  for (let i = 0; i < nSamples; i++) {
    const row: DataRow = {};
    let y = trueTheta[0]!;

    for (let f = 0; f < nFeatures; f++) {
      const x = randn(rng) * 2;
      row[`x${f + 1}`] = x;
      y += x * (trueTheta[f + 1] ?? 0);
    }

    y += randn(rng) * noiseStd;
    row.y = y;
    rows.push(row);
  }

  return { rows, targetCol: "y" };
}

function mulberry32(a: number): () => number {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  // Box-Muller transform
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}
