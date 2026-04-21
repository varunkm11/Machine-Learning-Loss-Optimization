"use client";

import React, { useMemo, useState } from "react";
import Papa from "papaparse";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Legend,
  Tooltip,
  Filler,
  Title
} from "chart.js";
import { Line, Scatter } from "react-chartjs-2";

import { prepareFromRows, synthesizeRegressionRows, type DataRows } from "../lib/data";
import { gradientDescent, newtonMethod } from "../lib/optimizers";
import { mse } from "../lib/metrics";
import { buildDownloadCsv } from "../lib/csv";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Legend, Tooltip, Filler, Title);

export default function HomePage() {
  const [useSynthetic, setUseSynthetic] = useState(true);
  const [lr, setLr] = useState(0.01);
  const [epochs, setEpochs] = useState(1000);
  const [newtonIter, setNewtonIter] = useState(10);
  const [damping, setDamping] = useState(1.0);

  const [rows, setRows] = useState<DataRows | null>(null);
  const [targetCol, setTargetCol] = useState<string | null>(null);
  const [featureCols, setFeatureCols] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const dataset = useMemo(() => {
    if (useSynthetic || !rows) {
      const syn = synthesizeRegressionRows(100, 1, 10, 42);
      return prepareFromRows(syn.rows, syn.targetCol);
    }
    if (!targetCol) return null;
    return prepareFromRows(rows, targetCol);
  }, [useSynthetic, rows, targetCol]);

  const [result, setResult] = useState<{
    thetaGd: number[];
    lossGd: number[];
    thetaNm: number[];
    lossNm: number[];
    yPredGd: number[];
    yPredNm: number[];
  } | null>(null);

  function inferTarget(columns: string[]): string {
    const lower = columns.map((c) => c.toLowerCase());
    const yIndex = lower.indexOf("y");
    if (yIndex >= 0) return columns[yIndex];
    const tIndex = lower.indexOf("target");
    if (tIndex >= 0) return columns[tIndex];
    return columns[columns.length - 1];
  }

  async function onFile(file: File) {
    setError(null);
    setResult(null);

    const text = await file.text();
    const parsed = Papa.parse<Record<string, unknown>>(text, {
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true
    });

    if (parsed.errors?.length) {
      setError(parsed.errors[0]?.message ?? "Failed to parse CSV");
      return;
    }

    const data = (parsed.data ?? []).filter((r) => r && Object.keys(r).length > 0);
    if (!data.length) {
      setError("CSV contains no rows");
      return;
    }

    const cols = Object.keys(data[0] ?? {}).filter(Boolean);
    if (cols.length < 2) {
      setError("CSV needs at least 1 feature and 1 target column");
      return;
    }

    const inferredTarget = inferTarget(cols);
    const feats = cols.filter((c) => c !== inferredTarget);

    // Ensure numeric-only rows (Streamlit version expects numeric)
    const numericRows: Record<string, number>[] = [];
    for (const r of data) {
      const out: Record<string, number> = {};
      let ok = true;
      for (const c of cols) {
        const v = r[c];
        const num = typeof v === "number" ? v : Number(v);
        if (!Number.isFinite(num)) {
          ok = false;
          break;
        }
        out[c] = num;
      }
      if (ok) numericRows.push(out);
    }

    if (numericRows.length < 2) {
      setError("CSV must contain numeric columns (could not parse enough numeric rows)");
      return;
    }

    setRows(numericRows);
    setTargetCol(inferredTarget);
    setFeatureCols(feats);
    setUseSynthetic(false);
  }

  function run() {
    if (!dataset) return;

    const { X, y } = dataset;

    const gd = gradientDescent(X, y, lr, epochs);
    const nm = newtonMethod(X, y, newtonIter, damping);

    const yPredGd = multiplyMatVec(X, gd.theta);
    const yPredNm = multiplyMatVec(X, nm.theta);

    setResult({
      thetaGd: gd.theta,
      lossGd: gd.losses,
      thetaNm: nm.theta,
      lossNm: nm.losses,
      yPredGd,
      yPredNm
    });
  }

  const metrics = useMemo(() => {
    if (!dataset || !result) return null;
    const { X, y } = dataset;
    const features = X[0]?.length ? X[0].length - 1 : 0;
    return {
      gdFinal: mse(y, result.yPredGd),
      nmFinal: mse(y, result.yPredNm),
      features
    };
  }, [dataset, result]);

  const convergenceChart = useMemo(() => {
    if (!result) return null;
    const gdLen = result.lossGd.length;
    const nmLen = result.lossNm.length;
    const scale = Math.max(1, Math.floor(gdLen / Math.max(1, nmLen)));

    const gdPoints = result.lossGd.map((v, i) => ({ x: i, y: v }));
    const nmPoints = result.lossNm.map((v, i) => ({ x: i * scale, y: v }));

    return {
      data: {
        datasets: [
          {
            label: "Gradient Descent",
            data: gdPoints,
            borderColor: "#2563eb",
            backgroundColor: "rgba(37, 99, 235, 0.1)",
            showLine: true,
            pointRadius: 0,
            tension: 0.2
          },
          {
            label: "Newton Method",
            data: nmPoints,
            borderColor: "#16a34a",
            backgroundColor: "rgba(22, 163, 74, 0.1)",
            showLine: true,
            pointRadius: 3,
            tension: 0.2
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        parsing: false as const,
        plugins: {
          title: { display: false },
          legend: { position: "top" as const }
        },
        scales: {
          x: { type: "linear" as const, title: { display: true, text: "Iteration" } },
          y: { title: { display: true, text: "MSE" } }
        }
      }
    };
  }, [result]);

  const predictionCharts = useMemo(() => {
    if (!dataset || !result) return null;
    const { X, y, rows: usedRows, targetCol: usedTarget, featureCols: usedFeatures } = dataset;

    const featureCount = X[0].length - 1;
    if (featureCount === 1) {
      const xCol = usedFeatures[0]!;
      const pts = usedRows.map((r, idx) => ({ x: r[xCol]!, y: y[idx]! }));
      const sorted = usedRows
        .map((r, idx) => ({ x: r[xCol]!, idx }))
        .sort((a, b) => a.x - b.x);

      const gdLine = sorted.map(({ x, idx }) => ({ x, y: result.yPredGd[idx]! }));
      const nmLine = sorted.map(({ x, idx }) => ({ x, y: result.yPredNm[idx]! }));

      return {
        kind: "one-feature" as const,
        data: {
          datasets: [
            {
              label: "Data",
              data: pts,
              borderColor: "#111827",
              backgroundColor: "rgba(17,24,39,0.35)",
              showLine: false,
              pointRadius: 3
            },
            {
              label: "Gradient Descent",
              data: gdLine,
              borderColor: "#dc2626",
              backgroundColor: "rgba(220,38,38,0.1)",
              showLine: true,
              pointRadius: 0,
              tension: 0
            },
            {
              label: "Newton Method",
              data: nmLine,
              borderColor: "#16a34a",
              backgroundColor: "rgba(22,163,74,0.1)",
              showLine: true,
              pointRadius: 0,
              tension: 0
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          parsing: false as const,
          plugins: {
            legend: { position: "top" as const }
          },
          scales: {
            x: { type: "linear" as const, title: { display: true, text: xCol } },
            y: { title: { display: true, text: usedTarget } }
          }
        }
      };
    }

    const actual = y;
    const gdPts = actual.map((v, i) => ({ x: v, y: result.yPredGd[i]! }));
    const nmPts = actual.map((v, i) => ({ x: v, y: result.yPredNm[i]! }));
    const minY = Math.min(...actual);
    const maxY = Math.max(...actual);
    const diag = [
      { x: minY, y: minY },
      { x: maxY, y: maxY }
    ];

    return {
      kind: "multi-feature" as const,
      data: {
        datasets: [
          {
            label: "GD",
            data: gdPts,
            borderColor: "#2563eb",
            backgroundColor: "rgba(37,99,235,0.35)",
            showLine: false,
            pointRadius: 3
          },
          {
            label: "Newton",
            data: nmPts,
            borderColor: "#16a34a",
            backgroundColor: "rgba(22,163,74,0.35)",
            showLine: false,
            pointRadius: 3
          },
          {
            label: "Perfect",
            data: diag,
            borderColor: "#111827",
            backgroundColor: "rgba(17,24,39,0.1)",
            showLine: true,
            pointRadius: 0,
            tension: 0
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        parsing: false as const,
        plugins: {
          legend: { position: "top" as const }
        },
        scales: {
          x: { type: "linear" as const, title: { display: true, text: "Actual" } },
          y: { title: { display: true, text: "Predicted" } }
        }
      }
    };
  }, [dataset, result]);

  function downloadPredictions() {
    if (!dataset || !result) return;
    const { rows: usedRows, featureCols: usedFeatures, targetCol: usedTarget } = dataset;

    const csv = buildDownloadCsv(usedRows, usedFeatures, usedTarget, result.yPredGd, result.yPredNm);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = "predictions.csv";
    a.click();

    URL.revokeObjectURL(url);
  }

  return (
    <main className="container">
      <h1>Machine Learning Loss Optimization</h1>

      <div className="grid">
        <section className="card">
          <h2 style={{ marginTop: 0 }}>Data</h2>
          <div className="row">
            <div>
              <label>Upload CSV</label>
              <input
                type="file"
                accept=".csv,text/csv"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void onFile(f);
                }}
              />
              <div className="small">Target column is `y`, `target`, otherwise last column.</div>
            </div>

            <div>
              <label>
                <input
                  type="checkbox"
                  checked={useSynthetic}
                  onChange={(e) => {
                    setUseSynthetic(e.target.checked);
                    setResult(null);
                    setError(null);
                  }}
                />{" "}
                Use synthetic data
              </label>
              <div className="small">Synthetic data is 1D regression with noise (like the Streamlit demo).</div>
            </div>
          </div>

          {error ? (
            <div style={{ marginTop: 12, color: "#b91c1c", fontSize: 13 }}>{error}</div>
          ) : null}

          {!useSynthetic && targetCol && featureCols ? (
            <div className="small" style={{ marginTop: 12 }}>
              Using target: <b>{targetCol}</b> · features: <b>{featureCols.join(", ")}</b>
            </div>
          ) : null}
        </section>

        <section className="card">
          <h2 style={{ marginTop: 0 }}>Gradient Descent</h2>
          <div className="row">
            <div>
              <label>Learning rate</label>
              <input
                type="number"
                min={0.00001}
                max={1}
                step={0.01}
                value={lr}
                onChange={(e) => setLr(Number(e.target.value))}
              />
            </div>
            <div>
              <label>Epochs</label>
              <input
                type="number"
                min={10}
                max={10000}
                step={10}
                value={epochs}
                onChange={(e) => setEpochs(Math.max(10, Math.floor(Number(e.target.value))))}
              />
            </div>
          </div>
        </section>

        <section className="card">
          <h2 style={{ marginTop: 0 }}>Newton Method</h2>
          <div className="row">
            <div>
              <label>Iterations</label>
              <input
                type="number"
                min={1}
                max={200}
                step={1}
                value={newtonIter}
                onChange={(e) => setNewtonIter(Math.max(1, Math.floor(Number(e.target.value))))}
              />
            </div>
            <div>
              <label>Damping</label>
              <input
                type="number"
                min={0.1}
                max={1}
                step={0.1}
                value={damping}
                onChange={(e) => setDamping(Number(e.target.value))}
              />
            </div>
          </div>
        </section>

        <section className="card">
          <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
            <button onClick={run} disabled={!dataset}>Run Optimization</button>
            <div className="small">Runs GD + Newton on the chosen dataset.</div>
          </div>

          {metrics ? (
            <div style={{ marginTop: 16 }}>
              <div className="metrics">
                <div className="metric">
                  <div className="label">GD Final Loss</div>
                  <div className="value">{metrics.gdFinal.toFixed(4)}</div>
                </div>
                <div className="metric">
                  <div className="label">Newton Final Loss</div>
                  <div className="value">{metrics.nmFinal.toFixed(4)}</div>
                </div>
                <div className="metric">
                  <div className="label">Features</div>
                  <div className="value">{metrics.features}</div>
                </div>
              </div>
            </div>
          ) : null}
        </section>

        {result ? (
          <section className="card">
            <h2 style={{ marginTop: 0 }}>Theta Values</h2>
            <pre>{JSON.stringify({ "Gradient Descent": result.thetaGd, Newton: result.thetaNm }, null, 2)}</pre>
          </section>
        ) : null}

        {convergenceChart ? (
          <section className="card">
            <h2 style={{ marginTop: 0 }}>Convergence</h2>
            <div style={{ height: 320 }}>
              <Line data={convergenceChart.data} options={convergenceChart.options} />
            </div>
          </section>
        ) : null}

        {predictionCharts ? (
          <section className="card">
            <h2 style={{ marginTop: 0 }}>Predictions</h2>
            <div style={{ height: 320 }}>
              {predictionCharts.kind === "one-feature" ? (
                <Scatter data={predictionCharts.data} options={predictionCharts.options} />
              ) : (
                <Scatter data={predictionCharts.data} options={predictionCharts.options} />
              )}
            </div>
          </section>
        ) : null}

        {result ? (
          <section className="card">
            <h2 style={{ marginTop: 0 }}>Download Predictions</h2>
            <button onClick={downloadPredictions}>Download CSV</button>
          </section>
        ) : null}
      </div>
    </main>
  );
}

function multiplyMatVec(X: number[][], theta: number[]): number[] {
  const out = new Array<number>(X.length);
  for (let i = 0; i < X.length; i++) {
    let sum = 0;
    const row = X[i]!;
    for (let j = 0; j < row.length; j++) sum += row[j]! * (theta[j] ?? 0);
    out[i] = sum;
  }
  return out;
}
