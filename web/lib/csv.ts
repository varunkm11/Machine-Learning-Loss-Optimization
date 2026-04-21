import type { DataRows } from "./data";

export function buildDownloadCsv(
  rows: DataRows,
  featureCols: string[],
  targetCol: string,
  predGd: number[],
  predNewton: number[]
): string {
  const headers = [...featureCols, targetCol, "pred_gd", "pred_newton"];

  const lines: string[] = [];
  lines.push(headers.join(","));

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    const values: (string | number)[] = [];
    for (const c of featureCols) values.push(toCell(r[c]));
    values.push(toCell(r[targetCol]));
    values.push(toCell(predGd[i]));
    values.push(toCell(predNewton[i]));

    lines.push(values.map(csvEscape).join(","));
  }

  return lines.join("\n");
}

function toCell(v: unknown): number {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : NaN;
}

function csvEscape(v: string | number): string {
  const s = String(v);
  if (s.includes(",") || s.includes("\n") || s.includes('"')) {
    return '"' + s.replace(/"/g, '""') + '"';
  }
  return s;
}
