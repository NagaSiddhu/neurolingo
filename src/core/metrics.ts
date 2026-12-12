export interface RocPoint {
  threshold: number;
  fpr: number;
  tpr: number;
}

export interface CalibrationBin {
  binIndex: number;
  binStart: number;
  binEnd: number;
  meanConfidence: number;
  accuracy: number;
  count: number;
}

export function computeRocCurve(scores: number[], labels: boolean[], steps = 25): { points: RocPoint[]; auc: number } {
  const points: RocPoint[] = [];
  const totalPos = labels.filter(Boolean).length;
  const totalNeg = labels.length - totalPos;

  for (let i = 0; i <= steps; i++) {
    const threshold = i / steps;
    let tp = 0;
    let fp = 0;
    for (let j = 0; j < scores.length; j++) {
      if (scores[j] >= threshold) {
        if (labels[j]) tp++;
        else fp++;
      }
    }
    points.push({
      threshold: Number(threshold.toFixed(3)),
      tpr: totalPos > 0 ? tp / totalPos : 0,
      fpr: totalNeg > 0 ? fp / totalNeg : 0,
    });
  }

  // Sort by FPR ascending for trapezoidal AUC
  const sorted = [...points].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
  let auc = 0;
  for (let i = 1; i < sorted.length; i++) {
    auc += ((sorted[i].fpr - sorted[i - 1].fpr) * (sorted[i].tpr + sorted[i - 1].tpr)) / 2;
  }

  return { points: sorted, auc };
}

export function computeCalibration(
  confidences: number[],
  correctFlags: boolean[],
  numBins = 10,
): { bins: CalibrationBin[]; ece: number } {
  const bins: CalibrationBin[] = [];
  const n = confidences.length;
  let ece = 0;

  for (let b = 0; b < numBins; b++) {
    const start = b / numBins;
    const end = (b + 1) / numBins;
    let sumConf = 0;
    let sumAcc = 0;
    let count = 0;

    for (let i = 0; i < n; i++) {
      const c = confidences[i];
      const inBin = b === numBins - 1 ? c >= start && c <= end : c >= start && c < end;
      if (inBin) {
        sumConf += c;
        sumAcc += correctFlags[i] ? 1 : 0;
        count++;
      }
    }

    const meanConf = count > 0 ? sumConf / count : (start + end) / 2;
    const acc = count > 0 ? sumAcc / count : 0;
    if (count > 0) {
      ece += (count / n) * Math.abs(acc - meanConf);
    }

    bins.push({
      binIndex: b,
      binStart: Number(start.toFixed(2)),
      binEnd: Number(end.toFixed(2)),
      meanConfidence: Number(meanConf.toFixed(4)),
      accuracy: Number(acc.toFixed(4)),
      count,
    });
  }

  return { bins, ece };
}

export function computePercentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * sorted.length)));
  return sorted[idx];
}

export function meanAndStd(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / values.length;
  return { mean, std: Math.sqrt(variance) };
}
