import {
  createSeededRng,
  DEFAULT_SELECTED_FEATURES,
  FEATURE_CATALOG,
  NEIGHBORHOOD_SCORE_MAP,
  NEIGHBORHOOD_TIERS,
} from './dataset';
import type {
  CleanedHousingRecord,
  CleaningAudit,
  CleaningConfig,
  CorrelationMatrix,
  EdaSummary,
  FeatureImportanceRow,
  FeatureKey,
  HistogramBin,
  ModelTrainingConfig,
  NeighborhoodTier,
  PredictionPoint,
  PropertyInput,
  RawHousingRecord,
  RegressionMetrics,
  SinglePredictionResult,
  TrainedModelArtifact,
} from './types';

const REFERENCE_YEAR = 2026;

// --- Basic Statistical Helpers ---

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function stdDev(values: number[], ddof = 1): number {
  if (values.length <= ddof) return 0;
  const m = mean(values);
  let sq = 0;
  for (let i = 0; i < values.length; i++) {
    const d = values[i] - m;
    sq += d * d;
  }
  return Math.sqrt(sq / (values.length - ddof));
}

export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let dxSq = 0;
  let dySq = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dxSq += dx * dx;
    dySq += dy * dy;
  }
  const denom = Math.sqrt(dxSq * dySq);
  return denom === 0 ? 0 : num / denom;
}

// --- Matrix Inversion (Gauss-Jordan with Partial Pivoting) ---

export function invertMatrix(matrix: number[][]): number[][] {
  const n = matrix.length;
  const aug: number[][] = matrix.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(aug[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(aug[row][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = row;
      }
    }

    if (maxVal < 1e-12) {
      // Tiny ridge jitter fallback for near-singular matrices
      aug[col][col] += 1e-6;
    }

    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col][col];
    for (let j = 0; j < 2 * n; j++) {
      aug[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j++) {
        aug[row][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

// --- Student's t two-tailed p-value approximation ---

function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) {
    x += p[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function regularizedIncompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betaContinuedFraction(x, a, b)) / a;
  }
  return 1 - (bt * betaContinuedFraction(1 - x, b, a)) / b;
}

function betaContinuedFraction(x: number, a: number, b: number): number {
  const maxIter = 120;
  const eps = 3e-7;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

export function studentTTwoTailedPValue(tStat: number, df: number): number {
  if (df <= 0 || !Number.isFinite(tStat)) return 1;
  const absT = Math.abs(tStat);
  if (absT === 0) return 1;
  const x = df / (df + absT * absT);
  return Math.max(0, Math.min(1, regularizedIncompleteBeta(x, 0.5 * df, 0.5)));
}

// --- Data Cleaning Pipeline ---

export function cleanHousingDataset(
  raw: RawHousingRecord[],
  config: CleaningConfig
): { cleaned: CleanedHousingRecord[]; audit: CleaningAudit } {
  const rawRowCount = raw.length;
  let working = [...raw];
  let duplicatesRemoved = 0;

  if (config.removeDuplicates) {
    const seen = new Set<string>();
    const deduped: RawHousingRecord[] = [];
    for (const row of working) {
      const sig = `${row.id}|${row.area_sqft}|${row.bedrooms}|${row.bathrooms}|${row.price}|${row.year_built}`;
      if (seen.has(sig)) {
        duplicatesRemoved++;
      } else {
        seen.add(sig);
        deduped.push(row);
      }
    }
    working = deduped;
  }

  let rowsDroppedInvalidTarget = 0;
  working = working.filter((r) => {
    if (r.price === null || !Number.isFinite(r.price) || r.price <= 0) {
      rowsDroppedInvalidTarget++;
      return false;
    }
    return true;
  });

  // Compute imputation fill values (median for numeric, mode for categorical)
  const validAreas = working.map((r) => r.area_sqft).filter((v): v is number => v !== null && Number.isFinite(v));
  const validBeds = working.map((r) => r.bedrooms).filter((v): v is number => v !== null && Number.isFinite(v));
  const validBaths = working.map((r) => r.bathrooms).filter((v): v is number => v !== null && Number.isFinite(v));
  const validLots = working.map((r) => r.lot_size_sqft).filter((v): v is number => v !== null && Number.isFinite(v));
  const validGarages = working.map((r) => r.garage_spaces).filter((v): v is number => v !== null && Number.isFinite(v));

  const tierCounts: Record<NeighborhoodTier, number> = {
    Prime: 0,
    Established: 0,
    Suburban: 0,
    Emerging: 0,
  };
  for (const r of working) {
    if (r.neighborhood_tier) tierCounts[r.neighborhood_tier]++;
  }
  const modeTier = (Object.entries(tierCounts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'Suburban') as NeighborhoodTier;

  const medArea = Math.round(median(validAreas)) || 1800;
  const medBed = Math.round(median(validBeds)) || 3;
  const medBath = Math.round(median(validBaths) * 2) / 2 || 2;
  const medLot = Math.round(median(validLots)) || 6500;
  const medGarage = Math.round(median(validGarages)) || 1;

  const missingTrack: Record<string, { count: number; method: string; fillValue: string }> = {
    area_sqft: { count: 0, method: 'Median', fillValue: `${medArea.toLocaleString()} sqft` },
    bedrooms: { count: 0, method: 'Median', fillValue: `${medBed}` },
    bathrooms: { count: 0, method: 'Median', fillValue: `${medBath}` },
    lot_size_sqft: { count: 0, method: 'Median', fillValue: `${medLot.toLocaleString()} sqft` },
    garage_spaces: { count: 0, method: 'Median', fillValue: `${medGarage}` },
    neighborhood_tier: { count: 0, method: 'Mode', fillValue: modeTier },
  };

  let cleaned: CleanedHousingRecord[] = [];
  for (const r of working) {
    const hasMissing =
      r.area_sqft === null ||
      r.bedrooms === null ||
      r.bathrooms === null ||
      r.lot_size_sqft === null ||
      r.garage_spaces === null ||
      r.neighborhood_tier === null;

    if (!config.imputeMissing && hasMissing) {
      continue;
    }

    let area = r.area_sqft;
    if (area === null) {
      missingTrack.area_sqft.count++;
      area = medArea;
    }

    let bedrooms = r.bedrooms;
    if (bedrooms === null) {
      missingTrack.bedrooms.count++;
      bedrooms = medBed;
    }

    let bathrooms = r.bathrooms;
    if (bathrooms === null) {
      missingTrack.bathrooms.count++;
      bathrooms = medBath;
    }

    let lot = r.lot_size_sqft;
    if (lot === null) {
      missingTrack.lot_size_sqft.count++;
      lot = medLot;
    }

    let garage = r.garage_spaces;
    if (garage === null) {
      missingTrack.garage_spaces.count++;
      garage = medGarage;
    }

    let tier = r.neighborhood_tier;
    if (tier === null) {
      missingTrack.neighborhood_tier.count++;
      tier = modeTier;
    }

    cleaned.push({
      id: r.id,
      area_sqft: area,
      bedrooms,
      bathrooms,
      stories: r.stories,
      lot_size_sqft: lot,
      year_built: r.year_built,
      garage_spaces: garage,
      condition_score: r.condition_score,
      neighborhood_tier: tier,
      neighborhood_score: NEIGHBORHOOD_SCORE_MAP[tier],
      has_pool: r.has_pool,
      distance_to_center_mi: r.distance_to_center_mi,
      property_age: Math.max(0, REFERENCE_YEAR - r.year_built),
      price: r.price as number,
    });
  }

  // IQR Outlier bounds on price & area_sqft
  const sortedPrices = cleaned.map((r) => r.price).sort((a, b) => a - b);
  const pQ1 = quantile(sortedPrices, 0.25);
  const pQ3 = quantile(sortedPrices, 0.75);
  const pIqr = pQ3 - pQ1;
  const priceLower = Math.max(0, Math.round(pQ1 - 1.5 * pIqr));
  const priceUpper = Math.round(pQ3 + 1.5 * pIqr);

  const sortedAreas = cleaned.map((r) => r.area_sqft).sort((a, b) => a - b);
  const aQ1 = quantile(sortedAreas, 0.25);
  const aQ3 = quantile(sortedAreas, 0.75);
  const aIqr = aQ3 - aQ1;
  const areaLower = Math.max(200, Math.round(aQ1 - 1.5 * aIqr));
  const areaUpper = Math.round(aQ3 + 1.5 * aIqr);

  let outliersAffected = 0;
  if (config.outlierStrategy === 'iqr_remove') {
    const before = cleaned.length;
    cleaned = cleaned.filter(
      (r) =>
        r.price >= priceLower &&
        r.price <= priceUpper &&
        r.area_sqft >= areaLower &&
        r.area_sqft <= areaUpper
    );
    outliersAffected = before - cleaned.length;
  } else if (config.outlierStrategy === 'iqr_cap') {
    cleaned = cleaned.map((r) => {
      let modified = false;
      let nextPrice = r.price;
      let nextArea = r.area_sqft;
      if (nextPrice < priceLower) {
        nextPrice = priceLower;
        modified = true;
      } else if (nextPrice > priceUpper) {
        nextPrice = priceUpper;
        modified = true;
      }
      if (nextArea < areaLower) {
        nextArea = areaLower;
        modified = true;
      } else if (nextArea > areaUpper) {
        nextArea = areaUpper;
        modified = true;
      }
      if (modified) outliersAffected++;
      return modified ? { ...r, price: nextPrice, area_sqft: nextArea } : r;
    });
  }

  const missingValuesImputed = Object.entries(missingTrack)
    .filter(([, v]) => v.count > 0)
    .map(([field, v]) => ({ field, ...v }));

  const totalMissingImputed = missingValuesImputed.reduce((acc, item) => acc + item.count, 0);

  return {
    cleaned,
    audit: {
      rawRowCount,
      duplicatesRemoved,
      missingValuesImputed,
      totalMissingImputed,
      rowsDroppedInvalidTarget,
      outliersAffected,
      outlierBounds: { priceLower, priceUpper, areaLower, areaUpper },
      cleanedRowCount: cleaned.length,
    },
  };
}

// --- Exploratory Data Analysis ---

export function buildHistogram(values: number[], binsCount = 12, formatLabel?: (v: number) => string): HistogramBin[] {
  if (values.length === 0) return [];
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const span = maxVal - minVal || 1;
  const width = span / binsCount;
  const bins: HistogramBin[] = Array.from({ length: binsCount }, (_, idx) => {
    const start = minVal + idx * width;
    const end = start + width;
    return {
      binStart: start,
      binEnd: end,
      label: formatLabel ? formatLabel((start + end) / 2) : `${Math.round((start + end) / 2)}`,
      count: 0,
    };
  });

  for (const v of values) {
    let idx = Math.floor((v - minVal) / width);
    if (idx >= binsCount) idx = binsCount - 1;
    if (idx < 0) idx = 0;
    bins[idx].count++;
  }
  return bins;
}

export function computeEdaSummary(records: CleanedHousingRecord[]): EdaSummary {
  const fields: { key: FeatureKey | 'price'; label: string }[] = [
    { key: 'price', label: 'Sale Price ($)' },
    ...FEATURE_CATALOG.map((f) => ({ key: f.key, label: f.shortLabel })),
  ];

  const numericStats = fields.map(({ key, label }) => {
    const vals = records.map((r) => r[key] as number);
    const m = mean(vals);
    const med = median(vals);
    const s = stdDev(vals) || 1e-9;
    let m3 = 0;
    for (const v of vals) m3 += Math.pow((v - m) / s, 3);
    const skewness = vals.length > 0 ? m3 / vals.length : 0;

    return {
      key,
      label,
      mean: m,
      median: med,
      std: stdDev(vals),
      min: vals.length ? Math.min(...vals) : 0,
      max: vals.length ? Math.max(...vals) : 0,
      skewness,
    };
  });

  const priceHistogram = buildHistogram(
    records.map((r) => r.price),
    12,
    (v) => `$${Math.round(v / 1000)}k`
  );

  const areaHistogram = buildHistogram(
    records.map((r) => r.area_sqft),
    10,
    (v) => `${Math.round(v)}`
  );

  const neighborhoodBreakdown = NEIGHBORHOOD_TIERS.map((tier) => {
    const subset = records.filter((r) => r.neighborhood_tier === tier);
    const prices = subset.map((r) => r.price);
    const ppsf = subset.map((r) => r.price / Math.max(1, r.area_sqft));
    return {
      tier,
      count: subset.length,
      medianPrice: median(prices),
      meanPrice: mean(prices),
      avgPricePerSqft: mean(ppsf),
    };
  });

  const corrFields: { key: FeatureKey | 'price'; label: string }[] = [
    { key: 'price', label: 'Price' },
    { key: 'area_sqft', label: 'Area' },
    { key: 'neighborhood_score', label: 'Tier' },
    { key: 'bathrooms', label: 'Baths' },
    { key: 'condition_score', label: 'Cond' },
    { key: 'garage_spaces', label: 'Garage' },
    { key: 'property_age', label: 'Age' },
    { key: 'lot_size_sqft', label: 'Lot' },
    { key: 'distance_to_center_mi', label: 'Dist' },
  ];

  const columnArrays = corrFields.map((cf) => records.map((r) => r[cf.key] as number));
  const matrix = corrFields.map((_, i) =>
    corrFields.map((__, j) => (i === j ? 1 : pearsonCorrelation(columnArrays[i], columnArrays[j])))
  );

  const correlationMatrix: CorrelationMatrix = {
    labels: corrFields.map((f) => f.label),
    keys: corrFields.map((f) => f.key),
    matrix,
  };

  return {
    numericStats,
    priceHistogram,
    areaHistogram,
    neighborhoodBreakdown,
    correlationMatrix,
  };
}

// --- Core Linear Regression Solver (OLS & Ridge) ---

interface FittedLinearSystem {
  intercept: number;
  betas: number[]; // unstandardized slopes aligned with features[]
  xtxInverse: number[][];
  featureMeans: number[];
  featureStds: number[];
  targetMean: number;
  targetStd: number;
}

function fitLinearSystem(
  rows: CleanedHousingRecord[],
  features: FeatureKey[],
  ridgeAlpha: number,
  logTransformTarget: boolean
): FittedLinearSystem {
  const n = rows.length;
  const p = features.length;

  const featureMeans = features.map((f) => mean(rows.map((r) => r[f])));
  const featureStds = features.map((f) => stdDev(rows.map((r) => r[f])) || 1);
  const rawTargets = rows.map((r) => (logTransformTarget ? Math.log(Math.max(1, r.price)) : r.price));
  const targetMean = mean(rawTargets);
  const targetStd = stdDev(rawTargets) || 1;

  // Build standardized design matrix Z (with intercept column 0 = 1) for numerical stability
  // Solve: (Z^T Z + alpha * I_no_intercept) * theta = Z^T y
  const dims = p + 1;
  const xtx: number[][] = Array.from({ length: dims }, () => Array(dims).fill(0));
  const xty: number[] = Array(dims).fill(0);

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    const z = new Array<number>(dims);
    z[0] = 1;
    for (let j = 0; j < p; j++) {
      z[j + 1] = (r[features[j]] - featureMeans[j]) / featureStds[j];
    }
    const y = rawTargets[i];
    for (let a = 0; a < dims; a++) {
      xty[a] += z[a] * y;
      for (let b = a; b < dims; b++) {
        xtx[a][b] += z[a] * z[b];
      }
    }
  }

  for (let a = 0; a < dims; a++) {
    for (let b = 0; b < a; b++) {
      xtx[a][b] = xtx[b][a];
    }
  }

  // Apply Ridge penalty only to slope terms (j >= 1), never to intercept
  for (let j = 1; j < dims; j++) {
    xtx[j][j] += ridgeAlpha;
  }

  const xtxInv = invertMatrix(xtx);
  const thetaStd = new Array<number>(dims).fill(0);
  for (let a = 0; a < dims; a++) {
    let sum = 0;
    for (let b = 0; b < dims; b++) {
      sum += xtxInv[a][b] * xty[b];
    }
    thetaStd[a] = sum;
  }

  // Convert standardized coefficients back to raw feature units:
  // y = theta0 + sum( theta_j * (x_j - mean_j) / std_j )
  //   = (theta0 - sum(theta_j * mean_j / std_j)) + sum( (theta_j / std_j) * x_j )
  const betas = new Array<number>(p);
  let intercept = thetaStd[0];
  for (let j = 0; j < p; j++) {
    const slope = thetaStd[j + 1] / featureStds[j];
    betas[j] = slope;
    intercept -= slope * featureMeans[j];
  }

  // Also compute raw unstandardized (X^T X)^-1 for exact standard errors of unstandardized slopes
  const rawXtx: number[][] = Array.from({ length: dims }, () => Array(dims).fill(0));
  for (let i = 0; i < n; i++) {
    const r = rows[i];
    const x = new Array<number>(dims);
    x[0] = 1;
    for (let j = 0; j < p; j++) x[j + 1] = r[features[j]];
    for (let a = 0; a < dims; a++) {
      for (let b = a; b < dims; b++) {
        rawXtx[a][b] += x[a] * x[b];
      }
    }
  }
  for (let a = 0; a < dims; a++) {
    for (let b = 0; b < a; b++) {
      rawXtx[a][b] = rawXtx[b][a];
    }
  }
  if (ridgeAlpha > 0) {
    for (let j = 1; j < dims; j++) rawXtx[j][j] += ridgeAlpha / (featureStds[j - 1] * featureStds[j - 1]);
  }
  const rawXtxInv = invertMatrix(rawXtx);

  return {
    intercept,
    betas,
    xtxInverse: rawXtxInv,
    featureMeans,
    featureStds,
    targetMean,
    targetStd,
  };
}

function predictFromLinearSystem(
  row: CleanedHousingRecord,
  features: FeatureKey[],
  intercept: number,
  betas: number[],
  logTransformTarget: boolean,
  smearingFactor = 1
): number {
  let pred = intercept;
  for (let j = 0; j < features.length; j++) {
    pred += betas[j] * row[features[j]];
  }
  if (logTransformTarget) {
    // Duan's smearing adjustment mitigates retransformation bias on exp(logY)
    return Math.max(25000, Math.exp(Math.min(16, pred)) * smearingFactor);
  }
  return Math.max(25000, pred);
}

function evaluatePredictions(actuals: number[], predicted: number[], numFeatures: number) {
  const n = actuals.length;
  if (n === 0) {
    return { r2: 0, adjustedR2: 0, rmse: 0, mae: 0, mape: 0, explainedVariance: 0 };
  }
  const yMean = mean(actuals);
  let ssRes = 0;
  let ssTot = 0;
  let absSum = 0;
  let apeSum = 0;
  const errors: number[] = new Array(n);

  for (let i = 0; i < n; i++) {
    const err = actuals[i] - predicted[i];
    errors[i] = err;
    ssRes += err * err;
    const dy = actuals[i] - yMean;
    ssTot += dy * dy;
    absSum += Math.abs(err);
    apeSum += Math.abs(err) / Math.max(1, actuals[i]);
  }

  const r2 = ssTot === 0 ? 0 : 1 - ssRes / ssTot;
  const denomAdj = n - numFeatures - 1;
  const adjustedR2 = denomAdj > 0 ? 1 - ((1 - r2) * (n - 1)) / denomAdj : r2;
  const rmse = Math.sqrt(ssRes / n);
  const mae = absSum / n;
  const mape = (apeSum / n) * 100;
  const varY = ssTot / n;
  const errMean = mean(errors);
  let varErr = 0;
  for (let i = 0; i < n; i++) varErr += (errors[i] - errMean) ** 2;
  varErr /= n;
  const explainedVariance = varY === 0 ? 0 : 1 - varErr / varY;

  return { r2, adjustedR2, rmse, mae, mape, explainedVariance };
}

function computeVifs(rows: CleanedHousingRecord[], features: FeatureKey[]): number[] {
  const p = features.length;
  if (p <= 1) return features.map(() => 1);

  return features.map((targetFeature, idx) => {
    const otherFeatures = features.filter((_, j) => j !== idx);
    const n = rows.length;
    const yVals = rows.map((r) => r[targetFeature]);
    const yMean = mean(yVals);

    // Quick standardized OLS of targetFeature ~ otherFeatures
    const otherMeans = otherFeatures.map((f) => mean(rows.map((r) => r[f])));
    const otherStds = otherFeatures.map((f) => stdDev(rows.map((r) => r[f])) || 1);
    const dims = otherFeatures.length + 1;
    const xtx: number[][] = Array.from({ length: dims }, () => Array(dims).fill(0));
    const xty: number[] = Array(dims).fill(0);

    for (let i = 0; i < n; i++) {
      const z = new Array<number>(dims);
      z[0] = 1;
      for (let j = 0; j < otherFeatures.length; j++) {
        z[j + 1] = (rows[i][otherFeatures[j]] - otherMeans[j]) / otherStds[j];
      }
      const y = yVals[i];
      for (let a = 0; a < dims; a++) {
        xty[a] += z[a] * y;
        for (let b = a; b < dims; b++) xtx[a][b] += z[a] * z[b];
      }
    }
    for (let a = 0; a < dims; a++) for (let b = 0; b < a; b++) xtx[a][b] = xtx[b][a];
    for (let j = 1; j < dims; j++) xtx[j][j] += 1e-6;

    const inv = invertMatrix(xtx);
    const theta = Array.from({ length: dims }, (_, a) =>
      xty.reduce((acc, v, b) => acc + inv[a][b] * v, 0)
    );

    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < n; i++) {
      let pred = theta[0];
      for (let j = 0; j < otherFeatures.length; j++) {
        pred += theta[j + 1] * ((rows[i][otherFeatures[j]] - otherMeans[j]) / otherStds[j]);
      }
      ssRes += (yVals[i] - pred) ** 2;
      ssTot += (yVals[i] - yMean) ** 2;
    }
    const r2 = ssTot === 0 ? 0 : Math.max(0, Math.min(0.999, 1 - ssRes / ssTot));
    return 1 / (1 - r2);
  });
}

// --- Full End-to-End Training & Evaluation Pipeline ---

export function trainAndEvaluateLinearModel(
  rawDataset: RawHousingRecord[],
  config: ModelTrainingConfig,
  datasetName = 'Metro Residential Housing (560 MLS Listings)',
  modelName = 'OLS Multiple Linear Regression'
): { artifact: TrainedModelArtifact; cleanedData: CleanedHousingRecord[] } {
  const features = config.selectedFeatures.length > 0 ? config.selectedFeatures : DEFAULT_SELECTED_FEATURES;
  const { cleaned, audit } = cleanHousingDataset(rawDataset, config.cleaning);

  if (cleaned.length < 15) {
    throw new Error('Insufficient cleaned records (need at least 15 rows) to train and evaluate.');
  }

  // Deterministic Fisher-Yates shuffle
  const rng = createSeededRng(config.randomSeed);
  const shuffled = [...cleaned];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = shuffled[i];
    shuffled[i] = shuffled[j];
    shuffled[j] = tmp;
  }

  const testCount = Math.max(5, Math.round(shuffled.length * config.testSplitRatio));
  const trainRows = shuffled.slice(0, shuffled.length - testCount);
  const testRows = shuffled.slice(shuffled.length - testCount);

  const system = fitLinearSystem(trainRows, features, config.ridgeAlpha, config.logTransformTarget);

  // Duan's smearing factor for log-target models
  let smearingFactor = 1;
  if (config.logTransformTarget) {
    const logResiduals = trainRows.map((r) => {
      let predLog = system.intercept;
      for (let j = 0; j < features.length; j++) predLog += system.betas[j] * r[features[j]];
      return Math.exp(Math.log(Math.max(1, r.price)) - predLog);
    });
    smearingFactor = mean(logResiduals);
  }

  const trainPreds = trainRows.map((r) =>
    predictFromLinearSystem(r, features, system.intercept, system.betas, config.logTransformTarget, smearingFactor)
  );
  const trainActuals = trainRows.map((r) => r.price);
  const trainEval = evaluatePredictions(trainActuals, trainPreds, features.length);

  const testPreds = testRows.map((r) =>
    predictFromLinearSystem(r, features, system.intercept, system.betas, config.logTransformTarget, smearingFactor)
  );
  const testActuals = testRows.map((r) => r.price);
  const testEval = evaluatePredictions(testActuals, testPreds, features.length);

  // 5-Fold Cross-Validation on full cleaned dataset
  const kFolds = 5;
  const foldSize = Math.floor(shuffled.length / kFolds);
  const foldMetrics: { fold: number; r2: number; rmse: number; mae: number }[] = [];

  for (let f = 0; f < kFolds; f++) {
    const valStart = f * foldSize;
    const valEnd = f === kFolds - 1 ? shuffled.length : valStart + foldSize;
    const valSet = shuffled.slice(valStart, valEnd);
    const trSet = [...shuffled.slice(0, valStart), ...shuffled.slice(valEnd)];

    const foldSys = fitLinearSystem(trSet, features, config.ridgeAlpha, config.logTransformTarget);
    let foldSmear = 1;
    if (config.logTransformTarget) {
      const lr = trSet.map((r) => {
        let pLog = foldSys.intercept;
        for (let j = 0; j < features.length; j++) pLog += foldSys.betas[j] * r[features[j]];
        return Math.exp(Math.log(Math.max(1, r.price)) - pLog);
      });
      foldSmear = mean(lr);
    }

    const foldPreds = valSet.map((r) =>
      predictFromLinearSystem(r, features, foldSys.intercept, foldSys.betas, config.logTransformTarget, foldSmear)
    );
    const foldEval = evaluatePredictions(
      valSet.map((r) => r.price),
      foldPreds,
      features.length
    );
    foldMetrics.push({
      fold: f + 1,
      r2: foldEval.r2,
      rmse: foldEval.rmse,
      mae: foldEval.mae,
    });
  }

  // Residual Std Error & Statistical Inference (in modeled target scale)
  const trainTargetActuals = trainRows.map((r) =>
    config.logTransformTarget ? Math.log(Math.max(1, r.price)) : r.price
  );
  let trainTargetSse = 0;
  for (let i = 0; i < trainRows.length; i++) {
    let predTarget = system.intercept;
    for (let j = 0; j < features.length; j++) predTarget += system.betas[j] * trainRows[i][features[j]];
    trainTargetSse += (trainTargetActuals[i] - predTarget) ** 2;
  }
  const df = Math.max(1, trainRows.length - features.length - 1);
  const sigma2 = trainTargetSse / df;

  // Dollar-scale residual std error for 95% prediction interval
  let dollarTrainSse = 0;
  for (let i = 0; i < trainRows.length; i++) {
    dollarTrainSse += (trainActuals[i] - trainPreds[i]) ** 2;
  }
  const residualStdError = Math.sqrt(dollarTrainSse / df);

  const vifs = computeVifs(trainRows, features);
  const fullTargetPrices = trainRows.map((r) => r.price);

  const featureImportance: FeatureImportanceRow[] = features
    .map((key, idx) => {
      const meta = FEATURE_CATALOG.find((m) => m.key === key);
      const slope = system.betas[idx];
      const stdX = system.featureStds[idx];
      const standardizedBeta = (slope * stdX) / (system.targetStd || 1);
      const se = Math.sqrt(Math.max(1e-12, sigma2 * system.xtxInverse[idx + 1][idx + 1]));
      const tStat = slope / se;
      const pValue = studentTTwoTailedPValue(tStat, df);
      const pearsonR = pearsonCorrelation(
        trainRows.map((r) => r[key]),
        fullTargetPrices
      );

      return {
        key,
        label: meta ? meta.label : key,
        coefficient: slope,
        standardizedBeta,
        stdError: se,
        tStat,
        pValue,
        pearsonR,
        vif: vifs[idx] ?? 1,
        mean: system.featureMeans[idx],
        std: stdX,
      };
    })
    .sort((a, b) => Math.abs(b.standardizedBeta) - Math.abs(a.standardizedBeta));

  const coefficients = {} as Record<FeatureKey, number>;
  const featureMeans = {} as Record<FeatureKey, number>;
  const featureStds = {} as Record<FeatureKey, number>;
  for (const f of FEATURE_CATALOG) {
    coefficients[f.key] = 0;
    featureMeans[f.key] = 0;
    featureStds[f.key] = 1;
  }
  features.forEach((f, idx) => {
    coefficients[f] = system.betas[idx];
    featureMeans[f] = system.featureMeans[idx];
    featureStds[f] = system.featureStds[idx];
  });

  const testPredictions: PredictionPoint[] = testRows.map((r, i) => {
    const predicted = testPreds[i];
    const residual = r.price - predicted;
    return {
      id: r.id,
      actual: r.price,
      predicted,
      residual,
      absErrorPct: (Math.abs(residual) / Math.max(1, r.price)) * 100,
      split: 'test',
      area_sqft: r.area_sqft,
      neighborhood_tier: r.neighborhood_tier,
    };
  });

  const testResiduals = testPredictions.map((p) => p.residual);
  const resMean = mean(testResiduals);
  const resStd = stdDev(testResiduals) || 1;
  const rawResBins = buildHistogram(testResiduals, 13, (v) => `${v >= 0 ? '+' : ''}$${Math.round(v / 1000)}k`);
  const residualHistogram = rawResBins.map((bin) => {
    const binWidth = bin.binEnd - bin.binStart;
    const center = (bin.binStart + bin.binEnd) / 2;
    const pdf =
      (1 / (resStd * Math.sqrt(2 * Math.PI))) *
      Math.exp(-0.5 * Math.pow((center - resMean) / resStd, 2));
    return {
      ...bin,
      normalExpected: pdf * binWidth * testResiduals.length,
    };
  });

  const metrics: RegressionMetrics = {
    r2: testEval.r2,
    adjustedR2: testEval.adjustedR2,
    rmse: testEval.rmse,
    mae: testEval.mae,
    mape: testEval.mape,
    explainedVariance: testEval.explainedVariance,
    trainR2: trainEval.r2,
    trainRmse: trainEval.rmse,
    cvR2Mean: mean(foldMetrics.map((f) => f.r2)),
    cvR2Std: stdDev(foldMetrics.map((f) => f.r2)),
    cvRmseMean: mean(foldMetrics.map((f) => f.rmse)),
    sampleCountTrain: trainRows.length,
    sampleCountTest: testRows.length,
  };

  const artifact: TrainedModelArtifact = {
    id: `model-${Date.now()}`,
    name: modelName,
    createdAt: new Date().toISOString(),
    datasetName,
    config,
    intercept: system.intercept,
    coefficients,
    featureMeans,
    featureStds,
    targetMean: system.targetMean,
    targetStd: system.targetStd,
    residualStdError,
    metrics,
    featureImportance,
    foldMetrics,
    testPredictions,
    residualHistogram,
    cleaningAudit: audit,
  };

  return { artifact, cleanedData: cleaned };
}

// --- Single Property Inference & Factor Contribution Waterfall ---

export function predictSingleProperty(
  model: TrainedModelArtifact,
  input: PropertyInput
): SinglePredictionResult {
  const features = model.config.selectedFeatures;
  const featureVector: Record<FeatureKey, number> = {
    area_sqft: input.area_sqft,
    bedrooms: input.bedrooms,
    bathrooms: input.bathrooms,
    stories: input.stories,
    lot_size_sqft: input.lot_size_sqft,
    property_age: Math.max(0, REFERENCE_YEAR - input.year_built),
    garage_spaces: input.garage_spaces,
    condition_score: input.condition_score,
    neighborhood_score: NEIGHBORHOOD_SCORE_MAP[input.neighborhood_tier],
    has_pool: input.has_pool,
    distance_to_center_mi: input.distance_to_center_mi,
  };

  // Compute baseline prediction at mean feature values so contributions sum meaningfully
  let linearPred = model.intercept;
  let baselineLinear = model.intercept;
  for (const f of features) {
    linearPred += model.coefficients[f] * featureVector[f];
    baselineLinear += model.coefficients[f] * (model.featureMeans[f] ?? 0);
  }

  let predictedPrice: number;
  let baseValue: number;

  if (model.config.logTransformTarget) {
    predictedPrice = Math.max(30000, Math.exp(Math.min(16, linearPred)));
    baseValue = Math.max(30000, Math.exp(Math.min(16, baselineLinear)));
  } else {
    predictedPrice = Math.max(30000, linearPred);
    baseValue = Math.max(30000, baselineLinear);
  }

  // Compute each feature's dollar contribution relative to dataset average property
  const rawContributions = features.map((f) => {
    const meta = FEATURE_CATALOG.find((m) => m.key === f);
    const deltaX = featureVector[f] - (model.featureMeans[f] ?? 0);
    let impact: number;
    if (model.config.logTransformTarget) {
      // Proportional allocation of total delta from baseline
      const totalDeltaLinear = linearPred - baselineLinear;
      const factorDeltaLinear = model.coefficients[f] * deltaX;
      impact =
        Math.abs(totalDeltaLinear) > 1e-9
          ? (factorDeltaLinear / totalDeltaLinear) * (predictedPrice - baseValue)
          : 0;
    } else {
      impact = model.coefficients[f] * deltaX;
    }

    let valueDisplay = `${featureVector[f]}`;
    if (f === 'area_sqft' || f === 'lot_size_sqft') {
      valueDisplay = `${Math.round(featureVector[f]).toLocaleString()} sqft`;
    } else if (f === 'neighborhood_score') {
      valueDisplay = input.neighborhood_tier;
    } else if (f === 'has_pool') {
      valueDisplay = featureVector[f] === 1 ? 'Yes' : 'No';
    } else if (f === 'property_age') {
      valueDisplay = `${featureVector[f]} yrs`;
    } else if (f === 'distance_to_center_mi') {
      valueDisplay = `${featureVector[f]} mi`;
    }

    return {
      key: f,
      label: meta ? meta.label : f,
      impact,
      valueDisplay,
    };
  });

  rawContributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  const margin95 = 1.96 * model.residualStdError;
  const lowerBound95 = Math.max(25000, predictedPrice - margin95);
  const upperBound95 = predictedPrice + margin95;
  const pricePerSqft = predictedPrice / Math.max(1, input.area_sqft);

  return {
    predictedPrice,
    lowerBound95,
    upperBound95,
    pricePerSqft,
    contributions: rawContributions,
    baseValue,
  };
}
