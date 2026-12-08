export type NeighborhoodTier = 'Prime' | 'Established' | 'Suburban' | 'Emerging';

export interface RawHousingRecord {
  id: string;
  area_sqft: number | null;
  bedrooms: number | null;
  bathrooms: number | null;
  stories: number;
  lot_size_sqft: number | null;
  year_built: number;
  garage_spaces: number | null;
  condition_score: number; // 1 to 5
  neighborhood_tier: NeighborhoodTier | null;
  has_pool: number; // 0 or 1
  distance_to_center_mi: number;
  price: number | null;
}

export interface CleanedHousingRecord {
  id: string;
  area_sqft: number;
  bedrooms: number;
  bathrooms: number;
  stories: number;
  lot_size_sqft: number;
  year_built: number;
  garage_spaces: number;
  condition_score: number;
  neighborhood_tier: NeighborhoodTier;
  neighborhood_score: number; // Encoded ordinal/numeric mapping for regression
  has_pool: number;
  distance_to_center_mi: number;
  property_age: number;
  price: number;
}

export type OutlierStrategy = 'none' | 'iqr_cap' | 'iqr_remove';

export interface CleaningConfig {
  removeDuplicates: boolean;
  imputeMissing: boolean;
  outlierStrategy: OutlierStrategy;
}

export interface CleaningAudit {
  rawRowCount: number;
  duplicatesRemoved: number;
  missingValuesImputed: {
    field: string;
    count: number;
    method: string;
    fillValue: string;
  }[];
  totalMissingImputed: number;
  rowsDroppedInvalidTarget: number;
  outliersAffected: number;
  outlierBounds: {
    priceLower: number;
    priceUpper: number;
    areaLower: number;
    areaUpper: number;
  };
  cleanedRowCount: number;
}

export type FeatureKey =
  | 'area_sqft'
  | 'bedrooms'
  | 'bathrooms'
  | 'stories'
  | 'lot_size_sqft'
  | 'property_age'
  | 'garage_spaces'
  | 'condition_score'
  | 'neighborhood_score'
  | 'has_pool'
  | 'distance_to_center_mi';

export interface FeatureMeta {
  key: FeatureKey;
  label: string;
  shortLabel: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  description: string;
}

export interface ModelTrainingConfig {
  selectedFeatures: FeatureKey[];
  testSplitRatio: number; // e.g., 0.2
  ridgeAlpha: number; // 0 for pure OLS, >0 for Ridge L2
  logTransformTarget: boolean;
  randomSeed: number;
  cleaning: CleaningConfig;
}

export interface RegressionMetrics {
  r2: number;
  adjustedR2: number;
  rmse: number;
  mae: number;
  mape: number;
  explainedVariance: number;
  trainR2: number;
  trainRmse: number;
  cvR2Mean: number;
  cvR2Std: number;
  cvRmseMean: number;
  sampleCountTrain: number;
  sampleCountTest: number;
}

export interface FeatureImportanceRow {
  key: FeatureKey;
  label: string;
  coefficient: number; // unstandardized slope (or log-slope)
  standardizedBeta: number;
  stdError: number;
  tStat: number;
  pValue: number;
  pearsonR: number;
  vif: number;
  mean: number;
  std: number;
}

export interface PredictionPoint {
  id: string;
  actual: number;
  predicted: number;
  residual: number;
  absErrorPct: number;
  split: 'train' | 'test';
  area_sqft: number;
  neighborhood_tier: NeighborhoodTier;
}

export interface HistogramBin {
  binStart: number;
  binEnd: number;
  label: string;
  count: number;
  normalExpected?: number;
}

export interface CorrelationMatrix {
  labels: string[];
  keys: (FeatureKey | 'price')[];
  matrix: number[][];
}

export interface EdaSummary {
  numericStats: {
    key: string;
    label: string;
    mean: number;
    median: number;
    std: number;
    min: number;
    max: number;
    skewness: number;
  }[];
  priceHistogram: HistogramBin[];
  areaHistogram: HistogramBin[];
  neighborhoodBreakdown: {
    tier: NeighborhoodTier;
    count: number;
    medianPrice: number;
    meanPrice: number;
    avgPricePerSqft: number;
  }[];
  correlationMatrix: CorrelationMatrix;
}

export interface TrainedModelArtifact {
  id: string;
  name: string;
  createdAt: string;
  datasetName: string;
  config: ModelTrainingConfig;
  intercept: number;
  coefficients: Record<FeatureKey, number>;
  featureMeans: Record<FeatureKey, number>;
  featureStds: Record<FeatureKey, number>;
  targetMean: number;
  targetStd: number;
  residualStdError: number;
  metrics: RegressionMetrics;
  featureImportance: FeatureImportanceRow[];
  foldMetrics: { fold: number; r2: number; rmse: number; mae: number }[];
  testPredictions: PredictionPoint[];
  residualHistogram: HistogramBin[];
  cleaningAudit: CleaningAudit;
}

export interface PropertyInput {
  area_sqft: number;
  bedrooms: number;
  bathrooms: number;
  stories: number;
  lot_size_sqft: number;
  year_built: number;
  garage_spaces: number;
  condition_score: number;
  neighborhood_tier: NeighborhoodTier;
  has_pool: number;
  distance_to_center_mi: number;
}

export interface SinglePredictionResult {
  predictedPrice: number;
  lowerBound95: number;
  upperBound95: number;
  pricePerSqft: number;
  contributions: {
    key: string;
    label: string;
    impact: number;
    valueDisplay: string;
  }[];
  baseValue: number;
}
