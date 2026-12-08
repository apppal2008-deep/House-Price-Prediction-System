import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_SELECTED_FEATURES, generateHousingDataset, parseHousingCsv } from './dataset';
import {
  cleanHousingDataset,
  computeEdaSummary,
  invertMatrix,
  pearsonCorrelation,
  predictSingleProperty,
  studentTTwoTailedPValue,
  trainAndEvaluateLinearModel,
} from './linearRegression';
import type { ModelTrainingConfig } from './types';

const baseConfig: ModelTrainingConfig = {
  selectedFeatures: DEFAULT_SELECTED_FEATURES,
  testSplitRatio: 0.2,
  ridgeAlpha: 0,
  logTransformTarget: false,
  randomSeed: 42,
  cleaning: {
    removeDuplicates: true,
    imputeMissing: true,
    outlierStrategy: 'iqr_cap',
  },
};

test('dataset generator includes duplicates and missing values and cleans them accurately', () => {
  const raw = generateHousingDataset(200, 42);
  assert.ok(raw.length > 200, 'should contain injected duplicate records');

  const { cleaned, audit } = cleanHousingDataset(raw, baseConfig.cleaning);
  assert.ok(audit.duplicatesRemoved > 0, 'should detect and remove duplicates');
  assert.ok(audit.totalMissingImputed > 0, 'should impute missing values');
  assert.equal(cleaned.length, 200, 'cleaned dataset should match unique record count');

  for (const row of cleaned) {
    assert.ok(Number.isFinite(row.area_sqft) && row.area_sqft > 0);
    assert.ok(Number.isFinite(row.price) && row.price > 0);
  }
});

test('matrix inversion produces identity when multiplied back', () => {
  const m = [
    [4, 2, 1],
    [2, 5, 2],
    [1, 2, 6],
  ];
  const inv = invertMatrix(m);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) sum += m[i][k] * inv[k][j];
      const expected = i === j ? 1 : 0;
      assert.ok(Math.abs(sum - expected) < 1e-8);
    }
  }
});

test('linear regression achieves high R2 and reasonable coefficients on housing dataset', () => {
  const raw = generateHousingDataset(548, 42);
  const { artifact, cleanedData } = trainAndEvaluateLinearModel(raw, baseConfig);

  assert.ok(artifact.metrics.r2 > 0.85, `Expected R2 > 0.85, got ${artifact.metrics.r2}`);
  assert.ok(artifact.metrics.cvR2Mean > 0.85, `Expected 5-Fold CV R2 > 0.85, got ${artifact.metrics.cvR2Mean}`);
  assert.ok(artifact.metrics.rmse < 55000, `Expected RMSE < 55000, got ${artifact.metrics.rmse}`);
  assert.ok(artifact.coefficients.area_sqft > 100 && artifact.coefficients.area_sqft < 240);
  assert.ok(artifact.coefficients.neighborhood_score > 30000);
  assert.ok(artifact.coefficients.property_age < 0, 'Older properties should have negative age coefficient');
  assert.equal(artifact.foldMetrics.length, 5);
  assert.ok(cleanedData.length > 500);
});

test('single property prediction increases when living area or neighborhood tier increases', () => {
  const raw = generateHousingDataset(300, 42);
  const { artifact } = trainAndEvaluateLinearModel(raw, baseConfig);

  const smaller = predictSingleProperty(artifact, {
    area_sqft: 1600,
    bedrooms: 3,
    bathrooms: 2,
    stories: 1,
    lot_size_sqft: 5500,
    year_built: 2010,
    garage_spaces: 2,
    condition_score: 3,
    neighborhood_tier: 'Suburban',
    has_pool: 0,
    distance_to_center_mi: 7,
  });

  const largerPrime = predictSingleProperty(artifact, {
    area_sqft: 3200,
    bedrooms: 3,
    bathrooms: 2,
    stories: 1,
    lot_size_sqft: 5500,
    year_built: 2010,
    garage_spaces: 2,
    condition_score: 3,
    neighborhood_tier: 'Prime',
    has_pool: 0,
    distance_to_center_mi: 7,
  });

  assert.ok(largerPrime.predictedPrice > smaller.predictedPrice + 250000);
  assert.ok(smaller.lowerBound95 < smaller.predictedPrice);
  assert.ok(smaller.upperBound95 > smaller.predictedPrice);
});

test('EDA summary and CSV parser work cleanly', () => {
  const csv = [
    'id,area_sqft,bedrooms,bathrooms,stories,lot_size_sqft,year_built,garage_spaces,condition_score,neighborhood_tier,has_pool,distance_to_center_mi,price',
    ...Array.from({ length: 20 }, (_, i) =>
      `P-${i},${1200 + i * 100},3,2,2,5000,2005,2,4,Established,0,5,${280000 + i * 18000}`
    ),
  ].join('\n');

  const parsed = parseHousingCsv(csv);
  assert.equal(parsed.length, 20);
  const { cleaned } = cleanHousingDataset(parsed, baseConfig.cleaning);
  const eda = computeEdaSummary(cleaned);
  assert.equal(eda.correlationMatrix.labels.length, 9);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3], [2, 4, 6]) - 1) < 1e-9);
  assert.ok(studentTTwoTailedPValue(5.0, 100) < 0.001);
});
