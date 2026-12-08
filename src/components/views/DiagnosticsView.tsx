import React, { useState } from 'react';
import { FEATURE_CATALOG } from '../../ml/dataset';
import type { FeatureKey, ModelTrainingConfig, TrainedModelArtifact } from '../../ml/types';
import { formatCurrency, formatPValue } from '../../utils/formatters';
import { CrossValidationChart } from '../charts/DistributionAndFoldCharts';
import { ResidualDistributionChart, ResidualsScatterChart } from '../charts/ResidualsCharts';

interface DiagnosticsViewProps {
  model: TrainedModelArtifact;
  config: ModelTrainingConfig;
  onRetrain: (nextConfig: ModelTrainingConfig) => void;
}

export const DiagnosticsView: React.FC<DiagnosticsViewProps> = ({
  model,
  config,
  onRetrain,
}) => {
  const [draftConfig, setDraftConfig] = useState<ModelTrainingConfig>(config);

  const toggleFeature = (key: FeatureKey) => {
    const exists = draftConfig.selectedFeatures.includes(key);
    if (exists && draftConfig.selectedFeatures.length === 1) return; // keep at least 1 feature
    const next = exists
      ? draftConfig.selectedFeatures.filter((f) => f !== key)
      : [...draftConfig.selectedFeatures, key];
    setDraftConfig({ ...draftConfig, selectedFeatures: next });
  };

  const hasChanges =
    JSON.stringify(draftConfig.selectedFeatures) !== JSON.stringify(config.selectedFeatures) ||
    draftConfig.testSplitRatio !== config.testSplitRatio ||
    draftConfig.ridgeAlpha !== config.ridgeAlpha ||
    draftConfig.logTransformTarget !== config.logTransformTarget;

  return (
    <div className="space-y-6">
      {/* Training Controls & Feature Selection */}
      <section className="rounded-lg border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <p className="text-xs font-medium text-slate-500">
              Train Set: {model.metrics.sampleCountTrain} · Hold-Out Test Set: {model.metrics.sampleCountTest}
            </p>
            <h1 className="mt-1 text-xl font-bold text-slate-900">
              Model Specification, Feature Selection &amp; Residual Diagnostics
            </h1>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onRetrain(draftConfig)}
              className="rounded-md bg-[#0B0D10] px-4 py-2 text-xs font-semibold text-[#FACC15] transition-colors hover:bg-zinc-800 whitespace-nowrap shrink-0"
            >
              {hasChanges ? 'Apply & Retrain Model' : 'Retrain Model'}
            </button>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <div className="mb-2.5 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                Active Predictor Variables ({draftConfig.selectedFeatures.length}/{FEATURE_CATALOG.length})
              </h2>
              <button
                type="button"
                onClick={() =>
                  setDraftConfig({
                    ...draftConfig,
                    selectedFeatures: FEATURE_CATALOG.map((f) => f.key),
                  })
                }
                className="text-xs font-semibold text-[#0B0D10] underline decoration-[#FACC15] decoration-2 underline-offset-4 hover:text-slate-700"
              >
                Select All
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {FEATURE_CATALOG.map((feat) => {
                const checked = draftConfig.selectedFeatures.includes(feat.key);
                return (
                  <label
                    key={feat.key}
                    className={`flex items-center justify-between rounded-md px-3 py-2 text-xs cursor-pointer transition-colors ${
                      checked
                        ? 'bg-[#E0F2FE] text-[#0B0D10] font-medium'
                        : 'bg-[#FEFCE8] text-slate-600 hover:bg-[#FEF9C3]'
                    }`}
                  >
                    <span>{feat.label}</span>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleFeature(feat.key)}
                      className="h-4 w-4 accent-[#0B0D10]"
                    />
                  </label>
                );
              })}
            </div>
          </div>

          <div className="space-y-3 lg:col-span-5">
            <h2 className="text-sm font-semibold text-slate-900">Hyperparameters &amp; Validation</h2>

            <div className="rounded-md bg-slate-50 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="split-ratio-select" className="font-medium text-slate-700">
                  Train / Test Split Ratio
                </label>
                <span className="font-mono tabular-nums text-slate-900 font-semibold">
                  {Math.round((1 - draftConfig.testSplitRatio) * 100)} /{' '}
                  {Math.round(draftConfig.testSplitRatio * 100)}
                </span>
              </div>
              <select
                id="split-ratio-select"
                value={draftConfig.testSplitRatio}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, testSplitRatio: Number(e.target.value) })
                }
                className="mt-2 w-full rounded border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              >
                <option value={0.15}>85% Train / 15% Test</option>
                <option value={0.2}>80% Train / 20% Test (Standard)</option>
                <option value={0.25}>75% Train / 25% Test</option>
                <option value={0.3}>70% Train / 30% Test</option>
              </select>
            </div>

            <div className="rounded-md bg-slate-50 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="ridge-alpha-select" className="font-medium text-slate-700">
                  Regularization (OLS vs. Ridge L2)
                </label>
                <span className="font-mono tabular-nums text-slate-900 font-semibold">
                  α = {draftConfig.ridgeAlpha}
                </span>
              </div>
              <select
                id="ridge-alpha-select"
                value={draftConfig.ridgeAlpha}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, ridgeAlpha: Number(e.target.value) })
                }
                className="mt-2 w-full rounded border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              >
                <option value={0}>Ordinary Least Squares (α = 0)</option>
                <option value={1}>Light Ridge Regularization (α = 1.0)</option>
                <option value={10}>Moderate Ridge Regularization (α = 10.0)</option>
                <option value={50}>Strong Ridge Regularization (α = 50.0)</option>
              </select>
            </div>

            <label className="flex items-center justify-between rounded-md bg-slate-50 p-3.5 text-xs cursor-pointer hover:bg-slate-100/80">
              <div>
                <div className="font-medium text-slate-800">Log-Transform Target Price</div>
                <div className="text-[11px] text-slate-500">
                  Fits ln(Price) with Duan smearing correction
                </div>
              </div>
              <input
                type="checkbox"
                checked={draftConfig.logTransformTarget}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, logTransformTarget: e.target.checked })
                }
                className="h-4 w-4 accent-[#0F4C81]"
              />
            </label>
          </div>
        </div>
      </section>

      {/* Residual Diagnostics Visuals */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-6">
          <div className="mb-3 border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">
              Residuals vs. Predicted Values
            </h2>
            <p className="text-xs text-slate-500">
              Verifies constant error variance and unbiased linear fit across price ranges
            </p>
          </div>
          <ResidualsScatterChart points={model.testPredictions} rmse={model.metrics.rmse} />
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6">
          <div className="mb-3 border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">
              Residual Distribution &amp; Normality
            </h2>
            <p className="text-xs text-slate-500">
              Symmetric bell-shaped residual spread supports valid confidence intervals
            </p>
          </div>
          <ResidualDistributionChart bins={model.residualHistogram} />
        </div>
      </section>

      {/* 5-Fold Cross Validation + Statistical Summary Table */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-4">
          <div className="mb-4 border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">5-Fold Cross-Validation</h2>
            <p className="text-xs text-slate-500">
              Out-of-sample generalization across 5 rotated dataset partitions
            </p>
          </div>
          <CrossValidationChart folds={model.foldMetrics} meanR2={model.metrics.cvR2Mean} />
          <div className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 text-xs">
            <div>
              <div className="text-slate-500">Mean CV RMSE</div>
              <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-slate-900">
                {formatCurrency(model.metrics.cvRmseMean)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Explained Variance</div>
              <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-slate-900">
                {(model.metrics.explainedVariance * 100).toFixed(2)}%
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Regression Coefficients &amp; Multicollinearity (VIF)
              </h2>
              <p className="text-xs text-slate-500">
                Model Intercept: <span className="font-mono tabular-nums">{formatCurrency(model.intercept)}</span> · VIF &lt; 5.0 indicates low collinearity
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 font-medium">Feature</th>
                  <th className="py-2 text-right font-medium">Slope (β)</th>
                  <th className="py-2 text-right font-medium">Std. β</th>
                  <th className="py-2 text-right font-medium">Std. Err</th>
                  <th className="py-2 text-right font-medium">t-Stat</th>
                  <th className="py-2 text-right font-medium">p-Value</th>
                  <th className="py-2 text-right font-medium">VIF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {model.featureImportance.map((row) => {
                  const isSig = row.pValue < 0.05;
                  const highVif = row.vif >= 5;
                  return (
                    <tr key={row.key} className="hover:bg-slate-50">
                      <td className="py-2 font-medium text-slate-900">{row.label}</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {model.config.logTransformTarget
                          ? `${(row.coefficient * 100).toFixed(2)}%`
                          : formatCurrency(row.coefficient)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-[#0F4C81] font-medium">
                        {row.standardizedBeta >= 0 ? '+' : ''}
                        {row.standardizedBeta.toFixed(3)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                        {model.config.logTransformTarget
                          ? row.stdError.toFixed(4)
                          : formatCurrency(row.stdError)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                        {row.tStat.toFixed(2)}
                      </td>
                      <td
                        className={`py-2 text-right font-mono tabular-nums font-medium ${
                          isSig ? 'text-emerald-700' : 'text-amber-700'
                        }`}
                      >
                        {formatPValue(row.pValue)}
                      </td>
                      <td
                        className={`py-2 text-right font-mono tabular-nums ${
                          highVif ? 'text-amber-700 font-semibold' : 'text-slate-600'
                        }`}
                      >
                        {row.vif.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
