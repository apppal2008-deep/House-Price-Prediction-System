import React from 'react';
import type { CleanedHousingRecord, EdaSummary, TrainedModelArtifact } from '../../ml/types';
import { formatCompactCurrency, formatCurrency, formatPValue } from '../../utils/formatters';
import { ActualVsPredictedChart } from '../charts/ActualVsPredictedChart';
import { FeatureImportanceChart } from '../charts/FeatureImportanceChart';

interface OverviewViewProps {
  model: TrainedModelArtifact;
  eda: EdaSummary;
  cleanedData: CleanedHousingRecord[];
  onNavigate: (tab: 'overview' | 'eda' | 'diagnostics' | 'predictor' | 'deploy') => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  model,
  eda,
  cleanedData,
  onNavigate,
}) => {
  const { metrics, featureImportance, testPredictions, cleaningAudit } = model;
  const topDriver = featureImportance[0];
  const secondDriver = featureImportance[1];
  const within10Pct =
    testPredictions.length > 0
      ? (testPredictions.filter((p) => p.absErrorPct <= 10).length / testPredictions.length) * 100
      : 0;

  return (
    <div className="space-y-6">
      {/* Executive Model Summary Header */}
      <section className="rounded-lg border border-zinc-800 bg-[#0B0D10] p-6 text-white">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-[#BAE6FD]">
              {model.datasetName} · {cleaningAudit.cleanedRowCount.toLocaleString()} cleaned records ·{' '}
              {model.config.selectedFeatures.length} active predictors
            </p>
            <h1 className="mt-1 text-2xl font-bold tracking-tight text-white text-balance">
              Linear Regression Valuation &amp; Accuracy Overview
            </h1>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              {model.config.ridgeAlpha > 0
                ? `Ridge-regularized regression (α = ${model.config.ridgeAlpha})`
                : 'Ordinary Least Squares (OLS) multiple linear regression'}{' '}
              explains{' '}
              <span className="font-mono tabular-nums font-semibold text-[#FACC15]">
                {(metrics.r2 * 100).toFixed(1)}%
              </span>{' '}
              of residential sale price variance on held-out test listings.{' '}
              {topDriver && secondDriver && (
                <>
                  Primary valuation drivers are{' '}
                  <span className="font-medium text-white">{topDriver.label}</span> (β ={' '}
                  {topDriver.standardizedBeta.toFixed(2)}) and{' '}
                  <span className="font-medium text-white">{secondDriver.label}</span> (β ={' '}
                  {secondDriver.standardizedBeta.toFixed(2)}).
                </>
              )}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => onNavigate('predictor')}
              className="rounded-md bg-[#FACC15] px-4 py-2 text-xs font-semibold text-[#0B0D10] transition-colors hover:bg-[#EAB308] whitespace-nowrap shrink-0"
            >
              Open Price Predictor
            </button>
            <button
              type="button"
              onClick={() => onNavigate('diagnostics')}
              className="rounded-md border border-zinc-700 bg-zinc-900 px-4 py-2 text-xs font-semibold text-[#BAE6FD] transition-colors hover:bg-zinc-800 whitespace-nowrap shrink-0"
            >
              Tune Features &amp; Residuals
            </button>
          </div>
        </div>
      </section>

      {/* 6-Metric KPI Strip */}
      <section
        aria-label="Model performance metrics"
        className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6"
      >
        <div className="rounded-lg border border-slate-900/15 bg-white/95 p-4">
          <div className="text-xs font-medium text-slate-600">Test R² Score</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#0B0D10]">
            {metrics.r2.toFixed(3)}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Train {metrics.trainR2.toFixed(3)}
          </div>
        </div>

        <div className="rounded-lg border border-slate-900/15 bg-white/95 p-4">
          <div className="text-xs font-medium text-slate-600">Adjusted R²</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#0B0D10]">
            {metrics.adjustedR2.toFixed(3)}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {model.config.selectedFeatures.length} features
          </div>
        </div>

        <div className="rounded-lg border border-slate-900/15 bg-white/95 p-4">
          <div className="text-xs font-medium text-slate-600">Test RMSE</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#0B0D10]">
            {formatCompactCurrency(metrics.rmse)}
          </div>
          <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
            {formatCurrency(metrics.rmse)}
          </div>
        </div>

        <div className="rounded-lg border border-slate-900/15 bg-white/95 p-4">
          <div className="text-xs font-medium text-slate-600">Mean Abs. Error</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#0B0D10]">
            {formatCompactCurrency(metrics.mae)}
          </div>
          <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
            {formatCurrency(metrics.mae)}
          </div>
        </div>

        <div className="rounded-lg border border-slate-900/15 bg-[#FEFCE8] p-4">
          <div className="text-xs font-medium text-slate-700">Test MAPE</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#0B0D10]">
            {metrics.mape.toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-emerald-700 font-medium">
            {within10Pct.toFixed(0)}% within ±10%
          </div>
        </div>

        <div className="rounded-lg border border-zinc-800 bg-[#0B0D10] p-4 text-white">
          <div className="text-xs font-medium text-[#BAE6FD]">5-Fold CV R²</div>
          <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-[#FACC15]">
            {metrics.cvR2Mean.toFixed(3)}
          </div>
          <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-400">
            ±{metrics.cvR2Std.toFixed(3)} std
          </div>
        </div>
      </section>

      {/* Primary Visualization Split: Actual vs Predicted + Feature Importance */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-7">
          <div className="mb-4 flex items-center justify-between gap-4 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Actual vs. Predicted Sale Price
              </h2>
              <p className="text-xs text-slate-500">
                Out-of-sample test validation ({metrics.sampleCountTest} held-out properties)
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('diagnostics')}
              className="text-xs font-medium text-[#0F4C81] hover:underline whitespace-nowrap shrink-0"
            >
              Inspect Residuals
            </button>
          </div>
          <ActualVsPredictedChart
            points={testPredictions}
            r2={metrics.r2}
            rmse={metrics.rmse}
          />
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-5">
          <div className="mb-4 flex items-center justify-between gap-4 border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Feature Importance Ranking
              </h2>
              <p className="text-xs text-slate-500">
                Ranked by magnitude of standardized effect on sale price
              </p>
            </div>
          </div>
          <FeatureImportanceChart rows={featureImportance} />
        </div>
      </section>

      {/* Market Segment Summary & Top Regression Weights */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-6">
          <div className="mb-4 flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Neighborhood Tier Pricing Benchmarks
              </h2>
              <p className="text-xs text-slate-500">
                Cleaned dataset breakdown across {cleanedData.length.toLocaleString()} listings
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('eda')}
              className="text-xs font-medium text-[#0F4C81] hover:underline whitespace-nowrap shrink-0"
            >
              Explore Data
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 font-medium">Neighborhood Tier</th>
                  <th className="py-2 text-right font-medium">Listings</th>
                  <th className="py-2 text-right font-medium">Median Price</th>
                  <th className="py-2 text-right font-medium">Mean Price</th>
                  <th className="py-2 text-right font-medium">Avg $/sqft</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {eda.neighborhoodBreakdown.map((seg) => (
                  <tr key={seg.tier} className="hover:bg-slate-50">
                    <td className="py-2.5 font-medium text-slate-900">{seg.tier}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
                      {seg.count}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums font-medium text-slate-900">
                      {formatCurrency(seg.medianPrice)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
                      {formatCurrency(seg.meanPrice)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#0F4C81] font-medium">
                      ${Math.round(seg.avgPricePerSqft)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6">
          <div className="mb-4 flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Top Statistically Significant Predictors
              </h2>
              <p className="text-xs text-slate-500">
                Marginal dollar impact per unit increase (holding other features constant)
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 font-medium">Feature</th>
                  <th className="py-2 text-right font-medium">Slope (β)</th>
                  <th className="py-2 text-right font-medium">t-Statistic</th>
                  <th className="py-2 text-right font-medium">p-Value</th>
                  <th className="py-2 text-right font-medium">VIF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {featureImportance.slice(0, 6).map((row) => (
                  <tr key={row.key} className="hover:bg-slate-50">
                    <td className="py-2.5 font-medium text-slate-900">{row.label}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-900">
                      {model.config.logTransformTarget
                        ? `${(row.coefficient * 100).toFixed(2)}%`
                        : `${row.coefficient >= 0 ? '+' : '-'}${formatCurrency(Math.abs(row.coefficient))}`}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
                      {row.tStat.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-emerald-700 font-medium">
                      {formatPValue(row.pValue)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
                      {row.vif.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
