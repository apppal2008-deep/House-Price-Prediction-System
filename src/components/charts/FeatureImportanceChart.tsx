import React, { useState } from 'react';
import type { FeatureImportanceRow } from '../../ml/types';

interface FeatureImportanceChartProps {
  rows: FeatureImportanceRow[];
}

export const FeatureImportanceChart: React.FC<FeatureImportanceChartProps> = ({ rows }) => {
  const [metricMode, setMetricMode] = useState<'beta' | 'pearson'>('beta');

  if (rows.length === 0) return null;

  const sorted = [...rows].sort((a, b) =>
    metricMode === 'beta'
      ? Math.abs(b.standardizedBeta) - Math.abs(a.standardizedBeta)
      : Math.abs(b.pearsonR) - Math.abs(a.pearsonR)
  );

  const maxAbs = Math.max(
    0.1,
    ...sorted.map((r) => (metricMode === 'beta' ? Math.abs(r.standardizedBeta) : Math.abs(r.pearsonR)))
  );

  return (
    <div data-testid="feature-importance-chart">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs text-slate-500">
          {metricMode === 'beta'
            ? 'Standardized Regression Weight (β) per 1σ Change'
            : 'Bivariate Pearson Correlation (r) with Sale Price'}
        </div>
        <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => setMetricMode('beta')}
            className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              metricMode === 'beta'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Standardized β
          </button>
          <button
            type="button"
            onClick={() => setMetricMode('pearson')}
            className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              metricMode === 'pearson'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Pearson r
          </button>
        </div>
      </div>

      <div className="space-y-2.5">
        {sorted.map((row) => {
          const val = metricMode === 'beta' ? row.standardizedBeta : row.pearsonR;
          const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
          const isPositive = val >= 0;
          const sigStars = row.pValue < 0.001 ? '**' : row.pValue < 0.05 ? '*' : '';

          return (
            <div key={row.key} className="grid grid-cols-[140px_1fr_72px] items-center gap-3 text-xs">
              <div className="truncate font-medium text-slate-700" title={row.label}>
                {row.label}
                {metricMode === 'beta' && sigStars && (
                  <span className="ml-1 font-mono text-slate-400">{sigStars}</span>
                )}
              </div>
              <div className="h-5 w-full rounded bg-slate-100 overflow-hidden flex items-center">
                <div
                  className={`h-full rounded transition-all duration-200 ${
                    isPositive ? 'bg-[#0F4C81]' : 'bg-amber-600'
                  }`}
                  style={{ width: `${Math.max(2, pct)}%` }}
                />
              </div>
              <div
                className={`text-right font-mono tabular-nums font-medium ${
                  isPositive ? 'text-slate-900' : 'text-amber-700'
                }`}
              >
                {val >= 0 ? '+' : ''}
                {val.toFixed(3)}
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-2.5 text-[11px] text-slate-500">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-[#0F4C81]" />
            <span>Positive price driver</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-amber-600" />
            <span>Inverse price driver</span>
          </span>
        </div>
        <span>* p &lt; 0.05 · ** p &lt; 0.001</span>
      </div>
    </div>
  );
};
