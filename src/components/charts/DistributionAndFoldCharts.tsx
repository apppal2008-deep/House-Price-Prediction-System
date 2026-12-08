import React from 'react';
import type { HistogramBin } from '../../ml/types';
import { formatCompactCurrency, formatCurrency, formatSignedCurrency } from '../../utils/formatters';

interface PriceDistributionChartProps {
  bins: HistogramBin[];
}

export const PriceDistributionChart: React.FC<PriceDistributionChartProps> = ({ bins }) => {
  if (bins.length === 0) return null;

  const width = 560;
  const height = 270;
  const pad = { top: 18, right: 16, bottom: 42, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxCount = Math.max(1, ...bins.map((b) => b.count)) * 1.12;
  const barW = plotW / bins.length;
  const yScale = (c: number) => pad.top + plotH - (c / maxCount) * plotH;

  return (
    <div data-testid="price-distribution-chart">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto" role="img" aria-label="House sale price distribution histogram">
        {[0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
          const val = Math.round(maxCount * f);
          const y = yScale(val);
          return (
            <g key={idx}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" className="fill-slate-500 text-[10px] font-mono tabular-nums">
                {val}
              </text>
            </g>
          );
        })}

        {bins.map((b, i) => {
          const x = pad.left + i * barW + 2;
          const w = Math.max(6, barW - 4);
          const y = yScale(b.count);
          const h = Math.max(0, pad.top + plotH - y);
          return (
            <g key={i}>
              <rect x={x} y={y} width={w} height={h} rx={2} fill="#0F4C81" fillOpacity={0.85} />
              <text
                x={x + w / 2}
                y={y - 4}
                textAnchor="middle"
                className="fill-slate-600 text-[9px] font-mono tabular-nums"
              >
                {b.count > 0 ? b.count : ''}
              </text>
              {i % 2 === 0 && (
                <text
                  x={x + w / 2}
                  y={height - pad.bottom + 15}
                  textAnchor="middle"
                  className="fill-slate-500 text-[9px] font-mono tabular-nums"
                >
                  {b.label}
                </text>
              )}
            </g>
          );
        })}

        <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" className="fill-slate-600 text-[11px] font-medium">
          Cleaned Sale Price Bucket (USD)
        </text>
      </svg>
    </div>
  );
};

interface CrossValidationChartProps {
  folds: { fold: number; r2: number; rmse: number; mae: number }[];
  meanR2: number;
}

export const CrossValidationChart: React.FC<CrossValidationChartProps> = ({ folds, meanR2 }) => {
  return (
    <div className="space-y-3" data-testid="cv-folds-chart">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>5-Fold Out-of-Sample Validation Stability</span>
        <span className="font-mono tabular-nums text-slate-700 font-medium">
          Mean R² = {meanR2.toFixed(4)}
        </span>
      </div>
      <div className="space-y-2">
        {folds.map((f) => {
          const pct = Math.max(0, Math.min(100, f.r2 * 100));
          return (
            <div key={f.fold} className="grid grid-cols-[64px_1fr_140px] items-center gap-3 text-xs">
              <span className="font-medium text-slate-700">Fold {f.fold}</span>
              <div className="h-4 w-full rounded bg-slate-100 overflow-hidden">
                <div
                  className="h-full rounded bg-[#0F4C81]"
                  style={{ width: `${pct}%` }}
                />
              </div>
              <div className="text-right font-mono tabular-nums text-slate-700">
                R² {f.r2.toFixed(3)} · {formatCompactCurrency(f.rmse)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

interface ContributionWaterfallProps {
  baseValue: number;
  predictedPrice: number;
  contributions: { key: string; label: string; impact: number; valueDisplay: string }[];
}

export const ContributionWaterfallChart: React.FC<ContributionWaterfallProps> = ({
  baseValue,
  predictedPrice,
  contributions,
}) => {
  const maxImpact = Math.max(25000, ...contributions.map((c) => Math.abs(c.impact)));

  return (
    <div className="space-y-2.5" data-testid="valuation-waterfall">
      <div className="flex items-center justify-between border-b border-slate-200 pb-2 text-xs">
        <span className="font-medium text-slate-600">Dataset Baseline Property</span>
        <span className="font-mono tabular-nums font-semibold text-slate-900">
          {formatCurrency(baseValue)}
        </span>
      </div>

      {contributions.slice(0, 8).map((item) => {
        const widthPct = Math.min(100, (Math.abs(item.impact) / maxImpact) * 100);
        const positive = item.impact >= 0;
        return (
          <div key={item.key} className="grid grid-cols-[128px_102px_1fr_82px] items-center gap-2 text-xs">
            <span className="truncate font-medium text-slate-800">{item.label}</span>
            <span className="truncate font-mono tabular-nums text-[11px] text-slate-500">
              {item.valueDisplay}
            </span>
            <div className="h-3.5 w-full rounded bg-slate-100 overflow-hidden">
              <div
                className={`h-full rounded ${positive ? 'bg-[#0F4C81]' : 'bg-amber-600'}`}
                style={{ width: `${Math.max(3, widthPct)}%` }}
              />
            </div>
            <span
              className={`text-right font-mono tabular-nums font-medium ${
                positive ? 'text-emerald-700' : 'text-amber-700'
              }`}
            >
              {formatSignedCurrency(item.impact)}
            </span>
          </div>
        );
      })}

      <div className="flex items-center justify-between border-t border-slate-200 pt-2.5 text-xs">
        <span className="font-semibold text-slate-900">Estimated Fair Market Value</span>
        <span className="font-mono tabular-nums text-sm font-bold text-[#0F4C81]">
          {formatCurrency(predictedPrice)}
        </span>
      </div>
    </div>
  );
};
