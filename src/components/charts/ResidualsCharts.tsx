import React, { useState } from 'react';
import type { HistogramBin, PredictionPoint } from '../../ml/types';
import { formatCompactCurrency, formatCurrency, formatSignedCurrency } from '../../utils/formatters';

interface ResidualsScatterProps {
  points: PredictionPoint[];
  rmse: number;
}

export const ResidualsScatterChart: React.FC<ResidualsScatterProps> = ({ points, rmse }) => {
  const [hovered, setHovered] = useState<PredictionPoint | null>(null);

  if (points.length === 0) return null;

  const width = 560;
  const height = 290;
  const pad = { top: 20, right: 20, bottom: 44, left: 66 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const preds = points.map((p) => p.predicted);
  const resids = points.map((p) => p.residual);
  const minX = Math.max(0, Math.min(...preds) * 0.92);
  const maxX = Math.max(...preds) * 1.05;
  const maxAbsY = Math.max(rmse * 2.4, ...resids.map((r) => Math.abs(r))) * 1.1;

  const xScale = (v: number) => pad.left + ((v - minX) / (maxX - minX || 1)) * plotW;
  const yScale = (v: number) => pad.top + plotH / 2 - (v / (maxAbsY || 1)) * (plotH / 2);

  const xTicks = 4;
  const xTickVals = Array.from({ length: xTicks + 1 }, (_, i) => minX + ((maxX - minX) * i) / xTicks);
  const yTickVals = [-maxAbsY * 0.8, -maxAbsY * 0.4, 0, maxAbsY * 0.4, maxAbsY * 0.8];

  const band2Sigma = rmse * 1.96;

  return (
    <div data-testid="residuals-scatter-chart">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
        <span>Homoscedasticity Check (Zero-Mean Error Band)</span>
        <span className="font-mono tabular-nums">±1.96σ = ±{formatCurrency(band2Sigma)}</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Residuals versus predicted price scatter plot"
      >
        {/* ±1.96σ shaded corridor */}
        <rect
          x={pad.left}
          y={yScale(Math.min(maxAbsY, band2Sigma))}
          width={plotW}
          height={Math.max(0, yScale(-Math.min(maxAbsY, band2Sigma)) - yScale(Math.min(maxAbsY, band2Sigma)))}
          fill="#0F4C81"
          fillOpacity={0.05}
        />

        {yTickVals.map((yv, i) => (
          <g key={i}>
            <line
              x1={pad.left}
              y1={yScale(yv)}
              x2={width - pad.right}
              y2={yScale(yv)}
              stroke={yv === 0 ? '#0F172A' : '#E2E8F0'}
              strokeWidth={yv === 0 ? 1.25 : 1}
              strokeDasharray={yv === 0 ? '4 4' : undefined}
            />
            <text
              x={pad.left - 8}
              y={yScale(yv) + 4}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {yv === 0 ? '$0' : `${yv > 0 ? '+' : '-'}${formatCompactCurrency(Math.abs(yv)).replace('-', '')}`}
            </text>
          </g>
        ))}

        {xTickVals.map((xv, i) => (
          <text
            key={i}
            x={xScale(xv)}
            y={height - pad.bottom + 16}
            textAnchor="middle"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            {formatCompactCurrency(xv)}
          </text>
        ))}

        {points.map((pt) => {
          const isOutlier = Math.abs(pt.residual) > band2Sigma;
          const isHovered = hovered?.id === pt.id;
          return (
            <circle
              key={pt.id}
              cx={xScale(pt.predicted)}
              cy={yScale(pt.residual)}
              r={isHovered ? 5.5 : 3.5}
              fill={isOutlier ? '#DC2626' : '#0F4C81'}
              fillOpacity={isHovered ? 1 : 0.72}
              stroke="#FFFFFF"
              strokeWidth={0.75}
              className="cursor-pointer"
              onMouseEnter={() => setHovered(pt)}
              onMouseLeave={() => setHovered(null)}
            />
          );
        })}

        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          Predicted Sale Price
        </text>
      </svg>

      {hovered && (
        <div className="mt-2 flex items-center justify-between rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs">
          <span className="font-medium text-slate-800">{hovered.id}</span>
          <span className="font-mono tabular-nums text-slate-600">
            Pred {formatCurrency(hovered.predicted)} · Residual {formatSignedCurrency(hovered.residual)}
          </span>
        </div>
      )}
    </div>
  );
};

interface ResidualDistributionProps {
  bins: HistogramBin[];
}

export const ResidualDistributionChart: React.FC<ResidualDistributionProps> = ({ bins }) => {
  if (bins.length === 0) return null;

  const width = 560;
  const height = 290;
  const pad = { top: 20, right: 20, bottom: 44, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxCount = Math.max(
    1,
    ...bins.map((b) => Math.max(b.count, b.normalExpected ?? 0))
  ) * 1.15;

  const barW = plotW / bins.length;
  const yScale = (c: number) => pad.top + plotH - (c / maxCount) * plotH;

  const curvePoints = bins
    .map((b, i) => {
      const cx = pad.left + i * barW + barW / 2;
      const cy = yScale(b.normalExpected ?? 0);
      return `${cx},${cy}`;
    })
    .join(' ');

  return (
    <div data-testid="residual-distribution-chart">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
        <span>Error Normality Check (Histogram vs. Theoretical Normal Curve)</span>
        <span className="inline-flex items-center gap-2">
          <span className="h-0.5 w-4 bg-amber-600" />
          <span>Normal Fit</span>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Histogram of regression residuals with normal curve overlay"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
          const val = Math.round(maxCount * frac);
          const y = yScale(val);
          return (
            <g key={idx}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {val}
              </text>
            </g>
          );
        })}

        {bins.map((b, idx) => {
          const x = pad.left + idx * barW + 2;
          const w = Math.max(4, barW - 4);
          const y = yScale(b.count);
          const h = Math.max(0, pad.top + plotH - y);
          return (
            <g key={idx}>
              <rect
                x={x}
                y={y}
                width={w}
                height={h}
                rx={2}
                fill="#0F4C81"
                fillOpacity={0.78}
              />
              {idx % 2 === 0 && (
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

        <polyline
          fill="none"
          stroke="#D97706"
          strokeWidth={2.2}
          strokeLinejoin="round"
          points={curvePoints}
        />

        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          Prediction Residual (Actual − Predicted)
        </text>
      </svg>
    </div>
  );
};
