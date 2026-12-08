import React, { useState } from 'react';
import type { PredictionPoint } from '../../ml/types';
import { formatCompactCurrency, formatCurrency, formatSignedCurrency } from '../../utils/formatters';

interface ActualVsPredictedChartProps {
  points: PredictionPoint[];
  r2: number;
  rmse: number;
}

export const ActualVsPredictedChart: React.FC<ActualVsPredictedChartProps> = ({
  points,
  r2,
  rmse,
}) => {
  const [hovered, setHovered] = useState<PredictionPoint | null>(null);

  if (points.length === 0) {
    return (
      <div className="flex h-72 items-center justify-center text-sm text-slate-500">
        No test predictions available.
      </div>
    );
  }

  const width = 640;
  const height = 340;
  const pad = { top: 20, right: 24, bottom: 48, left: 68 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allVals = points.flatMap((p) => [p.actual, p.predicted]);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const margin = (rawMax - rawMin) * 0.06 || 50000;
  const minV = Math.max(0, Math.floor((rawMin - margin) / 50000) * 50000);
  const maxV = Math.ceil((rawMax + margin) / 50000) * 50000;
  const span = maxV - minV || 1;

  const xScale = (v: number) => pad.left + ((v - minV) / span) * plotW;
  const yScale = (v: number) => pad.top + plotH - ((v - minV) / span) * plotH;

  const ticks = 5;
  const tickValues = Array.from({ length: ticks + 1 }, (_, i) => minV + (span * i) / ticks);

  // ±10% error band polygon
  const bandPoints = [
    `${xScale(minV)},${yScale(Math.min(maxV, minV * 1.1))}`,
    `${xScale(maxV)},${yScale(Math.min(maxV, maxV * 1.1))}`,
    `${xScale(maxV)},${yScale(Math.max(minV, maxV * 0.9))}`,
    `${xScale(minV)},${yScale(Math.max(minV, minV * 0.9))}`,
  ].join(' ');

  return (
    <div className="relative select-none" data-testid="actual-vs-predicted-chart">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[#0F4C81]" />
            <span>Test Observation ({points.length})</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-slate-900" />
            <span>Ideal Fit (y = x)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-4 bg-sky-100 border border-sky-200" />
            <span>±10% Tolerance Band</span>
          </span>
        </div>
        <span className="font-mono tabular-nums text-slate-600">
          R² = {r2.toFixed(3)} · RMSE = {formatCurrency(rmse)}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Actual versus predicted house prices scatter plot"
      >
        {/* Grid lines */}
        {tickValues.map((tv, idx) => (
          <g key={idx}>
            <line
              x1={pad.left}
              y1={yScale(tv)}
              x2={width - pad.right}
              y2={yScale(tv)}
              stroke="#E2E8F0"
              strokeWidth={1}
            />
            <line
              x1={xScale(tv)}
              y1={pad.top}
              x2={xScale(tv)}
              y2={height - pad.bottom}
              stroke="#F1F5F9"
              strokeWidth={1}
            />
            <text
              x={pad.left - 8}
              y={yScale(tv) + 4}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {formatCompactCurrency(tv)}
            </text>
            <text
              x={xScale(tv)}
              y={height - pad.bottom + 16}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {formatCompactCurrency(tv)}
            </text>
          </g>
        ))}

        {/* ±10% Error corridor */}
        <polygon points={bandPoints} fill="#0F4C81" fillOpacity={0.07} />

        {/* 45-degree ideal fit line */}
        <line
          x1={xScale(minV)}
          y1={yScale(minV)}
          x2={xScale(maxV)}
          y2={yScale(maxV)}
          stroke="#0F172A"
          strokeWidth={1.5}
          strokeDasharray="5 4"
        />

        {/* Scatter observations */}
        {points.map((pt) => {
          const cx = xScale(pt.actual);
          const cy = yScale(pt.predicted);
          const isHovered = hovered?.id === pt.id;
          const within10 = pt.absErrorPct <= 10;
          return (
            <circle
              key={pt.id}
              cx={cx}
              cy={cy}
              r={isHovered ? 6 : 3.8}
              fill={within10 ? '#0F4C81' : '#D97706'}
              fillOpacity={isHovered ? 1 : 0.72}
              stroke={isHovered ? '#0F172A' : '#FFFFFF'}
              strokeWidth={isHovered ? 1.5 : 0.75}
              className="cursor-pointer transition-transform duration-150"
              onMouseEnter={() => setHovered(pt)}
              onMouseLeave={() => setHovered(null)}
            />
          );
        })}

        {/* Axis labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          Actual Sale Price (USD)
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-600 text-[11px] font-medium"
        >
          Predicted Price (USD)
        </text>
      </svg>

      {hovered && (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
          <div className="font-medium text-slate-900">
            {hovered.id} · {hovered.neighborhood_tier} · {hovered.area_sqft.toLocaleString()} sqft
          </div>
          <div className="flex items-center gap-4 font-mono tabular-nums">
            <span className="text-slate-600">Actual: {formatCurrency(hovered.actual)}</span>
            <span className="text-[#0F4C81] font-medium">Pred: {formatCurrency(hovered.predicted)}</span>
            <span className={hovered.absErrorPct <= 10 ? 'text-emerald-700' : 'text-amber-700'}>
              Residual: {formatSignedCurrency(hovered.residual)} ({hovered.absErrorPct.toFixed(1)}%)
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
