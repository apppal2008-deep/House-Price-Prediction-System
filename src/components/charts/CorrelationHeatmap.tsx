import React, { useState } from 'react';
import type { CorrelationMatrix } from '../../ml/types';

interface CorrelationHeatmapProps {
  correlation: CorrelationMatrix;
}

export const CorrelationHeatmap: React.FC<CorrelationHeatmapProps> = ({ correlation }) => {
  const [hoveredCell, setHoveredCell] = useState<{ r: string; c: string; val: number } | null>(null);
  const { labels, matrix } = correlation;

  const getCellStyle = (val: number, isDiag: boolean): { bg: string; text: string } => {
    if (isDiag) {
      return { bg: 'rgba(15, 76, 129, 0.92)', text: '#FFFFFF' };
    }
    const abs = Math.min(1, Math.abs(val));
    if (val >= 0) {
      return {
        bg: `rgba(15, 76, 129, ${(0.08 + abs * 0.72).toFixed(2)})`,
        text: abs > 0.48 ? '#FFFFFF' : '#0F172A',
      };
    }
    return {
      bg: `rgba(217, 119, 6, ${(0.08 + abs * 0.65).toFixed(2)})`,
      text: abs > 0.52 ? '#FFFFFF' : '#0F172A',
    };
  };

  return (
    <div data-testid="correlation-heatmap">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-[11px]">
          <thead>
            <tr>
              <th className="p-1.5 text-left font-medium text-slate-500" />
              {labels.map((lbl) => (
                <th key={lbl} className="p-1.5 text-center font-medium text-slate-600 whitespace-nowrap">
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={labels[i]}>
                <th className="p-1.5 pr-2 text-right font-medium text-slate-700 whitespace-nowrap">
                  {labels[i]}
                </th>
                {row.map((val, j) => {
                  const style = getCellStyle(val, i === j);
                  return (
                    <td
                      key={`${i}-${j}`}
                      onMouseEnter={() =>
                        setHoveredCell({ r: labels[i], c: labels[j], val })
                      }
                      onMouseLeave={() => setHoveredCell(null)}
                      style={{ backgroundColor: style.bg, color: style.text }}
                      className="border border-white p-1.5 text-center font-mono tabular-nums cursor-default transition-opacity"
                    >
                      {val.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>
          {hoveredCell
            ? `Corr(${hoveredCell.r}, ${hoveredCell.c}) = ${hoveredCell.val.toFixed(3)}`
            : 'Hover any matrix cell to inspect exact Pearson correlation coefficient.'}
        </span>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-[#0F4C81]" />
            <span>+1.0 Positive</span>
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-600" />
            <span>−1.0 Negative</span>
          </span>
        </div>
      </div>
    </div>
  );
};
