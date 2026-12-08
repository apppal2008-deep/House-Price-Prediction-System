import React, { useMemo, useRef, useState } from 'react';
import { Upload, Download, RotateCcw, Search } from 'lucide-react';
import type {
  CleanedHousingRecord,
  CleaningAudit,
  CleaningConfig,
  EdaSummary,
  OutlierStrategy,
} from '../../ml/types';
import { downloadTextFile, formatCurrency, formatNumber } from '../../utils/formatters';
import { CorrelationHeatmap } from '../charts/CorrelationHeatmap';
import { PriceDistributionChart } from '../charts/DistributionAndFoldCharts';

interface EdaViewProps {
  datasetName: string;
  cleaningConfig: CleaningConfig;
  audit: CleaningAudit;
  eda: EdaSummary;
  cleanedData: CleanedHousingRecord[];
  onUpdateCleaning: (next: CleaningConfig) => void;
  onUploadCsv: (csvText: string, filename: string) => void;
  onResetDataset: () => void;
  uploadError: string | null;
}

export const EdaView: React.FC<EdaViewProps> = ({
  datasetName,
  cleaningConfig,
  audit,
  eda,
  cleanedData,
  onUpdateCleaning,
  onUploadCsv,
  onResetDataset,
  uploadError,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [tierFilter, setTierFilter] = useState<string>('ALL');
  const [page, setPage] = useState(1);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pageSize = 10;

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return cleanedData.filter((row) => {
      if (tierFilter !== 'ALL' && row.neighborhood_tier !== tierFilter) return false;
      if (!q) return true;
      return (
        row.id.toLowerCase().includes(q) ||
        row.neighborhood_tier.toLowerCase().includes(q) ||
        String(row.year_built).includes(q)
      );
    });
  }, [cleanedData, searchQuery, tierFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedRows = filteredRows.slice((safePage - 1) * pageSize, safePage * pageSize);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onUploadCsv(reader.result, file.name);
        setPage(1);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleExportCleanedCsv = () => {
    const headers = [
      'id',
      'area_sqft',
      'bedrooms',
      'bathrooms',
      'stories',
      'lot_size_sqft',
      'year_built',
      'garage_spaces',
      'condition_score',
      'neighborhood_tier',
      'has_pool',
      'distance_to_center_mi',
      'price',
    ];
    const lines = [
      headers.join(','),
      ...cleanedData.map((r) =>
        [
          r.id,
          r.area_sqft,
          r.bedrooms,
          r.bathrooms,
          r.stories,
          r.lot_size_sqft,
          r.year_built,
          r.garage_spaces,
          r.condition_score,
          r.neighborhood_tier,
          r.has_pool,
          r.distance_to_center_mi,
          r.price,
        ].join(',')
      ),
    ];
    downloadTextFile('housing_data_cleaned.csv', lines.join('\n'), 'text/csv;charset=utf-8');
  };

  return (
    <div className="space-y-6">
      {/* Data Source & Cleaning Controls */}
      <section className="rounded-lg border border-slate-900/15 bg-white/95 p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <p className="text-xs font-medium text-slate-500">Active Dataset · {datasetName}</p>
            <h1 className="mt-1 text-xl font-bold text-slate-900">
              Data Cleaning Pipeline &amp; Exploratory Analysis
            </h1>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileChange}
              className="hidden"
              aria-label="Upload housing CSV file"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#0B0D10] px-3 py-2 text-xs font-semibold text-[#FACC15] hover:bg-zinc-800 whitespace-nowrap shrink-0"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upload CSV</span>
            </button>
            <button
              type="button"
              onClick={handleExportCleanedCsv}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-[#E0F2FE] px-3 py-2 text-xs font-semibold text-[#0B0D10] hover:bg-[#BAE6FD] whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Export Cleaned CSV</span>
            </button>
            <button
              type="button"
              onClick={onResetDataset}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-[#FEFCE8] whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset Default Data</span>
            </button>
          </div>
        </div>

        {uploadError && (
          <div className="mt-4 rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800">
            CSV Import Error: {uploadError}
          </div>
        )}

        {/* Interactive Preprocessing Controls + Audit Counts */}
        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-2.5 lg:col-span-5">
            <h2 className="text-sm font-semibold text-slate-900">Preprocessing Rules</h2>
            <label className="flex items-center justify-between rounded-md bg-[#E0F2FE]/70 px-3.5 py-2.5 text-xs cursor-pointer hover:bg-[#E0F2FE]">
              <span className="font-medium text-slate-800">Deduplicate exact MLS listings</span>
              <input
                type="checkbox"
                checked={cleaningConfig.removeDuplicates}
                onChange={(e) =>
                  onUpdateCleaning({ ...cleaningConfig, removeDuplicates: e.target.checked })
                }
                className="h-4 w-4 accent-[#0B0D10]"
              />
            </label>

            <label className="flex items-center justify-between rounded-md bg-[#E0F2FE]/70 px-3.5 py-2.5 text-xs cursor-pointer hover:bg-[#E0F2FE]">
              <span className="font-medium text-slate-800">
                Impute missing values (Median / Mode)
              </span>
              <input
                type="checkbox"
                checked={cleaningConfig.imputeMissing}
                onChange={(e) =>
                  onUpdateCleaning({ ...cleaningConfig, imputeMissing: e.target.checked })
                }
                className="h-4 w-4 accent-[#0B0D10]"
              />
            </label>

            <div className="rounded-md bg-[#FEFCE8] px-3.5 py-2.5">
              <label htmlFor="outlier-strategy" className="block text-xs font-medium text-slate-800">
                Outlier Handling (1.5× IQR Rule)
              </label>
              <select
                id="outlier-strategy"
                value={cleaningConfig.outlierStrategy}
                onChange={(e) =>
                  onUpdateCleaning({
                    ...cleaningConfig,
                    outlierStrategy: e.target.value as OutlierStrategy,
                  })
                }
                className="mt-1.5 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-[#0B0D10] focus:outline-none"
              >
                <option value="iqr_cap">Winsorize / Cap at IQR Bounds (Recommended)</option>
                <option value="iqr_remove">Drop Extreme Outlier Rows</option>
                <option value="none">Keep All Raw Outliers Unchanged</option>
              </select>
            </div>
          </div>

          <div className="lg:col-span-7">
            <h2 className="mb-3 text-sm font-semibold text-slate-900">Data Cleaning Audit Ledger</h2>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-md bg-[#E0F2FE]/70 p-3">
                <div className="text-[11px] text-slate-600">Raw Records</div>
                <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0B0D10]">
                  {audit.rawRowCount}
                </div>
              </div>
              <div className="rounded-md bg-[#FEF9C3] p-3">
                <div className="text-[11px] text-slate-700">Duplicates Removed</div>
                <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0B0D10]">
                  {audit.duplicatesRemoved}
                </div>
              </div>
              <div className="rounded-md bg-[#E0F2FE]/70 p-3">
                <div className="text-[11px] text-slate-600">Values Imputed</div>
                <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0B0D10]">
                  {audit.totalMissingImputed}
                </div>
              </div>
              <div className="rounded-md bg-[#0B0D10] p-3 text-white">
                <div className="text-[11px] text-[#BAE6FD]">Cleaned Records</div>
                <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#FACC15]">
                  {audit.cleanedRowCount}
                </div>
              </div>
            </div>

            {audit.missingValuesImputed.length > 0 ? (
              <div className="mt-3 overflow-x-auto border-t border-slate-200 pt-2">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-500">
                    <tr className="border-b border-slate-200">
                      <th className="px-2 py-1.5 font-medium">Field</th>
                      <th className="px-2 py-1.5 text-right font-medium">Missing Count</th>
                      <th className="px-2 py-1.5 font-medium">Strategy</th>
                      <th className="px-2 py-1.5 text-right font-medium">Imputed Fill Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {audit.missingValuesImputed.map((m) => (
                      <tr key={m.field}>
                        <td className="px-2 py-1.5 font-mono text-slate-800">{m.field}</td>
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums text-slate-700">
                          {m.count}
                        </td>
                        <td className="px-2 py-1.5 text-slate-600">{m.method}</td>
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums text-slate-900">
                          {m.fillValue}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-500">
                {cleaningConfig.imputeMissing
                  ? 'No missing feature values detected in the active dataset.'
                  : 'Imputation disabled — rows containing missing fields were excluded.'}{' '}
                Outliers affected: {audit.outliersAffected} (Price IQR cap:{' '}
                {formatCurrency(audit.outlierBounds.priceUpper)}).
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Visual EDA: Price Distribution + Correlation Matrix */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-5">
          <div className="mb-4 border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">Sale Price Distribution</h2>
            <p className="text-xs text-slate-500">
              Frequency distribution across {cleanedData.length.toLocaleString()} cleaned listings
            </p>
          </div>
          <PriceDistributionChart bins={eda.priceHistogram} />
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6 xl:col-span-7">
          <div className="mb-4 border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">
              Pearson Correlation Matrix
            </h2>
            <p className="text-xs text-slate-500">
              Pairwise linear correlation across sale price and primary property attributes
            </p>
          </div>
          <CorrelationHeatmap correlation={eda.correlationMatrix} />
        </div>
      </section>

      {/* Descriptive Summary Statistics Table */}
      <section className="rounded-lg border border-slate-200 bg-white p-6">
        <div className="mb-4 border-b border-slate-100 pb-3">
          <h2 className="text-base font-semibold text-slate-900">
            Descriptive Statistics (Cleaned Feature Set)
          </h2>
          <p className="text-xs text-slate-500">
            Univariate spread, central tendency, and skewness across all numerical features
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Feature</th>
                <th className="py-2 text-right font-medium">Mean</th>
                <th className="py-2 text-right font-medium">Median</th>
                <th className="py-2 text-right font-medium">Std. Dev</th>
                <th className="py-2 text-right font-medium">Min</th>
                <th className="py-2 text-right font-medium">Max</th>
                <th className="py-2 text-right font-medium">Skewness</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {eda.numericStats.map((st) => {
                const isPrice = st.key === 'price';
                const fmt = (v: number) =>
                  isPrice ? formatCurrency(v) : formatNumber(v, Number.isInteger(v) ? 0 : 1);
                return (
                  <tr key={st.key} className="hover:bg-slate-50">
                    <td className="py-2 font-medium text-slate-900">{st.label}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700">{fmt(st.mean)}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700">{fmt(st.median)}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600">{fmt(st.std)}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600">{fmt(st.min)}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600">{fmt(st.max)}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                      {st.skewness.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Property Records Explorer */}
      <section className="rounded-lg border border-slate-200 bg-white p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Cleaned Property Records</h2>
            <p className="text-xs text-slate-500">
              Showing {filteredRows.length.toLocaleString()} matching listings
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setPage(1);
                }}
                placeholder="Filter by ID, tier, year..."
                aria-label="Filter property listings"
                className="rounded-md border border-slate-200 bg-white py-1.5 pl-8 pr-3 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>
            <select
              value={tierFilter}
              onChange={(e) => {
                setTierFilter(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by neighborhood tier"
              className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
            >
              <option value="ALL">All Tiers</option>
              <option value="Prime">Prime</option>
              <option value="Established">Established</option>
              <option value="Suburban">Suburban</option>
              <option value="Emerging">Emerging</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Listing ID</th>
                <th className="py-2 font-medium">Tier</th>
                <th className="py-2 text-right font-medium">Area (sqft)</th>
                <th className="py-2 text-right font-medium">Beds</th>
                <th className="py-2 text-right font-medium">Baths</th>
                <th className="py-2 text-right font-medium">Year</th>
                <th className="py-2 text-right font-medium">Cond.</th>
                <th className="py-2 text-right font-medium">Dist (mi)</th>
                <th className="py-2 text-right font-medium">Sale Price</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {pagedRows.map((row) => (
                <tr key={row.id} className="hover:bg-slate-50">
                  <td className="py-2 font-mono text-slate-800">{row.id}</td>
                  <td className="py-2 text-slate-700">{row.neighborhood_tier}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                    {row.area_sqft.toLocaleString()}
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-700">{row.bedrooms}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-700">{row.bathrooms}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-600">{row.year_built}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                    {row.condition_score}/5
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                    {row.distance_to_center_mi.toFixed(1)}
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {formatCurrency(row.price)}
                  </td>
                </tr>
              ))}
              {pagedRows.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-xs text-slate-500">
                    No properties match the active filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-500">
          <span className="font-mono tabular-nums">
            Page {safePage} of {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded border border-slate-200 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded border border-slate-200 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
