import React, { useMemo, useState } from 'react';
import { NEIGHBORHOOD_TIERS } from '../../ml/dataset';
import { predictSingleProperty } from '../../ml/linearRegression';
import type { NeighborhoodTier, PropertyInput, TrainedModelArtifact } from '../../ml/types';
import { formatCurrency } from '../../utils/formatters';
import { ContributionWaterfallChart } from '../charts/DistributionAndFoldCharts';

interface PredictorViewProps {
  model: TrainedModelArtifact;
  savedModels: { id: string; name: string; r2: number }[];
  onLoadSavedModel: (id: string) => void;
  onSaveSnapshot: (name: string) => Promise<void>;
}

const PRESETS: { label: string; input: PropertyInput }[] = [
  {
    label: 'Starter Cottage',
    input: {
      area_sqft: 1350,
      bedrooms: 2,
      bathrooms: 1.5,
      stories: 1,
      lot_size_sqft: 4200,
      year_built: 1984,
      garage_spaces: 1,
      condition_score: 3,
      neighborhood_tier: 'Emerging',
      has_pool: 0,
      distance_to_center_mi: 11.5,
    },
  },
  {
    label: 'Suburban Family Home',
    input: {
      area_sqft: 2350,
      bedrooms: 4,
      bathrooms: 2.5,
      stories: 2,
      lot_size_sqft: 7400,
      year_built: 2009,
      garage_spaces: 2,
      condition_score: 4,
      neighborhood_tier: 'Established',
      has_pool: 0,
      distance_to_center_mi: 6.0,
    },
  },
  {
    label: 'Prime Executive Estate',
    input: {
      area_sqft: 3900,
      bedrooms: 5,
      bathrooms: 4.0,
      stories: 2,
      lot_size_sqft: 12500,
      year_built: 2020,
      garage_spaces: 3,
      condition_score: 5,
      neighborhood_tier: 'Prime',
      has_pool: 1,
      distance_to_center_mi: 2.5,
    },
  },
];

export const PredictorView: React.FC<PredictorViewProps> = ({
  model,
  savedModels,
  onLoadSavedModel,
  onSaveSnapshot,
}) => {
  const [input, setInput] = useState<PropertyInput>(PRESETS[1].input);
  const [activePreset, setActivePreset] = useState<string | null>(PRESETS[1].label);
  const [snapshotName, setSnapshotName] = useState('');
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const prediction = useMemo(() => predictSingleProperty(model, input), [model, input]);

  const updateInput = (patch: Partial<PropertyInput>) => {
    setActivePreset(null);
    setInput((prev) => ({ ...prev, ...patch }));
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    const label = snapshotName.trim() || `Valuation Model (${(model.metrics.r2 * 100).toFixed(1)}% R²)`;
    setSaving(true);
    try {
      await onSaveSnapshot(label);
      setSnapshotName('');
      setSaveMessage(`Saved "${label}" to model registry.`);
      setTimeout(() => setSaveMessage(null), 4000);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Bar: Active Model Info + Presets */}
      <section className="rounded-lg border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-xs font-medium text-slate-500">
              Active Model: {model.name} · Test R² {model.metrics.r2.toFixed(3)} · RMSE{' '}
              {formatCurrency(model.metrics.rmse)}
            </p>
            <h1 className="mt-1 text-xl font-bold text-slate-900">
              Interactive Property Price Predictor
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {savedModels.length > 0 && (
              <select
                aria-label="Load saved model snapshot"
                value={model.id}
                onChange={(e) => onLoadSavedModel(e.target.value)}
                className="rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 focus:border-[#0F4C81] focus:outline-none"
              >
                <option value={model.id}>Active: {model.name}</option>
                {savedModels
                  .filter((m) => m.id !== model.id)
                  .map((m) => (
                    <option key={m.id} value={m.id}>
                      Load: {m.name} (R² {m.r2.toFixed(3)})
                    </option>
                  ))}
              </select>
            )}

            <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
              {PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => {
                    setInput(preset.input);
                    setActivePreset(preset.label);
                  }}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    activePreset === preset.label
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Main Split: Property Feature Controls (Left) + Live Valuation Output (Right) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Property Feature Controls */}
        <section className="rounded-lg border border-slate-200 bg-white p-6 lg:col-span-6 space-y-5">
          <h2 className="border-b border-slate-100 pb-3 text-base font-semibold text-slate-900">
            Property Feature Inputs
          </h2>

          {/* Living Area */}
          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="pred-area" className="font-medium text-slate-700">
                Finished Living Area
              </label>
              <span className="font-mono tabular-nums font-semibold text-[#0F4C81]">
                {input.area_sqft.toLocaleString()} sqft
              </span>
            </div>
            <input
              id="pred-area"
              type="range"
              min={700}
              max={6000}
              step={50}
              value={input.area_sqft}
              onChange={(e) => updateInput({ area_sqft: Number(e.target.value) })}
              className="vm-slider mt-2 w-full"
            />
          </div>

          {/* Neighborhood Tier & Condition */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="pred-tier" className="block text-xs font-medium text-slate-700">
                Neighborhood Tier
              </label>
              <select
                id="pred-tier"
                value={input.neighborhood_tier}
                onChange={(e) =>
                  updateInput({ neighborhood_tier: e.target.value as NeighborhoodTier })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              >
                {NEIGHBORHOOD_TIERS.map((tier) => (
                  <option key={tier} value={tier}>
                    {tier}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="pred-condition" className="font-medium text-slate-700">
                  Condition Score
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {input.condition_score} / 5
                </span>
              </div>
              <input
                id="pred-condition"
                type="range"
                min={1}
                max={5}
                step={1}
                value={input.condition_score}
                onChange={(e) => updateInput({ condition_score: Number(e.target.value) })}
                className="vm-slider mt-3 w-full"
              />
            </div>
          </div>

          {/* Beds / Baths / Stories */}
          <div className="grid grid-cols-3 gap-3">
            <div>
              <label htmlFor="pred-beds" className="block text-xs font-medium text-slate-700">
                Bedrooms
              </label>
              <input
                id="pred-beds"
                type="number"
                min={1}
                max={7}
                value={input.bedrooms}
                onChange={(e) =>
                  updateInput({ bedrooms: Math.max(1, Number(e.target.value)) })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="pred-baths" className="block text-xs font-medium text-slate-700">
                Bathrooms
              </label>
              <input
                id="pred-baths"
                type="number"
                min={1}
                max={6}
                step={0.5}
                value={input.bathrooms}
                onChange={(e) =>
                  updateInput({ bathrooms: Math.max(1, Number(e.target.value)) })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="pred-stories" className="block text-xs font-medium text-slate-700">
                Stories
              </label>
              <input
                id="pred-stories"
                type="number"
                min={1}
                max={3}
                value={input.stories}
                onChange={(e) =>
                  updateInput({ stories: Math.min(3, Math.max(1, Number(e.target.value))) })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>
          </div>

          {/* Lot Size / Year Built / Garage */}
          <div className="grid grid-cols-3 gap-3">
            <div>
              <label htmlFor="pred-lot" className="block text-xs font-medium text-slate-700">
                Lot Size (sqft)
              </label>
              <input
                id="pred-lot"
                type="number"
                min={1500}
                max={35000}
                step={250}
                value={input.lot_size_sqft}
                onChange={(e) =>
                  updateInput({ lot_size_sqft: Math.max(1000, Number(e.target.value)) })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="pred-year" className="block text-xs font-medium text-slate-700">
                Year Built
              </label>
              <input
                id="pred-year"
                type="number"
                min={1925}
                max={2026}
                value={input.year_built}
                onChange={(e) =>
                  updateInput({
                    year_built: Math.min(2026, Math.max(1920, Number(e.target.value))),
                  })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="pred-garage" className="block text-xs font-medium text-slate-700">
                Garage Bays
              </label>
              <input
                id="pred-garage"
                type="number"
                min={0}
                max={4}
                value={input.garage_spaces}
                onChange={(e) =>
                  updateInput({ garage_spaces: Math.max(0, Number(e.target.value)) })
                }
                className="mt-1.5 w-full rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-[#0F4C81] focus:outline-none"
              />
            </div>
          </div>

          {/* Distance to CBD + Pool */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 items-center pt-1">
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="pred-dist" className="font-medium text-slate-700">
                  Distance to City Center
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {input.distance_to_center_mi.toFixed(1)} mi
                </span>
              </div>
              <input
                id="pred-dist"
                type="range"
                min={0.5}
                max={22}
                step={0.5}
                value={input.distance_to_center_mi}
                onChange={(e) =>
                  updateInput({ distance_to_center_mi: Number(e.target.value) })
                }
                className="vm-slider mt-2 w-full"
              />
            </div>

            <label className="flex items-center justify-between rounded-md bg-slate-50 px-3.5 py-2.5 text-xs cursor-pointer hover:bg-slate-100/80">
              <span className="font-medium text-slate-700">In-Ground Swimming Pool</span>
              <input
                type="checkbox"
                checked={input.has_pool === 1}
                onChange={(e) => updateInput({ has_pool: e.target.checked ? 1 : 0 })}
                className="h-4 w-4 accent-[#0F4C81]"
              />
            </label>
          </div>
        </section>

        {/* Right: Valuation Output + Factor Bridge + Quick Save */}
        <div className="space-y-6 lg:col-span-6">
          <section className="rounded-lg border border-zinc-800 bg-[#0B0D10] p-6 text-white">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-zinc-800 pb-4">
              <div>
                <div className="text-xs font-medium text-[#BAE6FD]">
                  Estimated Fair Market Sale Price
                </div>
                <div
                  data-testid="predicted-price-output"
                  className="mt-1 font-mono text-4xl font-bold tracking-tight tabular-nums text-[#FACC15]"
                >
                  {formatCurrency(prediction.predictedPrice)}
                </div>
              </div>
              <div className="text-right">
                <div className="text-xs text-slate-400">Implied Price / sqft</div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#BAE6FD]">
                  ${Math.round(prediction.pricePerSqft)} / sqft
                </div>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-4 text-xs">
              <div>
                <div className="text-slate-400">95% Prediction Interval</div>
                <div className="mt-0.5 font-mono font-semibold tabular-nums text-white">
                  {formatCurrency(prediction.lowerBound95)} – {formatCurrency(prediction.upperBound95)}
                </div>
              </div>
              <div>
                <div className="text-slate-400">Model Error Tolerance (±1.96σ)</div>
                <div className="mt-0.5 font-mono font-semibold tabular-nums text-[#BAE6FD]">
                  ±{formatCurrency(1.96 * model.residualStdError)}
                </div>
              </div>
            </div>
          </section>

          <section className="rounded-lg border border-slate-900/15 bg-white/95 p-6">
            <div className="mb-4 border-b border-slate-100 pb-3">
              <h2 className="text-base font-semibold text-slate-900">
                Valuation Factor Attribution
              </h2>
              <p className="text-xs text-slate-500">
                How each property attribute shifts valuation relative to the market baseline
              </p>
            </div>
            <ContributionWaterfallChart
              baseValue={prediction.baseValue}
              predictedPrice={prediction.predictedPrice}
              contributions={prediction.contributions}
            />
          </section>

          {/* Save Model Snapshot Form */}
          <section className="rounded-lg border border-slate-900/15 bg-[#FEFCE8] p-5">
            <form onSubmit={handleSave} className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={snapshotName}
                onChange={(e) => setSnapshotName(e.target.value)}
                placeholder="Snapshot name (e.g. Q4 Baseline OLS)"
                aria-label="Model snapshot name"
                className="flex-1 min-w-[200px] rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-[#0B0D10] focus:outline-none"
              />
              <button
                type="submit"
                disabled={saving}
                className="rounded-md bg-[#0B0D10] px-4 py-2 text-xs font-semibold text-[#FACC15] hover:bg-zinc-800 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                {saving ? 'Saving...' : 'Save Model Snapshot'}
              </button>
            </form>
            {saveMessage && (
              <p className="mt-2 text-xs font-medium text-emerald-700">{saveMessage}</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
