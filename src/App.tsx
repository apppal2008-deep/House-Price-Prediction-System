import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  Calculator,
  Database,
  FileCode2,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {
  DEFAULT_SELECTED_FEATURES,
  generateHousingDataset,
  parseHousingCsv,
} from './ml/dataset';
import { computeEdaSummary, trainAndEvaluateLinearModel } from './ml/linearRegression';
import type {
  CleaningConfig,
  ModelTrainingConfig,
  RawHousingRecord,
  TrainedModelArtifact,
} from './ml/types';
import { formatCurrency } from './utils/formatters';
import { DiagnosticsView } from './components/views/DiagnosticsView';
import { DeploymentView, type SavedModelSummary } from './components/views/DeploymentView';
import { EdaView } from './components/views/EdaView';
import { OverviewView } from './components/views/OverviewView';
import { PredictorView } from './components/views/PredictorView';

type NavTab = 'overview' | 'eda' | 'diagnostics' | 'predictor' | 'deploy';

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Executive Overview', icon: BarChart3 },
  { id: 'eda', label: 'Data Cleaning & EDA', icon: Database },
  { id: 'diagnostics', label: 'Model & Diagnostics', icon: SlidersHorizontal },
  { id: 'predictor', label: 'Price Predictor', icon: Calculator },
  { id: 'deploy', label: 'Deployment & Python Kit', icon: FileCode2 },
];

const INITIAL_CONFIG: ModelTrainingConfig = {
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

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasetName, setDatasetName] = useState('Metro Residential Housing (560 MLS Listings)');
  const [rawDataset, setRawDataset] = useState<RawHousingRecord[]>(() =>
    generateHousingDataset(548, 42)
  );
  const [config, setConfig] = useState<ModelTrainingConfig>(INITIAL_CONFIG);
  const [loadedModelOverride, setLoadedModelOverride] = useState<TrainedModelArtifact | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [savedModels, setSavedModels] = useState<SavedModelSummary[]>([]);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const { artifact: computedModel, cleanedData } = useMemo(
    () => trainAndEvaluateLinearModel(rawDataset, config, datasetName),
    [rawDataset, config, datasetName]
  );

  const activeModel = loadedModelOverride ?? computedModel;
  const edaSummary = useMemo(() => computeEdaSummary(cleanedData), [cleanedData]);

  const fetchSavedModels = useCallback(async () => {
    try {
      const res = await fetch('/api/models');
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.models)) {
        setSavedModels(data.models);
      }
    } catch {
      // Offline / local fallback handled silently
    }
  }, []);

  useEffect(() => {
    fetchSavedModels();
  }, [fetchSavedModels]);

  // Ensure a baseline model exists in registry on first launch if empty
  useEffect(() => {
    let cancelled = false;
    const ensureBaseline = async () => {
      try {
        const res = await fetch('/api/models');
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled && Array.isArray(data.models) && data.models.length === 0) {
          const baseline: TrainedModelArtifact = {
            ...computedModel,
            id: 'baseline-ols-v1',
            name: 'Baseline OLS Regression (All 11 Features)',
          };
          await fetch('/api/models', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model: baseline }),
          });
          if (!cancelled) {
            fetchSavedModels();
          }
        }
      } catch {
        // Ignore
      }
    };
    ensureBaseline();
    return () => {
      cancelled = true;
    };
  }, [computedModel, fetchSavedModels]);

  const showNotice = (msg: string) => {
    setStatusNotice(msg);
    setTimeout(() => setStatusNotice(null), 3500);
  };

  const handleUpdateCleaning = (nextCleaning: CleaningConfig) => {
    setLoadedModelOverride(null);
    setConfig((prev) => ({ ...prev, cleaning: nextCleaning }));
  };

  const handleRetrain = (nextConfig: ModelTrainingConfig) => {
    setLoadedModelOverride(null);
    setConfig(nextConfig);
    showNotice('Model retrained on updated specification.');
  };

  const handleUploadCsv = (csvText: string, filename: string) => {
    try {
      const parsed = parseHousingCsv(csvText);
      setUploadError(null);
      setLoadedModelOverride(null);
      setRawDataset(parsed);
      setDatasetName(`${filename} (${parsed.length} rows)`);
      showNotice(`Loaded ${parsed.length} records from ${filename}.`);
    } catch (err) {
      setUploadError((err as Error).message);
    }
  };

  const handleResetDataset = () => {
    setUploadError(null);
    setLoadedModelOverride(null);
    setRawDataset(generateHousingDataset(548, 42));
    setDatasetName('Metro Residential Housing (560 MLS Listings)');
    setConfig(INITIAL_CONFIG);
    showNotice('Reset to default housing dataset.');
  };

  const handleSaveSnapshot = async (name: string) => {
    const id = `model-${Date.now()}`;
    const snapshot: TrainedModelArtifact = {
      ...activeModel,
      id,
      name,
      createdAt: new Date().toISOString(),
    };

    try {
      const res = await fetch('/api/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: snapshot }),
      });
      if (res.ok) {
        setLoadedModelOverride(snapshot);
        await fetchSavedModels();
        showNotice(`Saved "${name}".`);
        return;
      }
    } catch {
      // Fallback to in-memory/localStorage if server unavailable
    }
    setLoadedModelOverride(snapshot);
    setSavedModels((prev) => [
      {
        id: snapshot.id,
        name: snapshot.name,
        createdAt: snapshot.createdAt,
        datasetName: snapshot.datasetName,
        metrics: {
          r2: snapshot.metrics.r2,
          adjustedR2: snapshot.metrics.adjustedR2,
          rmse: snapshot.metrics.rmse,
          mae: snapshot.metrics.mae,
          mape: snapshot.metrics.mape,
          cvR2Mean: snapshot.metrics.cvR2Mean,
        },
        featureCount: snapshot.config.selectedFeatures.length,
      },
      ...prev,
    ]);
  };

  const handleLoadSnapshot = async (id: string) => {
    try {
      const res = await fetch(`/api/models/${encodeURIComponent(id)}`);
      if (!res.ok) return;
      const data = await res.json();
      if (data.model) {
        setLoadedModelOverride(data.model);
        setConfig(data.model.config);
        showNotice(`Loaded model "${data.model.name}".`);
      }
    } catch {
      // Ignore
    }
  };

  const handleDeleteSnapshot = async (id: string) => {
    try {
      await fetch(`/api/models/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (loadedModelOverride?.id === id) {
        setLoadedModelOverride(null);
      }
      await fetchSavedModels();
      showNotice('Deleted saved model snapshot.');
    } catch {
      // Ignore
    }
  };

  const handleImportModelJson = (jsonText: string) => {
    try {
      const parsed = JSON.parse(jsonText) as TrainedModelArtifact;
      if (!parsed.coefficients || !parsed.metrics || !parsed.config) {
        throw new Error('JSON file does not match ValuMetrics model artifact schema.');
      }
      setImportError(null);
      setLoadedModelOverride(parsed);
      setConfig(parsed.config);
      showNotice(`Loaded model "${parsed.name}" from JSON.`);
    } catch (err) {
      setImportError((err as Error).message);
    }
  };

  const activeNavMeta = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#BAE6FD] via-[#E0F2FE] to-[#FEF08A] text-[#0B0D10] flex flex-col lg:flex-row">
      {/* Desktop Sidebar (240px fixed) */}
      <aside className="hidden lg:flex lg:w-60 lg:shrink-0 lg:flex-col lg:border-r lg:border-zinc-800 lg:bg-[#0B0D10] lg:text-slate-100">
        <div className="flex h-16 items-center border-b border-zinc-800 px-6">
          <span className="font-display text-lg font-bold tracking-tight text-white whitespace-nowrap">
            ValuMetrics
          </span>
        </div>

        <nav aria-label="Primary workspace navigation" className="flex-1 space-y-3 px-3 py-6">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center gap-3 rounded-md px-3.5 py-3 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[#1A1E26] text-[#FACC15] font-semibold'
                    : 'text-slate-300 hover:bg-zinc-900 hover:text-[#BAE6FD]'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-zinc-800 p-4 text-xs">
          <div className="font-medium text-[#BAE6FD]">Active Model Summary</div>
          <div className="mt-2 space-y-1 font-mono tabular-nums text-[11px] text-slate-400">
            <div className="flex justify-between">
              <span>Test R²</span>
              <span className="font-semibold text-[#FACC15]">{activeModel.metrics.r2.toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span>Test RMSE</span>
              <span className="font-semibold text-white">
                {formatCurrency(activeModel.metrics.rmse)}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Records</span>
              <span className="font-semibold text-[#BAE6FD]">{cleanedData.length}</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Mobile Header + Drawer */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-zinc-800 bg-[#0B0D10] px-4 text-white sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Toggle navigation menu"
              aria-expanded={mobileMenuOpen}
              className="rounded-md border border-zinc-700 p-2 text-slate-200 hover:bg-zinc-800 lg:hidden"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-400 min-w-0">
              <span className="font-display font-bold text-white lg:hidden whitespace-nowrap">
                ValuMetrics
              </span>
              <span className="hidden sm:inline text-zinc-600 lg:hidden" aria-hidden="true">
                /
              </span>
              <span className="hidden sm:inline text-[#BAE6FD] whitespace-nowrap">
                Housing Regression
              </span>
              <span className="hidden sm:inline text-zinc-600" aria-hidden="true">
                /
              </span>
              <span className="hidden sm:inline truncate font-semibold text-white">
                {activeNavMeta.label}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {statusNotice && (
              <span className="hidden md:inline text-xs font-medium text-[#FACC15]">
                {statusNotice}
              </span>
            )}
            <button
              type="button"
              onClick={() => setActiveTab(activeTab === 'predictor' ? 'deploy' : 'predictor')}
              className="rounded-md bg-[#FACC15] px-3.5 py-2 text-xs font-semibold text-[#0B0D10] hover:bg-[#EAB308] whitespace-nowrap shrink-0"
            >
              {activeTab === 'predictor' ? 'Save & Deploy' : 'Predict Price'}
            </button>
          </div>
        </header>

        {mobileMenuOpen && (
          <nav
            aria-label="Mobile workspace navigation"
            className="border-b border-zinc-800 bg-[#0B0D10] px-4 py-4 lg:hidden"
          >
            <div className="grid grid-cols-1 gap-2.5">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`flex items-center gap-3 rounded-md px-3.5 py-2.5 text-left text-xs font-medium ${
                      active
                        ? 'bg-[#1A1E26] text-[#FACC15] font-semibold'
                        : 'text-slate-300 hover:bg-zinc-900 hover:text-[#BAE6FD]'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          </nav>
        )}

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1400px] w-full mx-auto">
          {activeTab === 'overview' && (
            <OverviewView
              model={activeModel}
              eda={edaSummary}
              cleanedData={cleanedData}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === 'eda' && (
            <EdaView
              datasetName={datasetName}
              cleaningConfig={config.cleaning}
              audit={activeModel.cleaningAudit}
              eda={edaSummary}
              cleanedData={cleanedData}
              onUpdateCleaning={handleUpdateCleaning}
              onUploadCsv={handleUploadCsv}
              onResetDataset={handleResetDataset}
              uploadError={uploadError}
            />
          )}

          {activeTab === 'diagnostics' && (
            <DiagnosticsView
              model={activeModel}
              config={config}
              onRetrain={handleRetrain}
            />
          )}

          {activeTab === 'predictor' && (
            <PredictorView
              model={activeModel}
              savedModels={savedModels.map((m) => ({
                id: m.id,
                name: m.name,
                r2: m.metrics.r2,
              }))}
              onLoadSavedModel={handleLoadSnapshot}
              onSaveSnapshot={handleSaveSnapshot}
            />
          )}

          {activeTab === 'deploy' && (
            <DeploymentView
              activeModel={activeModel}
              savedModels={savedModels}
              onSaveSnapshot={handleSaveSnapshot}
              onLoadSnapshot={handleLoadSnapshot}
              onDeleteSnapshot={handleDeleteSnapshot}
              onImportModelJson={handleImportModelJson}
              importError={importError}
            />
          )}
        </main>
      </div>
    </div>
  );
}
