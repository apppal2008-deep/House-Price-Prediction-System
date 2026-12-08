import React, { useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, Save, Trash2, Upload } from 'lucide-react';
import { buildDeploymentKitFiles } from '../../ml/pythonKit';
import type { TrainedModelArtifact } from '../../ml/types';
import { downloadTextFile, formatCurrency } from '../../utils/formatters';

export interface SavedModelSummary {
  id: string;
  name: string;
  createdAt: string;
  datasetName: string;
  metrics: {
    r2: number;
    adjustedR2: number;
    rmse: number;
    mae: number;
    mape: number;
    cvR2Mean: number;
  };
  featureCount: number;
}

interface DeploymentViewProps {
  activeModel: TrainedModelArtifact;
  savedModels: SavedModelSummary[];
  onSaveSnapshot: (name: string) => Promise<void>;
  onLoadSnapshot: (id: string) => Promise<void>;
  onDeleteSnapshot: (id: string) => Promise<void>;
  onImportModelJson: (jsonText: string) => void;
  importError: string | null;
}

export const DeploymentView: React.FC<DeploymentViewProps> = ({
  activeModel,
  savedModels,
  onSaveSnapshot,
  onLoadSnapshot,
  onDeleteSnapshot,
  onImportModelJson,
  importError,
}) => {
  const [nameInput, setNameInput] = useState('');
  const [saving, setSaving] = useState(false);
  const [selectedFileIdx, setSelectedFileIdx] = useState(0);
  const [copiedFilename, setCopiedFilename] = useState<string | null>(null);
  const jsonInputRef = useRef<HTMLInputElement>(null);

  const kitFiles = useMemo(() => buildDeploymentKitFiles(activeModel), [activeModel]);
  const activeKitFile = kitFiles[selectedFileIdx] ?? kitFiles[0];

  const handleSaveSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName =
      nameInput.trim() || `Linear Model (${(activeModel.metrics.r2 * 100).toFixed(1)}% R²)`;
    setSaving(true);
    try {
      await onSaveSnapshot(cleanName);
      setNameInput('');
    } finally {
      setSaving(false);
    }
  };

  const handleExportActiveModelJson = () => {
    downloadTextFile(
      `${activeModel.id}.json`,
      JSON.stringify(activeModel, null, 2),
      'application/json'
    );
  };

  const handleJsonUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onImportModelJson(reader.result);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleCopyCode = async () => {
    await navigator.clipboard.writeText(activeKitFile.content);
    setCopiedFilename(activeKitFile.filename);
    setTimeout(() => setCopiedFilename(null), 2500);
  };

  return (
    <div className="space-y-6">
      {/* Model Registry & Serialization */}
      <section className="rounded-lg border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <p className="text-xs font-medium text-slate-500">
              Model Serialization &amp; Registry · Saved on Disk (`saved_models/`)
            </p>
            <h1 className="mt-1 text-xl font-bold text-slate-900">
              Save, Load &amp; Export Trained Models
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={jsonInputRef}
              type="file"
              accept=".json,application/json"
              onChange={handleJsonUpload}
              className="hidden"
              aria-label="Import saved model JSON"
            />
            <button
              type="button"
              onClick={() => jsonInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Load Model JSON</span>
            </button>
            <button
              type="button"
              onClick={handleExportActiveModelJson}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Download Model Artifact (.json)</span>
            </button>
          </div>
        </div>

        {importError && (
          <div className="mt-4 rounded-md border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-800">
            {importError}
          </div>
        )}

        <form onSubmit={handleSaveSubmit} className="mt-4 flex flex-wrap items-center gap-3">
          <input
            type="text"
            value={nameInput}
            onChange={(e) => setNameInput(e.target.value)}
            placeholder="Name this trained model snapshot..."
            aria-label="Snapshot name"
            className="flex-1 min-w-[240px] rounded-md border border-slate-200 px-3 py-2 text-xs text-slate-900 focus:border-[#0F4C81] focus:outline-none"
          />
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#0B0D10] px-4 py-2 text-xs font-semibold text-[#FACC15] hover:bg-zinc-800 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Save className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{saving ? 'Saving...' : 'Save Current Model'}</span>
          </button>
        </form>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Snapshot Name</th>
                <th className="py-2 font-medium">Saved At</th>
                <th className="py-2 text-right font-medium">Features</th>
                <th className="py-2 text-right font-medium">Test R²</th>
                <th className="py-2 text-right font-medium">RMSE</th>
                <th className="py-2 text-right font-medium">MAE</th>
                <th className="py-2 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {savedModels.map((item) => {
                const isActive = item.id === activeModel.id;
                return (
                  <tr key={item.id} className="hover:bg-[#E0F2FE]/40">
                    <td className="py-2.5 font-medium text-slate-900">
                      {item.name}
                      {isActive && (
                        <span className="ml-2 text-[11px] font-semibold text-[#0B0D10]">
                          (Active)
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 font-mono text-[11px] text-slate-500">
                      {new Date(item.createdAt).toLocaleString()}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                      {item.featureCount}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums font-medium text-slate-900">
                      {item.metrics.r2.toFixed(3)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                      {formatCurrency(item.metrics.rmse)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-slate-700">
                      {formatCurrency(item.metrics.mae)}
                    </td>
                    <td className="py-2.5 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onLoadSnapshot(item.id)}
                          disabled={isActive}
                          className="rounded border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-[#E0F2FE] disabled:opacity-40"
                        >
                          {isActive ? 'Loaded' : 'Load'}
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteSnapshot(item.id)}
                          aria-label={`Delete ${item.name}`}
                          className="rounded border border-slate-200 p-1 text-slate-500 hover:border-red-200 hover:bg-red-50 hover:text-red-700"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
              {savedModels.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-xs text-slate-500">
                    No saved model snapshots yet. Click &ldquo;Save Current Model&rdquo; above to persist a versioned artifact.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Python / Scikit-learn / Streamlit / Google Colab / GitHub Kit */}
      <section className="rounded-lg border border-slate-900/15 bg-white/95 p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <p className="text-xs font-medium text-slate-500">
              Python · Pandas · NumPy · Scikit-learn · Streamlit · Google Colab · GitHub
            </p>
            <h2 className="mt-1 text-lg font-bold text-slate-900">
              Portable Python &amp; Streamlit Deployment Kit
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              Generated directly from your active model configuration ({activeModel.config.selectedFeatures.length} features,{' '}
              {Math.round((1 - activeModel.config.testSplitRatio) * 100)}/{Math.round(activeModel.config.testSplitRatio * 100)} split).
              Download any file for Google Colab, Streamlit Community Cloud, or GitHub.
            </p>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-1.5 border-b border-slate-200 pb-3">
          {kitFiles.map((file, idx) => (
            <button
              key={file.filename}
              type="button"
              onClick={() => setSelectedFileIdx(idx)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                selectedFileIdx === idx
                  ? 'bg-[#0B0D10] text-[#FACC15]'
                  : 'bg-[#E0F2FE] text-[#0B0D10] hover:bg-[#BAE6FD]'
              }`}
            >
              {file.filename}
            </button>
          ))}
        </div>

        <div className="mt-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold text-slate-900">{activeKitFile.title}</div>
              <div className="text-xs text-slate-500">{activeKitFile.description}</div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopyCode}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
              >
                {copiedFilename === activeKitFile.filename ? (
                  <Check className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>{copiedFilename === activeKitFile.filename ? 'Copied' : 'Copy Code'}</span>
              </button>
              <button
                type="button"
                onClick={() => downloadTextFile(activeKitFile.filename, activeKitFile.content)}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Download {activeKitFile.filename}</span>
              </button>
            </div>
          </div>

          <pre className="max-h-[420px] overflow-auto rounded-lg border border-slate-200 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-100">
            <code>{activeKitFile.content}</code>
          </pre>
        </div>
      </section>
    </div>
  );
};
