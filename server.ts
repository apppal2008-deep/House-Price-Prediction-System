import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const MODELS_DIR = path.resolve(__dirname, 'saved_models');

if (!fs.existsSync(MODELS_DIR)) {
  fs.mkdirSync(MODELS_DIR, { recursive: true });
}

interface StoredModelSummary {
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

function safeModelId(id: string): string {
  return id.replace(/[^a-zA-Z0-9_-]/g, '');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  // Health check
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, timestamp: new Date().toISOString() });
  });

  // List saved model snapshots
  app.get('/api/models', (_req, res) => {
    try {
      const files = fs.readdirSync(MODELS_DIR).filter((f) => f.endsWith('.json'));
      const summaries: StoredModelSummary[] = [];

      for (const file of files) {
        try {
          const raw = fs.readFileSync(path.join(MODELS_DIR, file), 'utf-8');
          const parsed = JSON.parse(raw);
          summaries.push({
            id: parsed.id,
            name: parsed.name,
            createdAt: parsed.createdAt,
            datasetName: parsed.datasetName,
            metrics: {
              r2: parsed.metrics?.r2 ?? 0,
              adjustedR2: parsed.metrics?.adjustedR2 ?? 0,
              rmse: parsed.metrics?.rmse ?? 0,
              mae: parsed.metrics?.mae ?? 0,
              mape: parsed.metrics?.mape ?? 0,
              cvR2Mean: parsed.metrics?.cvR2Mean ?? 0,
            },
            featureCount: parsed.config?.selectedFeatures?.length ?? 0,
          });
        } catch {
          // Ignore malformed files
        }
      }

      summaries.sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());
      res.json({ models: summaries });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Load full saved model artifact
  app.get('/api/models/:id', (req, res) => {
    try {
      const id = safeModelId(req.params.id);
      const filePath = path.join(MODELS_DIR, `${id}.json`);
      if (!fs.existsSync(filePath)) {
        res.status(404).json({ error: 'Model snapshot not found.' });
        return;
      }
      const raw = fs.readFileSync(filePath, 'utf-8');
      res.json({ model: JSON.parse(raw) });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Save a trained model artifact to disk
  app.post('/api/models', (req, res) => {
    try {
      const model = req.body?.model;
      if (!model || typeof model !== 'object' || !model.id || !model.coefficients) {
        res.status(400).json({ error: 'Invalid model payload.' });
        return;
      }
      const id = safeModelId(String(model.id));
      if (!id) {
        res.status(400).json({ error: 'Invalid model ID.' });
        return;
      }
      const payload = { ...model, id };
      fs.writeFileSync(path.join(MODELS_DIR, `${id}.json`), JSON.stringify(payload, null, 2), 'utf-8');
      res.status(201).json({ saved: true, id });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Delete a saved model artifact
  app.delete('/api/models/:id', (req, res) => {
    try {
      const id = safeModelId(req.params.id);
      const filePath = path.join(MODELS_DIR, `${id}.json`);
      if (fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
      }
      res.json({ deleted: true, id });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ValuMetrics server running on http://localhost:${PORT}`);
  });
}

startServer();
