import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocket, WebSocketServer } from 'ws';
import { createServer as createViteServer } from 'vite';
import {
  extractBearerToken,
  hashPassword,
  issueSessionToken,
  issueStreamKey,
  requireAuth,
  resolveUserFromToken,
  revokeSessionToken,
  verifyPassword,
  verifyStreamKey,
  type AuthenticatedRequest,
} from './server/auth.ts';
import { parseOnnxBinary } from './server/onnxParser.ts';
import { parsePyTorchBinary } from './server/ptParser.ts';
import { rustfsService } from './server/rustfs.ts';
import { store } from './server/store.ts';
import { workerManager } from './server/workerManager.ts';
import type { LocalModelCandidate, ModelEdge, ModelLayerNode } from './src/types/studio.ts';
import { validatePipelineGraph } from './src/utils/graphValidation.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env['PORT'] || 3000);
const DATA_DIR = path.resolve(__dirname, 'data');
const MODELS_DIR = path.resolve(DATA_DIR, 'models');
const PROFILES_DIR = path.resolve(DATA_DIR, 'profiles');

fs.mkdirSync(MODELS_DIR, { recursive: true });
fs.mkdirSync(PROFILES_DIR, { recursive: true });

function safeResolveIn(baseDir: string, filename: string): string {
  const cleanName = path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_');
  const resolved = path.resolve(baseDir, cleanName);
  if (!resolved.startsWith(baseDir + path.sep)) {
    throw new Error('Invalid file path');
  }
  return resolved;
}

function getAllowedLocalRoots(): string[] {
  const candidates = [MODELS_DIR, process.cwd(), '/content', '/tmp'];
  const roots: string[] = [];
  for (const c of candidates) {
    try {
      if (fs.existsSync(c)) {
        roots.push(fs.realpathSync(c));
      }
    } catch {
      // Ignore unavailable root
    }
  }
  return Array.from(new Set(roots));
}

function resolveAllowedModelFile(rawInputPath: string): string {
  const trimmed = rawInputPath.trim();
  if (!trimmed) {
    throw new Error('Model path is required.');
  }
  const abs = path.isAbsolute(trimmed)
    ? path.resolve(trimmed)
    : path.resolve(process.cwd(), trimmed);

  if (!fs.existsSync(abs)) {
    throw new Error(`Model file not found on disk: ${abs}`);
  }
  const real = fs.realpathSync(abs);
  const stat = fs.statSync(real);
  if (!stat.isFile()) {
    throw new Error('Target path must be a regular model file.');
  }
  const lower = real.toLowerCase();
  if (!lower.endsWith('.onnx') && !lower.endsWith('.pt') && !lower.endsWith('.pth')) {
    throw new Error('Only .onnx, .pt, and .pth model files are supported.');
  }

  const roots = getAllowedLocalRoots();
  const allowed = roots.some((r) => real.startsWith(r + path.sep) || real === r);
  if (!allowed) {
    throw new Error('Access denied: local model path must reside inside workspace, data/models, /content, or /tmp.');
  }
  return real;
}

function scanDirectoryForModels(dirPath: string): LocalModelCandidate[] {
  const abs = path.isAbsolute(dirPath)
    ? path.resolve(dirPath)
    : path.resolve(process.cwd(), dirPath);
  if (!fs.existsSync(abs)) return [];
  const real = fs.realpathSync(abs);
  const roots = getAllowedLocalRoots();
  const allowed = roots.some((r) => real.startsWith(r + path.sep) || real === r);
  if (!allowed) {
    throw new Error('Directory scan restricted to workspace, data/models, /content, or /tmp.');
  }

  const results: LocalModelCandidate[] = [];
  const walk = (dir: string, depth: number) => {
    if (depth > 2 || results.length >= 60) return;
    let entries: fs.Dirent[] = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (ent.name.startsWith('.') || ent.name === 'node_modules' || ent.name === 'dist') continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        walk(full, depth + 1);
      } else if (ent.isFile()) {
        const lower = ent.name.toLowerCase();
        const fmt = lower.endsWith('.onnx')
          ? 'onnx'
          : lower.endsWith('.pt')
            ? 'pt'
            : lower.endsWith('.pth')
              ? 'pth'
              : null;
        if (fmt) {
          try {
            const st = fs.statSync(full);
            results.push({
              filename: ent.name,
              filePath: full,
              sizeMb: Math.round((st.size / (1024 * 1024)) * 100) / 100,
              format: fmt,
              modifiedAt: st.mtime.toISOString(),
            });
          } catch {
            // Skip unreadable entry
          }
        }
      }
    }
  };
  walk(real, 0);
  return results;
}

async function inspectAndPersistModel(
  filePath: string,
  filename: string,
  sizeBytes: number,
  storageMeta?: { storageBackend?: 'rustfs' | 'local'; objectKey?: string | null },
) {
  const lower = filename.toLowerCase();
  const sizeMb = Math.round((sizeBytes / (1024 * 1024)) * 100) / 100;
  const storageBackend = storageMeta?.storageBackend || 'local';
  const objectKey = storageMeta?.objectKey ?? null;

  if (lower.endsWith('.onnx')) {
    const buf = fs.readFileSync(filePath);
    const parsed = parseOnnxBinary(buf, filename);
    return store.saveModel({
      id: `model-${Date.now()}`,
      name: filename.replace(/\.onnx$/i, ''),
      filename: path.basename(filename),
      filePath,
      storageBackend,
      objectKey,
      engineObjectKey: null,
      sizeMb,
      framework: 'ONNX',
      precision: 'FP32',
      inputShape: parsed.inputShape,
      fusibleLayers: parsed.fusibleLayers,
      totalLayers: parsed.totalLayers,
      enginePath: null,
      layers: parsed.layers,
      edges: parsed.edges,
    });
  }

  // .pt / .pth: Prefer live Python PyTorch inspector if torch is available, else parse ZIP archive structure
  const worker = store.getWorker();
  if (worker.capabilities.torch) {
    const pyRes = await workerManager.inspectModel(filePath);
    if (pyRes.success && Array.isArray(pyRes.layers) && pyRes.layers.length > 0) {
      return store.saveModel({
        id: `model-${Date.now()}`,
        name: filename.replace(/\.(pt|pth)$/i, ''),
        filename: path.basename(filename),
        filePath,
        storageBackend,
        objectKey,
        engineObjectKey: null,
        sizeMb,
        framework: 'PyTorch',
        precision: 'FP32',
        inputShape: pyRes.inputShape || '1, 3, 640, 640',
        fusibleLayers: pyRes.fusibleLayers ?? 0,
        totalLayers: pyRes.totalLayers ?? pyRes.layers.length,
        enginePath: null,
        layers: pyRes.layers as ModelLayerNode[],
        edges: (pyRes.edges as ModelEdge[]) || [],
      });
    }
  }

  const buf = fs.readFileSync(filePath);
  const parsed = parsePyTorchBinary(buf, filename);
  return store.saveModel({
    id: `model-${Date.now()}`,
    name: filename.replace(/\.(pt|pth)$/i, ''),
    filename: path.basename(filename),
    filePath,
    storageBackend,
    objectKey,
    engineObjectKey: null,
    sizeMb,
    framework: 'PyTorch',
    precision: 'FP32',
    inputShape: parsed.inputShape,
    fusibleLayers: parsed.fusibleLayers,
    totalLayers: parsed.totalLayers,
    enginePath: null,
    layers: parsed.layers,
    edges: parsed.edges,
  });
}

const app = express();
app.use(express.json({ limit: '10mb' }));

const server = http.createServer(app);
const clientWss = new WebSocketServer({ noServer: true });
const authenticatedWs = new Set<WebSocket>();

function broadcastToClients(type: string, payload: unknown): void {
  const frame = JSON.stringify({ type, payload });
  for (const client of authenticatedWs) {
    if (client.readyState === WebSocket.OPEN) {
      client.send(frame);
    }
  }
}

workerManager.setBroadcaster(broadcastToClients);

server.on('upgrade', (request, socket, head) => {
  const url = request.url || '';
  if (url.startsWith('/ws/client')) {
    clientWss.handleUpgrade(request, socket, head, (ws) => {
      clientWss.emit('connection', ws, request);
    });
  } else {
    socket.destroy();
  }
});

clientWss.on('connection', (ws) => {
  const authTimeout = setTimeout(() => {
    if (!authenticatedWs.has(ws) && ws.readyState === WebSocket.OPEN) {
      ws.close(4401, 'Authentication timeout');
    }
  }, 5000);

  ws.on('message', async (raw) => {
    if (authenticatedWs.has(ws)) return;
    try {
      const msg = JSON.parse(raw.toString()) as { type?: string; token?: string };
      if (msg.type === 'AUTH' && typeof msg.token === 'string') {
        const user = await resolveUserFromToken(msg.token);
        if (!user) {
          ws.close(4401, 'Unauthorized');
          return;
        }
        clearTimeout(authTimeout);
        authenticatedWs.add(ws);
        const logs = await store.listLogs();
        ws.send(
          JSON.stringify({
            type: 'INIT_STATE',
            payload: {
              worker: store.getWorker(),
              telemetry: store.getTelemetry(),
              logs: logs.slice(0, 60),
              liveProfiling: workerManager.isProfilingActive(),
              systemStatus: store.getSystemStatus(),
              rtspEgress: workerManager.getRtspEgress(),
            },
          }),
        );
      }
    } catch {
      ws.close(4400, 'Invalid auth handshake');
    }
  });

  ws.on('close', () => {
    clearTimeout(authTimeout);
    authenticatedWs.delete(ws);
  });
});

// ----------------- PUBLIC HEALTH & AUTH ROUTES -----------------

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, ts: Date.now() });
});

app.post('/api/auth/register', async (req, res) => {
  try {
    const { name, email, password, confirmPassword } = req.body as {
      name?: string;
      email?: string;
      password?: string;
      confirmPassword?: string;
    };

    if (!name || name.trim().length < 2) {
      res.status(400).json({ error: 'Name must be at least 2 characters.' });
      return;
    }
    if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      res.status(400).json({ error: 'Please enter a valid email address.' });
      return;
    }
    if (!password || password.length < 8) {
      res.status(400).json({ error: 'Password must be at least 8 characters long.' });
      return;
    }
    if (password !== confirmPassword) {
      res.status(400).json({ error: 'Password and Confirm Password do not match.' });
      return;
    }

    const passwordHash = hashPassword(password);
    const created = await store.createUser({
      id: `usr-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: name.trim(),
      email: email.trim().toLowerCase(),
      passwordHash,
    });
    const user = { id: created.id, name: created.name, email: created.email, createdAt: created.createdAt };
    const token = issueSessionToken(user);

    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Registered user account "${user.name}" (${user.email})`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ token, user });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

app.post('/api/auth/login', async (req, res) => {
  try {
    const { email, password } = req.body as { email?: string; password?: string };
    if (!email || !password) {
      res.status(400).json({ error: 'Email and password are required.' });
      return;
    }
    const found = await store.findUserByEmail(email);
    if (!found || !verifyPassword(password, found.passwordHash)) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    const user = { id: found.id, name: found.name, email: found.email, createdAt: found.createdAt };
    const token = issueSessionToken(user);

    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `User signed in: ${user.name} (${user.email})`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.json({ token, user });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/auth/logout', (req, res) => {
  const token = extractBearerToken(req);
  if (token) revokeSessionToken(token);
  res.json({ loggedOut: true });
});

app.get('/api/auth/me', requireAuth, (req: AuthenticatedRequest, res) => {
  res.json({ user: req.user });
});

// ----------------- AUTHENTICATED STUDIO ROUTES -----------------

app.get('/api/system/status', requireAuth, (_req, res) => {
  res.json({
    systemStatus: store.getSystemStatus(),
    worker: store.getWorker(),
    liveProfiling: workerManager.isProfilingActive(),
  });
});

app.get('/api/worker', requireAuth, (_req, res) => {
  res.json({
    worker: store.getWorker(),
    liveProfiling: workerManager.isProfilingActive(),
  });
});

app.post('/api/worker/restart', requireAuth, (_req, res) => {
  workerManager.restart();
  const log = store.addLog({
    level: 'INFO',
    source: 'Express BE',
    message: 'Restarting internal Python GPU worker process...',
  });
  broadcastToClients('LOG_EVENT', log);
  res.json({ restarting: true });
});

app.get('/api/workspaces', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const list = await store.listWorkspaces(req.user!.id);
    res.json({ workspaces: list });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/workspaces', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const { title, description, category, tags, graph } = req.body as {
      title?: string;
      description?: string;
      category?: 'DeepStream' | 'TensorRT' | 'Custom CUDA' | 'RTSP Streams';
      tags?: string[];
      graph?: { nodes: unknown[]; edges: unknown[] };
    };
    if (!title || !title.trim()) {
      res.status(400).json({ error: 'Workspace title is required' });
      return;
    }
    const created = await store.createWorkspace({
      ownerId: req.user!.id,
      title: title.trim(),
      description: (description || '').trim() || `${category || 'DeepStream'} pipeline workspace`,
      category: category || 'DeepStream',
      tags,
      graph: graph as never,
    });
    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Created workspace "${created.title}" (${created.slug})`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ workspace: created });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.put('/api/workspaces/:id', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const existing = await store.getWorkspace(req.params.id, req.user!.id);
    if (!existing) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    const updated = await store.updateWorkspace(req.params.id, req.body);
    res.json({ workspace: updated });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.delete('/api/workspaces/:id', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const existing = await store.getWorkspace(req.params.id, req.user!.id);
    if (!existing) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    await store.deleteWorkspace(req.params.id);
    res.json({ deleted: true });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/workspaces/:id/clone', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const cloned = await store.cloneWorkspace(req.params.id, req.user!.id);
    if (!cloned) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Cloned workspace "${cloned.title}"`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ workspace: cloned });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/workspaces/:id/archive-rustfs', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const ws = await store.getWorkspace(req.params.id, req.user!.id);
    if (!ws) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    if (!rustfsService.isConfigured()) {
      res.status(409).json({
        error: 'RustFS is not configured. Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY, and RUSTFS_SECRET_KEY.',
      });
      return;
    }
    const key = rustfsService.sanitizeObjectKey(
      'workspaces',
      `${ws.slug}_${Date.now()}.tensorstreamer.json`,
    );
    const uploaded = await rustfsService.uploadBuffer(
      key,
      JSON.stringify(ws, null, 2),
      'application/json',
    );
    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Archived workspace "${ws.slug}" to RustFS (${uploaded.bucket}/${uploaded.key})`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ archived: true, ...uploaded });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/workspaces/:id/run', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const ws = await store.getWorkspace(req.params.id, req.user!.id);
    if (!ws) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }

    const validation = validatePipelineGraph(ws.graph);
    if (!validation.valid) {
      const msg = validation.errors.map((e) => e.message).join(' | ');
      const log = store.addLog({
        level: 'ERROR',
        source: 'Express BE',
        message: `Execution blocked by graph interconnect validator: ${msg}`,
      });
      broadcastToClients('LOG_EVENT', log);
      res.status(422).json({
        running: false,
        error: `Graph validation failed: ${validation.errors[0]?.message || 'Invalid pipeline interconnects'}`,
        validation,
      });
      return;
    }

    const worker = store.getWorker();
    if (!worker.capabilities.hasGpu) {
      const errMsg =
        'Execution blocked: no NVIDIA GPU / CUDA runtime detected by the internal Python worker on this host.';
      const log = store.addLog({ level: 'ERROR', source: 'Python Worker', message: errMsg });
      broadcastToClients('LOG_EVENT', log);
      res.status(409).json({ running: false, error: errMsg });
      return;
    }

    const dispatched = workerManager.sendCommand('CMD_EXECUTE_GRAPH', {
      workspaceId: ws.id,
      slug: ws.slug,
      graph: ws.graph,
      executionOrder: validation.executionOrder,
    });
    if (!dispatched) {
      res.status(503).json({ running: false, error: 'Internal Python worker is offline.' });
      return;
    }
    await store.updateWorkspace(ws.id, { status: 'Active' });
    res.json({ running: true, validation });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/workspaces/:id/stop', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const ws = await store.getWorkspace(req.params.id, req.user!.id);
    if (!ws) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    workerManager.sendCommand('CMD_STOP_PIPELINE', { workspaceId: ws.id });
    await store.updateWorkspace(ws.id, { status: 'Idle' });
    res.json({ running: false });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.get('/api/workspaces/:id/stream-key', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const ws = await store.getWorkspace(req.params.id, req.user!.id);
    if (!ws) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    const streamKey = issueStreamKey(req.user!.id, ws.id);
    res.json({
      streamKey,
      mjpegPath: `/api/workspaces/${encodeURIComponent(ws.id)}/egress.mjpeg?streamKey=${encodeURIComponent(streamKey)}`,
    });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.get('/api/workspaces/:id/egress.mjpeg', async (req, res) => {
  const wsId = String(req.params.id || '');
  const queryKey = typeof req.query['streamKey'] === 'string' ? req.query['streamKey'] : '';
  let authorized = verifyStreamKey(queryKey, wsId);

  if (!authorized) {
    const bearer = extractBearerToken(req);
    const user = await resolveUserFromToken(bearer);
    if (user) {
      const ws = await store.getWorkspace(wsId, user.id);
      if (ws) authorized = true;
    }
  }

  if (!authorized) {
    res.status(401).json({ error: 'Valid workspace streamKey or Bearer token required.' });
    return;
  }

  let started = false;
  let unsub: (() => void) | null = null;
  let initialTimer: ReturnType<typeof setTimeout> | null = null;

  const beginHeaders = () => {
    if (started || res.headersSent) return;
    started = true;
    res.status(200);
    res.setHeader('Content-Type', 'multipart/x-mixed-replace; boundary=frame');
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, private');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.flushHeaders?.();
  };

  const writeFrame = (jpg: Buffer) => {
    if (res.writableEnded || res.destroyed) return;
    beginHeaders();
    res.write(
      `--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpg.length}\r\n\r\n`,
    );
    res.write(jpg);
    res.write('\r\n');
  };

  const cleanup = () => {
    if (initialTimer) {
      clearTimeout(initialTimer);
      initialTimer = null;
    }
    if (unsub) {
      unsub();
      unsub = null;
    }
  };

  req.on('close', cleanup);
  res.on('close', cleanup);

  const existing = workerManager.getLatestEgressFrame(wsId);
  unsub = workerManager.subscribeEgressFrames(wsId, (jpg) => {
    if (initialTimer) {
      clearTimeout(initialTimer);
      initialTimer = null;
    }
    writeFrame(jpg);
  });

  if (existing) {
    writeFrame(existing);
  } else {
    initialTimer = setTimeout(() => {
      if (!started && !res.headersSent) {
        cleanup();
        res.status(409).json({
          error: 'No live frames available yet. Start a pipeline containing a Sink node first.',
        });
      }
    }, 2500);
  }
});

app.post('/api/workspaces/:id/profile', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const ws = await store.getWorkspace(req.params.id, req.user!.id);
    if (!ws) {
      res.status(404).json({ error: 'Workspace not found' });
      return;
    }
    const validation = validatePipelineGraph(ws.graph);
    const result = await workerManager.profileNsight(
      ws.id,
      ws.slug,
      PROFILES_DIR,
      ws.graph,
      validation.executionOrder,
    );
    if (!result.success) {
      broadcastToClients('NSIGHT_PROFILE_PROGRESS', {
        workspaceId: ws.id,
        stage: 'error',
        progress: 0,
        message: result.error || 'Nsight profiling failed',
        done: true,
        error: true,
      });
      res.status(409).json(result);
      return;
    }
    let nsysObjectKey: string | null = null;
    if (result.nsysReportPath && fs.existsSync(result.nsysReportPath) && rustfsService.isConfigured()) {
      try {
        broadcastToClients('NSIGHT_PROFILE_PROGRESS', {
          workspaceId: ws.id,
          stage: 'upload',
          progress: 95,
          message: `Uploading ${path.basename(result.nsysReportPath)} to RustFS...`,
          done: false,
        });
        const key = rustfsService.sanitizeObjectKey(
          `profiles/${ws.slug}`,
          path.basename(result.nsysReportPath),
        );
        const uploaded = await rustfsService.uploadFile(
          key,
          result.nsysReportPath,
          'application/octet-stream',
        );
        nsysObjectKey = uploaded.key;
        const upLog = store.addLog({
          level: 'INFO',
          source: 'Nsight nsys',
          message: `Uploaded Nsight capture to RustFS (${uploaded.bucket}/${uploaded.key})`,
        });
        broadcastToClients('LOG_EVENT', upLog);
      } catch (err) {
        const warnLog = store.addLog({
          level: 'WARN',
          source: 'Nsight nsys',
          message: `Saved Nsight report locally; RustFS upload failed: ${(err as Error).message}`,
        });
        broadcastToClients('LOG_EVENT', warnLog);
      }
    }

    const snap = store.getTelemetry();
    const savedRun = await store.saveProfilingRun({
      workspaceId: ws.id,
      durationMs: result.durationMs ?? 0,
      fps: result.fps ?? snap.fps ?? 0,
      smOccupancy: snap.smWarpOccupancy ?? 0,
      tensorCoreUtil: snap.tensorCoreActivity ?? 0,
      timeline: result.timeline ?? [],
      nsysReportPath: result.nsysReportPath ?? null,
      nsysObjectKey,
    });
    store.ingestTelemetry({ streamEvents: result.timeline ?? [] });
    broadcastToClients('TELEMETRY_TICK', store.getTelemetry());
    broadcastToClients('NSIGHT_PROFILE_PROGRESS', {
      workspaceId: ws.id,
      stage: 'done',
      progress: 100,
      message: 'Nsight hardware trace complete',
      done: true,
    });
    res.json({ profiled: true, run: savedRun });
  } catch (err) {
    broadcastToClients('NSIGHT_PROFILE_PROGRESS', {
      workspaceId: req.params.id,
      stage: 'error',
      progress: 0,
      message: (err as Error).message,
      done: true,
      error: true,
    });
    res.status(500).json({ error: (err as Error).message });
  }
});

app.get('/api/profiling-runs', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const wsId = typeof req.query['workspaceId'] === 'string' ? req.query['workspaceId'] : undefined;
    const ownedWorkspaces = await store.listWorkspaces(req.user!.id);
    const ownedIds = new Set(ownedWorkspaces.map((w) => w.id));
    const runs = await store.listProfilingRuns(wsId);
    res.json({ runs: runs.filter((r) => ownedIds.has(r.workspaceId)) });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.post('/api/cuda/compile', requireAuth, async (req, res) => {
  const { code, kernelName } = req.body as { code?: string; kernelName?: string };
  if (!code || !code.trim()) {
    res.status(400).json({ success: false, diagnostics: ['CUDA source code is required.'] });
    return;
  }
  const result = await workerManager.compileCuda(kernelName || 'custom_kernel.cu', code);
  res.status(result.success ? 200 : 422).json(result);
});

app.get('/api/models', requireAuth, async (_req, res) => {
  try {
    const list = await store.listModels();
    res.json({ models: list });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.get('/api/models/scan-local', requireAuth, (req, res) => {
  try {
    const rawDir = String(req.query['dir'] || MODELS_DIR);
    const candidates = scanDirectoryForModels(rawDir);
    res.json({
      directory: rawDir,
      allowedRoots: getAllowedLocalRoots(),
      files: candidates,
    });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

app.post('/api/models/load-local', requireAuth, async (req, res) => {
  try {
    const { localPath } = req.body as { localPath?: string };
    if (!localPath || !localPath.trim()) {
      res.status(400).json({ error: 'Local filesystem path is required.' });
      return;
    }
    const resolved = resolveAllowedModelFile(localPath);
    const stat = fs.statSync(resolved);
    const filename = path.basename(resolved);

    let storageBackend: 'rustfs' | 'local' = 'local';
    let objectKey: string | null = null;
    if (rustfsService.isConfigured()) {
      try {
        const key = rustfsService.sanitizeObjectKey('models', `${Date.now()}_${filename}`);
        const uploaded = await rustfsService.uploadFile(key, resolved, 'application/octet-stream');
        storageBackend = 'rustfs';
        objectKey = uploaded.key;
      } catch (err) {
        const warnLog = store.addLog({
          level: 'WARN',
          source: 'Express BE',
          message: `RustFS sync skipped for "${filename}": ${(err as Error).message}`,
        });
        broadcastToClients('LOG_EVENT', warnLog);
      }
    }

    const model = await inspectAndPersistModel(resolved, filename, stat.size, {
      storageBackend,
      objectKey,
    });

    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Loaded local ${model.framework} model "${model.filename}" (${model.totalLayers} ops)${objectKey ? ` • RustFS: ${objectKey}` : ''}`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ model });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

app.post('/api/models/load-rustfs', requireAuth, async (req, res) => {
  try {
    const { key } = req.body as { key?: string };
    if (!key || !key.trim()) {
      res.status(400).json({ error: 'RustFS object key is required.' });
      return;
    }
    if (!rustfsService.isConfigured()) {
      res.status(409).json({
        error: 'RustFS is not configured. Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY, and RUSTFS_SECRET_KEY.',
      });
      return;
    }
    const safeKey = rustfsService.validateObjectKey(key);
    const lower = safeKey.toLowerCase();
    if (!lower.endsWith('.onnx') && !lower.endsWith('.pt') && !lower.endsWith('.pth')) {
      res.status(400).json({ error: 'Only .onnx, .pt, and .pth objects can be inspected as models.' });
      return;
    }

    const filename = path.basename(safeKey);
    const localCachePath = safeResolveIn(MODELS_DIR, `${Date.now()}_${filename}`);
    const sizeBytes = await rustfsService.downloadToFile(safeKey, localCachePath);

    const model = await inspectAndPersistModel(localCachePath, filename, sizeBytes, {
      storageBackend: 'rustfs',
      objectKey: safeKey,
    });

    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Loaded ${model.framework} model "${model.filename}" from RustFS (${safeKey}, ${model.totalLayers} ops)`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.status(201).json({ model });
  } catch (err) {
    res.status(400).json({ error: `Failed to load model from RustFS: ${(err as Error).message}` });
  }
});

// Upload a real .onnx, .pt, or .pth binary model (stored in RustFS when configured + local cache for worker)
app.post(
  '/api/models/upload',
  requireAuth,
  express.raw({ type: 'application/octet-stream', limit: '500mb' }),
  async (req, res) => {
    try {
      const rawName = String(req.headers['x-filename'] || 'uploaded_model.onnx');
      const lower = rawName.toLowerCase();
      if (!lower.endsWith('.onnx') && !lower.endsWith('.pt') && !lower.endsWith('.pth')) {
        res.status(400).json({ error: 'Only .onnx, .pt, and .pth binary model files are supported.' });
        return;
      }
      const buf = req.body as Buffer;
      if (!Buffer.isBuffer(buf) || buf.length === 0) {
        res.status(400).json({ error: 'Empty model file payload.' });
        return;
      }

      const filePath = safeResolveIn(MODELS_DIR, `${Date.now()}_${rawName}`);
      fs.writeFileSync(filePath, buf);

      let storageBackend: 'rustfs' | 'local' = 'local';
      let objectKey: string | null = null;
      if (rustfsService.isConfigured()) {
        try {
          const key = rustfsService.sanitizeObjectKey('models', `${Date.now()}_${rawName}`);
          const uploaded = await rustfsService.uploadBuffer(key, buf, 'application/octet-stream');
          storageBackend = 'rustfs';
          objectKey = uploaded.key;
        } catch (err) {
          const warnLog = store.addLog({
            level: 'WARN',
            source: 'Express BE',
            message: `Saved "${rawName}" locally; RustFS upload failed: ${(err as Error).message}`,
          });
          broadcastToClients('LOG_EVENT', warnLog);
        }
      }

      const model = await inspectAndPersistModel(filePath, rawName, buf.length, {
        storageBackend,
        objectKey,
      });

      const log = store.addLog({
        level: 'INFO',
        source: 'Express BE',
        message: `Parsed ${model.framework} model "${model.filename}" (${model.totalLayers} operators, ${model.sizeMb} MB)${objectKey ? ` • Stored in RustFS: ${objectKey}` : ''}`,
      });
      broadcastToClients('LOG_EVENT', log);
      res.status(201).json({ model });
    } catch (err) {
      res.status(400).json({ error: `Failed to inspect model file: ${(err as Error).message}` });
    }
  },
);

app.post('/api/models/build-trt', requireAuth, async (req, res) => {
  try {
    const { modelId, precision, workspaceMb, dynamicShapes } = req.body as {
      modelId?: string;
      precision?: 'FP32' | 'FP16' | 'INT8';
      workspaceMb?: number;
      dynamicShapes?: string;
    };

    const modelsList = await store.listModels();
    const model = modelsList.find((m) => m.id === modelId);
    if (!model) {
      res.status(404).json({ error: 'Upload or load a .onnx or .pt model first.' });
      return;
    }

    let sourcePath = model.filePath;
    if ((!sourcePath || !fs.existsSync(sourcePath)) && model.objectKey && rustfsService.isConfigured()) {
      const hydratedPath = safeResolveIn(MODELS_DIR, `${Date.now()}_${model.filename}`);
      await rustfsService.downloadToFile(model.objectKey, hydratedPath);
      sourcePath = hydratedPath;
    }
    if (!sourcePath || !fs.existsSync(sourcePath)) {
      res.status(404).json({ error: 'Model binary unavailable on disk or RustFS.' });
      return;
    }

    const worker = store.getWorker();
    const isPyTorch = /\.(pt|pth)$/i.test(model.filename);
    if (isPyTorch && !worker.capabilities.torch) {
      const errMsg =
        'PyTorch (.pt) -> TensorRT conversion requires PyTorch (torch) installed on the host Python runtime.';
      const log = store.addLog({ level: 'ERROR', source: 'TensorRT', message: errMsg });
      broadcastToClients('LOG_EVENT', log);
      res.status(409).json({ error: errMsg });
      return;
    }

    if (!worker.capabilities.tensorrt && !worker.capabilities.trtexec) {
      const errMsg =
        'TensorRT build unavailable: neither TensorRT Python SDK nor trtexec binary was detected on this host.';
      const log = store.addLog({ level: 'ERROR', source: 'TensorRT', message: errMsg });
      broadcastToClients('LOG_EVENT', log);
      res.status(409).json({ error: errMsg });
      return;
    }

    const engineName = model.filename.replace(
      /\.(onnx|pt|pth)$/i,
      `.${(precision || 'FP16').toLowerCase()}.engine`,
    );
    const enginePath = safeResolveIn(MODELS_DIR, engineName);

    const dispatched = workerManager.sendCommand('CMD_BUILD_TRT', {
      modelId: model.id,
      filePath: sourcePath,
      precision: precision || 'FP16',
      workspaceMb: workspaceMb || 2048,
      dynamicShapes: dynamicShapes || '',
      enginePath,
    });

    if (!dispatched) {
      res.status(503).json({ error: 'Internal Python worker is offline.' });
      return;
    }
    res.json({ started: true, engineName });
  } catch (err) {
    res.status(500).json({ error: (err as Error).message });
  }
});

app.get('/api/models/:id/export-onnx', requireAuth, async (req, res) => {
  const list = await store.listModels();
  const model = list.find((m) => m.id === req.params.id);
  if (!model) {
    res.status(404).json({ error: 'Model record not found.' });
    return;
  }
  if (model.filePath && fs.existsSync(model.filePath)) {
    res.download(model.filePath, model.filename);
    return;
  }
  if (model.objectKey && rustfsService.isConfigured()) {
    try {
      const obj = await rustfsService.getObjectStream(model.objectKey);
      const safeFilename = path.basename(model.filename).replace(/[^a-zA-Z0-9._-]/g, '_');
      res.setHeader('Content-Type', obj.contentType || 'application/octet-stream');
      res.setHeader('Content-Disposition', `attachment; filename="${safeFilename}"`);
      res.setHeader('X-Content-Type-Options', 'nosniff');
      if (obj.contentLength) res.setHeader('Content-Length', String(obj.contentLength));
      obj.stream.pipe(res);
      return;
    } catch (err) {
      res.status(502).json({ error: `Failed to stream model from RustFS: ${(err as Error).message}` });
      return;
    }
  }
  res.status(404).json({ error: 'Model binary not found on disk or RustFS.' });
});

app.get('/api/models/:id/export-engine', requireAuth, async (req, res) => {
  const list = await store.listModels();
  const model = list.find((m) => m.id === req.params.id);
  if (!model) {
    res.status(404).json({ error: 'Model record not found.' });
    return;
  }
  if (model.enginePath && fs.existsSync(model.enginePath)) {
    res.download(model.enginePath, path.basename(model.enginePath));
    return;
  }
  if (model.engineObjectKey && rustfsService.isConfigured()) {
    try {
      const obj = await rustfsService.getObjectStream(model.engineObjectKey);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="${path.basename(model.engineObjectKey)}"`,
      );
      res.setHeader('X-Content-Type-Options', 'nosniff');
      if (obj.contentLength) res.setHeader('Content-Length', String(obj.contentLength));
      obj.stream.pipe(res);
      return;
    } catch (err) {
      res.status(502).json({ error: `Failed to stream .engine from RustFS: ${(err as Error).message}` });
      return;
    }
  }
  res.status(404).json({ error: 'Compiled TensorRT .engine file not found on disk or RustFS.' });
});

app.get('/api/telemetry', requireAuth, (_req, res) => {
  res.json({
    telemetry: store.getTelemetry(),
    worker: store.getWorker(),
    liveProfiling: workerManager.isProfilingActive(),
  });
});

app.post('/api/telemetry/toggle-profiling', requireAuth, (req, res) => {
  const { enabled } = req.body as { enabled?: boolean };
  const next = workerManager.setProfilingActive(
    typeof enabled === 'boolean' ? enabled : !workerManager.isProfilingActive(),
  );
  const log = store.addLog({
    level: 'INFO',
    source: 'Nsight nsys',
    message: next ? 'Telemetry polling enabled' : 'Telemetry polling paused',
  });
  broadcastToClients('LOG_EVENT', log);
  broadcastToClients('PROFILING_STATE', { liveProfiling: next });
  res.json({ liveProfiling: next });
});

app.get('/api/telemetry/export-nsys', requireAuth, async (req: AuthenticatedRequest, res) => {
  const ownedWorkspaces = await store.listWorkspaces(req.user!.id);
  const ownedIds = new Set(ownedWorkspaces.map((w) => w.id));
  const runs = (await store.listProfilingRuns()).filter((r) => ownedIds.has(r.workspaceId));
  const latestWithFile = runs.find((r) => r.nsysReportPath && fs.existsSync(r.nsysReportPath));
  if (latestWithFile && latestWithFile.nsysReportPath) {
    res.download(latestWithFile.nsysReportPath, path.basename(latestWithFile.nsysReportPath));
    return;
  }
  const latestRemote = runs.find((r) => r.nsysObjectKey);
  if (latestRemote?.nsysObjectKey && rustfsService.isConfigured()) {
    try {
      const obj = await rustfsService.getObjectStream(latestRemote.nsysObjectKey);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="${path.basename(latestRemote.nsysObjectKey)}"`,
      );
      res.setHeader('X-Content-Type-Options', 'nosniff');
      if (obj.contentLength) res.setHeader('Content-Length', String(obj.contentLength));
      obj.stream.pipe(res);
      return;
    } catch (err) {
      res.status(502).json({ error: `Failed to stream .nsys-rep from RustFS: ${(err as Error).message}` });
      return;
    }
  }
  if (runs.length === 0) {
    res.status(404).json({ error: 'No Nsight profiling captures recorded yet.' });
    return;
  }
  res.setHeader('Content-Disposition', 'attachment; filename="tensorstreamer_profiling_runs.json"');
  res.json({ generatedAt: new Date().toISOString(), worker: store.getWorker(), runs });
});

// ----------------- RUSTFS OBJECT STORAGE ROUTES -----------------

const ALLOWED_STORAGE_PREFIXES = new Set([
  'files',
  'models',
  'engines',
  'profiles',
  'workspaces',
  'datasets',
]);

app.get('/api/storage/objects', requireAuth, async (req, res) => {
  const prefix = typeof req.query['prefix'] === 'string' ? req.query['prefix'].trim() : '';
  const status = rustfsService.getStatus();
  if (!status.configured) {
    res.json({ status, objects: [] });
    return;
  }
  try {
    const objects = await rustfsService.listObjects(prefix || undefined);
    res.json({ status: rustfsService.getStatus(), objects });
  } catch (err) {
    res.status(502).json({
      status: rustfsService.getStatus(),
      objects: [],
      error: (err as Error).message,
    });
  }
});

app.post(
  '/api/storage/upload',
  requireAuth,
  express.raw({ type: 'application/octet-stream', limit: '500mb' }),
  async (req, res) => {
    try {
      if (!rustfsService.isConfigured()) {
        res.status(409).json({
          error:
            'RustFS is not configured. Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY, and RUSTFS_SECRET_KEY.',
        });
        return;
      }
      const rawName = String(req.headers['x-filename'] || 'artifact.bin');
      const rawPrefix = String(req.headers['x-prefix'] || 'files').toLowerCase();
      const prefix = ALLOWED_STORAGE_PREFIXES.has(rawPrefix) ? rawPrefix : 'files';
      const buf = req.body as Buffer;
      if (!Buffer.isBuffer(buf) || buf.length === 0) {
        res.status(400).json({ error: 'Empty file payload.' });
        return;
      }
      const key = rustfsService.sanitizeObjectKey(prefix, `${Date.now()}_${rawName}`);
      const uploaded = await rustfsService.uploadBuffer(key, buf, 'application/octet-stream');
      const log = store.addLog({
        level: 'INFO',
        source: 'Express BE',
        message: `Uploaded artifact "${rawName}" to RustFS (${uploaded.bucket}/${uploaded.key})`,
      });
      broadcastToClients('LOG_EVENT', log);
      res.status(201).json({ uploaded });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  },
);

app.get('/api/storage/download', requireAuth, async (req, res) => {
  try {
    const rawKey = String(req.query['key'] || '');
    if (!rustfsService.isConfigured()) {
      res.status(409).json({ error: 'RustFS is not configured.' });
      return;
    }
    const safeKey = rustfsService.validateObjectKey(rawKey);
    const obj = await rustfsService.getObjectStream(safeKey);
    res.setHeader('Content-Type', obj.contentType || 'application/octet-stream');
    res.setHeader('Content-Disposition', `attachment; filename="${path.basename(safeKey)}"`);
    res.setHeader('X-Content-Type-Options', 'nosniff');
    if (obj.contentLength) res.setHeader('Content-Length', String(obj.contentLength));
    obj.stream.pipe(res);
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

app.delete('/api/storage/object', requireAuth, async (req, res) => {
  try {
    const { key } = req.body as { key?: string };
    if (!key) {
      res.status(400).json({ error: 'Object key is required.' });
      return;
    }
    if (!rustfsService.isConfigured()) {
      res.status(409).json({ error: 'RustFS is not configured.' });
      return;
    }
    const safeKey = rustfsService.validateObjectKey(key);
    await rustfsService.deleteObject(safeKey);
    const log = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `Deleted RustFS object: ${safeKey}`,
    });
    broadcastToClients('LOG_EVENT', log);
    res.json({ deleted: true, key: safeKey });
  } catch (err) {
    res.status(400).json({ error: (err as Error).message });
  }
});

app.get('/api/logs', requireAuth, async (req, res) => {
  const source = String(req.query['source'] || 'All');
  const level = String(req.query['level'] || '');
  const q = String(req.query['q'] || '').toLowerCase();

  let items = await store.listLogs();
  const total = items.length;
  if (source !== 'All' && source !== 'All Logs') {
    items = items.filter((l) => l.source === source);
  }
  if (level) {
    const allowed = new Set(level.split(','));
    items = items.filter((l) => allowed.has(l.level));
  }
  if (q) {
    items = items.filter(
      (l) =>
        l.message.toLowerCase().includes(q) ||
        l.source.toLowerCase().includes(q) ||
        l.level.toLowerCase().includes(q),
    );
  }
  res.json({ logs: items, total });
});

app.post('/api/logs/clear', requireAuth, async (_req, res) => {
  await store.clearLogs();
  res.json({ cleared: true });
});

async function startServer(): Promise<void> {
  workerManager.start();

  rustfsService
    .probeAndEnsureBucket()
    .then((st) => {
      if (st.configured) {
        const log = store.addLog({
          level: st.connected ? 'INFO' : 'WARN',
          source: 'Express BE',
          message: st.connected
            ? `RustFS object storage connected (bucket: ${st.bucket}, endpoint: ${st.endpoint})`
            : `RustFS unreachable (${st.error}) — using local disk storage fallback`,
        });
        broadcastToClients('LOG_EVENT', log);
      }
    })
    .catch(() => {});

  if (process.env['NODE_ENV'] !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  server.listen(PORT, '0.0.0.0', () => {
    const bootLog = store.addLog({
      level: 'INFO',
      source: 'Express BE',
      message: `TensorStreamer control plane listening on 0.0.0.0:${PORT}`,
    });
    broadcastToClients('LOG_EVENT', bootLog);
    console.log(`[TensorStreamer] Server listening on http://0.0.0.0:${PORT}`);
  });
}

process.on('SIGTERM', () => workerManager.stop());
process.on('SIGINT', () => workerManager.stop());

startServer().catch((err) => {
  console.error('Failed to start TensorStreamer server:', err);
  process.exit(1);
});
