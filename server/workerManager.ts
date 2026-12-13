import { spawn, type ChildProcessWithoutNullStreams } from 'child_process';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { rustfsService } from './rustfs.ts';
import { store } from './store.ts';
import type {
  NsightStreamEvent,
  RtspEgressStatus,
  TelemetrySnapshot,
  WorkerCapabilities,
} from '../src/types/studio.ts';

type BroadcastFn = (type: string, payload: unknown) => void;

interface PendingRequest<T> {
  resolve: (value: T) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface CudaCompileResult {
  requestId: string;
  success: boolean;
  ptxSizeBytes?: number | null;
  registersPerThread?: number | null;
  sharedMemBytes?: number | null;
  diagnostics: string[];
}

export interface NsightProfileResult {
  requestId: string;
  success: boolean;
  workspaceId?: string;
  durationMs?: number;
  fps?: number;
  nsysReportPath?: string | null;
  timeline?: NsightStreamEvent[];
  error?: string;
}

export interface ModelInspectResult {
  requestId: string;
  success: boolean;
  framework?: string;
  inputShape?: string;
  totalLayers?: number;
  fusibleLayers?: number;
  layers?: unknown[];
  edges?: unknown[];
  error?: string;
}

class InternalWorkerManager {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private broadcast: BroadcastFn = () => {};
  private pendingCuda = new Map<string, PendingRequest<CudaCompileResult>>();
  private pendingNsight = new Map<string, PendingRequest<NsightProfileResult>>();
  private pendingInspect = new Map<string, PendingRequest<ModelInspectResult>>();
  private shuttingDown = false;
  private profilingActive = true;
  private rtspEgress: RtspEgressStatus | null = null;
  private latestEgressFrames = new Map<string, Buffer>();
  private egressSubscribers = new Map<string, Set<(jpg: Buffer) => void>>();

  setBroadcaster(fn: BroadcastFn): void {
    this.broadcast = fn;
  }

  getRtspEgress(): RtspEgressStatus | null {
    return this.rtspEgress;
  }

  getLatestEgressFrame(workspaceId: string): Buffer | null {
    return this.latestEgressFrames.get(workspaceId) ?? null;
  }

  subscribeEgressFrames(workspaceId: string, cb: (jpg: Buffer) => void): () => void {
    let subs = this.egressSubscribers.get(workspaceId);
    if (!subs) {
      subs = new Set();
      this.egressSubscribers.set(workspaceId, subs);
    }
    subs.add(cb);
    return () => {
      const current = this.egressSubscribers.get(workspaceId);
      if (!current) return;
      current.delete(cb);
      if (current.size === 0) {
        this.egressSubscribers.delete(workspaceId);
      }
    };
  }

  isProfilingActive(): boolean {
    return this.profilingActive;
  }

  setProfilingActive(active: boolean): boolean {
    this.profilingActive = active;
    return this.profilingActive;
  }

  start(): void {
    if (this.proc) return;
    const workerScript = path.resolve(process.cwd(), 'worker', 'gpu_worker.py');
    const pythonBin = process.env['PYTHON_BIN'] || 'python3';

    try {
      const child = spawn(pythonBin, ['-u', workerScript], {
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      });
      this.proc = child;

      const startLog = store.addLog({
        level: 'INFO',
        source: 'Express BE',
        message: `Spawned internal Python GPU worker (PID ${child.pid ?? 'unknown'})`,
      });
      this.broadcast('LOG_EVENT', startLog);

      const rl = readline.createInterface({ input: child.stdout });
      rl.on('line', (line) => this.handleWorkerLine(line));

      const errRl = readline.createInterface({ input: child.stderr });
      errRl.on('line', (line) => {
        if (!line.trim()) return;
        const log = store.addLog({
          level: 'WARN',
          source: 'Python Worker',
          message: line.trim(),
        });
        this.broadcast('LOG_EVENT', log);
      });

      child.on('exit', (code, signal) => {
        this.proc = null;
        this.rtspEgress = null;
        this.latestEgressFrames.clear();
        this.broadcast('RTSP_EGRESS_STATUS', null);
        const updated = store.updateWorker({
          pid: null,
          status: 'offline',
          mode: 'offline',
        });
        this.broadcast('WORKER_STATUS', updated);

        const exitLog = store.addLog({
          level: 'ERROR',
          source: 'Express BE',
          message: `Internal Python worker exited (code=${code}, signal=${signal})`,
        });
        this.broadcast('LOG_EVENT', exitLog);

        if (!this.shuttingDown) {
          setTimeout(() => this.start(), 3000);
        }
      });

      child.on('error', (err) => {
        this.proc = null;
        const errLog = store.addLog({
          level: 'ERROR',
          source: 'Express BE',
          message: `Failed to spawn Python worker (${pythonBin}): ${err.message}`,
        });
        this.broadcast('LOG_EVENT', errLog);
      });
    } catch (err) {
      const errLog = store.addLog({
        level: 'ERROR',
        source: 'Express BE',
        message: `Worker spawn exception: ${(err as Error).message}`,
      });
      this.broadcast('LOG_EVENT', errLog);
    }
  }

  stop(): void {
    this.shuttingDown = true;
    if (this.proc) {
      this.proc.kill('SIGTERM');
      this.proc = null;
    }
  }

  sendCommand(command: string, payload: Record<string, unknown>): boolean {
    if (!this.proc || !this.proc.stdin.writable) return false;
    this.proc.stdin.write(JSON.stringify({ command, payload }) + '\n');
    return true;
  }

  compileCuda(kernelName: string, code: string): Promise<CudaCompileResult> {
    const requestId = `cuda-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pendingCuda.delete(requestId);
        resolve({
          requestId,
          success: false,
          diagnostics: ['Timed out waiting for Python worker CUDA compiler response.'],
        });
      }, 30000);

      this.pendingCuda.set(requestId, { resolve, timer });
      const ok = this.sendCommand('CMD_COMPILE_CUDA', { requestId, kernelName, code });
      if (!ok) {
        clearTimeout(timer);
        this.pendingCuda.delete(requestId);
        resolve({
          requestId,
          success: false,
          diagnostics: ['Internal Python worker process is offline.'],
        });
      }
    });
  }

  restart(): void {
    this.shuttingDown = false;
    if (this.proc) {
      this.proc.kill('SIGTERM');
      this.proc = null;
    }
    setTimeout(() => this.start(), 300);
  }

  inspectModel(filePath: string): Promise<ModelInspectResult> {
    const requestId = `inspect-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pendingInspect.delete(requestId);
        resolve({ requestId, success: false, error: 'Timed out inspecting model on Python worker.' });
      }, 25000);

      this.pendingInspect.set(requestId, { resolve, timer });
      const ok = this.sendCommand('CMD_INSPECT_MODEL', { requestId, filePath });
      if (!ok) {
        clearTimeout(timer);
        this.pendingInspect.delete(requestId);
        resolve({ requestId, success: false, error: 'Internal Python worker is offline.' });
      }
    });
  }

  profileNsight(
    workspaceId: string,
    slug: string,
    profilesDir: string,
    graph?: unknown,
    executionOrder?: string[],
  ): Promise<NsightProfileResult> {
    const requestId = `nsys-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pendingNsight.delete(requestId);
        resolve({
          requestId,
          success: false,
          error: 'Timed out waiting for Nsight Systems (nsys) trace capture.',
        });
      }, 65000);

      this.pendingNsight.set(requestId, { resolve, timer });
      const ok = this.sendCommand('CMD_PROFILE_NSIGHT', {
        requestId,
        workspaceId,
        slug,
        profilesDir,
        graph,
        executionOrder,
      });
      if (!ok) {
        clearTimeout(timer);
        this.pendingNsight.delete(requestId);
        resolve({
          requestId,
          success: false,
          error: 'Internal Python worker process is offline.',
        });
      }
    });
  }

  private handleWorkerLine(line: string): void {
    if (!line.trim()) return;
    try {
      const msg = JSON.parse(line) as { type: string; payload: Record<string, unknown> };
      const p = msg.payload;

      if (msg.type === 'WORKER_REGISTER') {
        const updated = store.updateWorker({
          pid: Number(p['pid'] || 0) || null,
          name: 'Local Worker',
          gpuModel: String(p['gpuModel'] || 'No NVIDIA GPU'),
          cudaVersion: String(p['cudaVersion'] || 'Unavailable'),
          driverVersion: String(p['driverVersion'] || 'Unavailable'),
          vramTotalGb: Number(p['vramTotalGb'] || 0),
          vramUsedGb: Number(p['vramUsedGb'] || 0),
          smCount: Number(p['smCount'] || 0),
          status: (p['status'] as 'connected' | 'no-gpu' | 'offline') || 'no-gpu',
          mode: (p['mode'] as 'gpu-live' | 'no-gpu' | 'offline') || 'no-gpu',
          capabilities: p['capabilities'] as WorkerCapabilities,
        });
        this.broadcast('WORKER_STATUS', updated);
      } else if (msg.type === 'TELEMETRY_TICK') {
        if (!this.profilingActive) return;
        const next = store.ingestTelemetry(p as Partial<TelemetrySnapshot>);
        store.updateWorker({
          vramUsedGb: next.vramUsedGb ?? 0,
          fps: next.fps ?? 0,
        });
        this.broadcast('TELEMETRY_TICK', next);
      } else if (msg.type === 'LOG_EVENT') {
        const entry = store.addLog({
          level: (p['level'] as 'INFO' | 'WARN' | 'ERROR' | 'DEBUG') || 'INFO',
          source: (p['source'] as 'Python Worker') || 'Python Worker',
          message: String(p['message'] || ''),
        });
        this.broadcast('LOG_EVENT', entry);
      } else if (msg.type === 'CUDA_COMPILE_RESULT') {
        const res = p as unknown as CudaCompileResult;
        const pending = this.pendingCuda.get(res.requestId);
        if (pending) {
          clearTimeout(pending.timer);
          this.pendingCuda.delete(res.requestId);
          pending.resolve(res);
        }
      } else if (msg.type === 'BUILD_TRT_PROGRESS') {
        if (p['done'] && !p['error'] && p['modelId'] && p['enginePath']) {
          const rawPrec = String(p['precision'] || 'FP16');
          const prec: 'FP32' | 'FP16' | 'INT8' =
            rawPrec === 'FP32' || rawPrec === 'INT8' ? rawPrec : 'FP16';
          const modelId = String(p['modelId']);
          const enginePath = String(p['enginePath']);

          if (rustfsService.isConfigured() && fs.existsSync(enginePath)) {
            const engineKey = rustfsService.sanitizeObjectKey('engines', path.basename(enginePath));
            rustfsService
              .uploadFile(engineKey, enginePath, 'application/octet-stream')
              .then(async (uploaded) => {
                await store.updateModelEngine(modelId, prec, enginePath, uploaded.key);
                const log = store.addLog({
                  level: 'INFO',
                  source: 'Express BE',
                  message: `Uploaded TensorRT engine to RustFS (${uploaded.bucket}/${uploaded.key})`,
                });
                this.broadcast('LOG_EVENT', log);
                this.broadcast('BUILD_TRT_PROGRESS', {
                  ...p,
                  engineObjectKey: uploaded.key,
                });
              })
              .catch((err: Error) => {
                store.updateModelEngine(modelId, prec, enginePath).catch(() => {});
                const log = store.addLog({
                  level: 'WARN',
                  source: 'Express BE',
                  message: `Engine built locally; RustFS upload failed: ${err.message}`,
                });
                this.broadcast('LOG_EVENT', log);
                this.broadcast('BUILD_TRT_PROGRESS', p);
              });
            return;
          }

          store.updateModelEngine(modelId, prec, enginePath).catch(() => {});
        }
        this.broadcast('BUILD_TRT_PROGRESS', p);
      } else if (msg.type === 'PIPELINE_STATUS' || msg.type === 'PIPELINE_STATS') {
        const wsId = String(p['workspaceId'] || '');
        if (wsId && msg.type === 'PIPELINE_STATUS') {
          const running = Boolean(p['running']);
          const hasErr = Boolean(p['error']);
          if (!running) {
            this.latestEgressFrames.delete(wsId);
          }
          store
            .updateWorkspace(wsId, { status: hasErr ? 'Error' : running ? 'Active' : 'Idle' })
            .catch(() => {});
        }
        if (wsId && msg.type === 'PIPELINE_STATS') {
          store
            .updateWorkspace(wsId, {
              latencyMs: typeof p['latencyMs'] === 'number' ? p['latencyMs'] : null,
              fps: typeof p['fps'] === 'number' ? p['fps'] : null,
            })
            .catch(() => {});
        }
        this.broadcast(msg.type, p);
      } else if (msg.type === 'EGRESS_FRAME') {
        const wsId = String(p['workspaceId'] || '');
        const b64 = String(p['jpegBase64'] || '');
        if (wsId && b64) {
          const jpgBuf = Buffer.from(b64, 'base64');
          this.latestEgressFrames.set(wsId, jpgBuf);
          const subs = this.egressSubscribers.get(wsId);
          if (subs) {
            for (const cb of subs) {
              cb(jpgBuf);
            }
          }
        }
      } else if (msg.type === 'NODE_DEBUG_SNAPSHOT') {
        this.broadcast('NODE_DEBUG_SNAPSHOT', p);
      } else if (msg.type === 'NSIGHT_PROFILE_PROGRESS') {
        this.broadcast('NSIGHT_PROFILE_PROGRESS', p);
      } else if (msg.type === 'NSIGHT_PROFILE_RESULT') {
        const res = p as unknown as NsightProfileResult;
        const pending = this.pendingNsight.get(res.requestId);
        if (pending) {
          clearTimeout(pending.timer);
          this.pendingNsight.delete(res.requestId);
          pending.resolve(res);
        }
      } else if (msg.type === 'RTSP_EGRESS_STATUS') {
        const status = p as unknown as RtspEgressStatus;
        this.rtspEgress = status;
        this.broadcast('RTSP_EGRESS_STATUS', status);
      } else if (msg.type === 'MODEL_INSPECT_RESULT') {
        const res = p as unknown as ModelInspectResult;
        const pending = this.pendingInspect.get(res.requestId);
        if (pending) {
          clearTimeout(pending.timer);
          this.pendingInspect.delete(res.requestId);
          pending.resolve(res);
        }
      }
    } catch {
      // Non-JSON line from stdout
    }
  }
}

export const workerManager = new InternalWorkerManager();
