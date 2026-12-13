import { desc, eq } from 'drizzle-orm';
import { getDb, isPostgresConfigured } from '../src/db/index.ts';
import {
  models,
  profilingRuns,
  systemLogs,
  users,
  workers,
  workspaces,
} from '../src/db/schema.ts';
import { rustfsService } from './rustfs.ts';
import type {
  ModelArtifact,
  NsightStreamEvent,
  ProfilingRunItem,
  SystemLogEntry,
  SystemStatusInfo,
  TelemetrySnapshot,
  UserProfile,
  WorkerInfo,
  WorkspaceItem,
} from '../src/types/studio.ts';

export interface StoredUser extends UserProfile {
  passwordHash: string;
}

class StudioStore {
  private worker: WorkerInfo = {
    id: 'local-python-worker',
    pid: null,
    name: 'Local Worker (Starting)',
    gpuModel: 'Probing...',
    cudaVersion: 'Unavailable',
    driverVersion: 'Unavailable',
    vramTotalGb: 0,
    vramUsedGb: 0,
    smCount: 0,
    status: 'offline',
    fps: 0,
    mode: 'offline',
    capabilities: {
      hasGpu: false,
      nvml: false,
      cuda: false,
      nvrtc: false,
      tensorrt: false,
      trtexec: false,
      deepstream: false,
      nsight: false,
      onnx: false,
      torch: false,
      details: {},
    },
  };

  private telemetry: TelemetrySnapshot = {
    timestamp: Date.now(),
    hasGpu: false,
    gpuUtilization: null,
    smActive: null,
    smTotal: null,
    peakGpuUtil: null,
    vramUsedGb: null,
    vramTotalGb: null,
    nvmmUsedGb: null,
    smWarpOccupancy: null,
    warpsPerSm: null,
    peakWarpOccupancy: null,
    tensorCoreActivity: null,
    pcieH2dGbs: null,
    pcieD2hGbs: null,
    gpuTempC: null,
    gpuPowerW: null,
    nvmmPoolUsedGb: null,
    nvmmPoolTotalGb: null,
    nvmmCacheHitRate: null,
    fps: null,
    latencyMs: null,
    gpuUtilHistory: [],
    warpHistory: [],
    tensorCoreHistory: [],
    pcieH2dHistory: [],
    pcieD2hHistory: [],
    tempHistory: [],
    powerHistory: [],
    streamEvents: [],
  };

  // Unseeded stores used only when PostgreSQL is not configured
  private usersMem: StoredUser[] = [];
  private workspacesMem: WorkspaceItem[] = [];
  private modelsMem: ModelArtifact[] = [];
  private profilingRunsMem: ProfilingRunItem[] = [];
  private logsMem: SystemLogEntry[] = [];
  private nextLogId = 1;
  private nextRunId = 1;

  private dbConnected = false;
  private dbLastError: string | null = isPostgresConfigured()
    ? null
    : 'DB_HOST / DB_USER / DB_NAME not configured (running with local runtime memory)';

  async createUser(input: {
    id: string;
    name: string;
    email: string;
    passwordHash: string;
  }): Promise<StoredUser> {
    const normalizedEmail = input.email.trim().toLowerCase();
    const record: StoredUser = {
      id: input.id,
      name: input.name.trim(),
      email: normalizedEmail,
      passwordHash: input.passwordHash,
      createdAt: new Date().toISOString(),
    };
    const db = getDb();
    if (db) {
      try {
        await db.insert(users).values({
          id: record.id,
          name: record.name,
          email: record.email,
          passwordHash: record.passwordHash,
        });
        this.dbConnected = true;
        this.dbLastError = null;
        return record;
      } catch (err) {
        const msg = (err as Error).message;
        if (msg.toLowerCase().includes('unique') || msg.toLowerCase().includes('duplicate')) {
          throw new Error('An account with this email already exists.');
        }
        this.dbConnected = false;
        this.dbLastError = msg;
      }
    }
    if (this.usersMem.some((u) => u.email === normalizedEmail)) {
      throw new Error('An account with this email already exists.');
    }
    this.usersMem.push(record);
    return record;
  }

  async findUserByEmail(email: string): Promise<StoredUser | undefined> {
    const normalized = email.trim().toLowerCase();
    const db = getDb();
    if (db) {
      try {
        const rows = await db.select().from(users).where(eq(users.email, normalized)).limit(1);
        this.dbConnected = true;
        this.dbLastError = null;
        if (rows[0]) {
          return {
            id: rows[0].id,
            name: rows[0].name,
            email: rows[0].email,
            passwordHash: rows[0].passwordHash,
            createdAt: rows[0].createdAt.toISOString(),
          };
        }
        return undefined;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    return this.usersMem.find((u) => u.email === normalized);
  }

  async findUserById(id: string): Promise<StoredUser | undefined> {
    const db = getDb();
    if (db) {
      try {
        const rows = await db.select().from(users).where(eq(users.id, id)).limit(1);
        this.dbConnected = true;
        this.dbLastError = null;
        if (rows[0]) {
          return {
            id: rows[0].id,
            name: rows[0].name,
            email: rows[0].email,
            passwordHash: rows[0].passwordHash,
            createdAt: rows[0].createdAt.toISOString(),
          };
        }
        return undefined;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    return this.usersMem.find((u) => u.id === id);
  }

  getSystemStatus(): SystemStatusInfo {
    const rustfs = rustfsService.getStatus();
    return {
      databaseConnected: this.dbConnected,
      databaseMode: this.dbConnected ? 'postgresql' : 'memory-fallback',
      databaseError: this.dbLastError,
      workerPid: this.worker.pid,
      workerConnected: this.worker.status !== 'offline',
      rustfsConfigured: rustfs.configured,
      rustfsConnected: rustfs.connected,
      rustfsBucket: rustfs.bucket,
      rustfsEndpoint: rustfs.endpoint,
      rustfsError: rustfs.error,
    };
  }

  getWorker(): WorkerInfo {
    return this.worker;
  }

  updateWorker(partial: Partial<WorkerInfo>): WorkerInfo {
    this.worker = { ...this.worker, ...partial };
    const db = getDb();
    if (db) {
      db.insert(workers)
        .values({
          id: this.worker.id,
          name: this.worker.name,
          gpuModel: this.worker.gpuModel,
          cudaVersion: this.worker.cudaVersion,
          driverVersion: this.worker.driverVersion,
          vramTotalGb: this.worker.vramTotalGb,
          vramUsedGb: this.worker.vramUsedGb,
          smCount: this.worker.smCount,
          status: this.worker.status,
          fps: this.worker.fps,
          capabilitiesJson: this.worker.capabilities as unknown as Record<string, unknown>,
        })
        .onConflictDoUpdate({
          target: workers.id,
          set: {
            gpuModel: this.worker.gpuModel,
            cudaVersion: this.worker.cudaVersion,
            driverVersion: this.worker.driverVersion,
            vramTotalGb: this.worker.vramTotalGb,
            vramUsedGb: this.worker.vramUsedGb,
            smCount: this.worker.smCount,
            status: this.worker.status,
            fps: this.worker.fps,
            capabilitiesJson: this.worker.capabilities as unknown as Record<string, unknown>,
            lastHeartbeat: new Date(),
          },
        })
        .then(() => {
          this.dbConnected = true;
          this.dbLastError = null;
        })
        .catch((err: Error) => {
          this.dbConnected = false;
          this.dbLastError = err.message;
        });
    }
    return this.worker;
  }

  async listWorkspaces(ownerId?: string): Promise<WorkspaceItem[]> {
    const db = getDb();
    if (db) {
      try {
        const rows = ownerId
          ? await db
              .select()
              .from(workspaces)
              .where(eq(workspaces.ownerId, ownerId))
              .orderBy(desc(workspaces.updatedAt))
          : await db.select().from(workspaces).orderBy(desc(workspaces.updatedAt));
        this.dbConnected = true;
        this.dbLastError = null;
        return rows.map((r) => ({
          id: r.id,
          ownerId: r.ownerId || undefined,
          slug: r.slug,
          title: r.title,
          description: r.description,
          category: r.category as WorkspaceItem['category'],
          status: r.status as WorkspaceItem['status'],
          deployed: r.deployed,
          tags: r.tags,
          miniPipeline: r.miniPipeline,
          latencyMs: r.latencyMs,
          fps: r.fps,
          smOccupancy: r.smOccupancy,
          vramGb: r.vramGb,
          updatedAt: r.updatedAt.toISOString(),
          graph: r.graphJson as unknown as WorkspaceItem['graph'],
        }));
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    return ownerId ? this.workspacesMem.filter((w) => w.ownerId === ownerId) : this.workspacesMem;
  }

  async getWorkspace(id: string, ownerId?: string): Promise<WorkspaceItem | undefined> {
    const all = await this.listWorkspaces(ownerId);
    return all.find((w) => w.id === id || w.slug === id);
  }

  async createWorkspace(input: {
    ownerId?: string;
    title: string;
    description: string;
    category: WorkspaceItem['category'];
    tags?: string[];
    graph?: WorkspaceItem['graph'];
  }): Promise<WorkspaceItem> {
    const id = `ws-${Date.now()}`;
    const baseSlug = input.title.replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_|_$/g, '') || id;
    const slug = `${baseSlug}_${Date.now().toString().slice(-4)}`;
    const graph = input.graph ?? { nodes: [], edges: [] };
    const miniPipeline = graph.nodes.map((n) => n.data.label);

    const item: WorkspaceItem = {
      id,
      ownerId: input.ownerId,
      slug,
      title: input.title,
      description: input.description,
      category: input.category,
      status: 'Idle',
      deployed: false,
      tags: input.tags && input.tags.length > 0 ? input.tags : [input.category],
      miniPipeline,
      latencyMs: null,
      fps: null,
      smOccupancy: null,
      vramGb: null,
      updatedAt: new Date().toISOString(),
      graph,
    };

    const db = getDb();
    if (db) {
      try {
        await db.insert(workspaces).values({
          id: item.id,
          ownerId: item.ownerId ?? null,
          slug: item.slug,
          title: item.title,
          description: item.description,
          category: item.category,
          status: item.status,
          deployed: item.deployed,
          tags: item.tags,
          miniPipeline: item.miniPipeline,
          latencyMs: null,
          fps: null,
          smOccupancy: null,
          vramGb: null,
          graphJson: item.graph as unknown as Record<string, unknown>,
        });
        this.dbConnected = true;
        this.dbLastError = null;
        return item;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    this.workspacesMem.unshift(item);
    return item;
  }

  async updateWorkspace(id: string, patch: Partial<WorkspaceItem>): Promise<WorkspaceItem | undefined> {
    const current = await this.getWorkspace(id);
    if (!current) return undefined;

    const nextGraph = patch.graph ?? current.graph;
    const nextMini = nextGraph.nodes.map((n) => n.data.label);

    const updated: WorkspaceItem = {
      ...current,
      ...patch,
      miniPipeline: nextMini,
      updatedAt: new Date().toISOString(),
    };

    const db = getDb();
    if (db) {
      try {
        await db
          .update(workspaces)
          .set({
            title: updated.title,
            description: updated.description,
            status: updated.status,
            deployed: updated.deployed,
            tags: updated.tags,
            miniPipeline: updated.miniPipeline,
            latencyMs: updated.latencyMs,
            fps: updated.fps,
            smOccupancy: updated.smOccupancy,
            vramGb: updated.vramGb,
            graphJson: updated.graph as unknown as Record<string, unknown>,
            updatedAt: new Date(),
          })
          .where(eq(workspaces.id, id));
        this.dbConnected = true;
        this.dbLastError = null;
        return updated;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }

    const idx = this.workspacesMem.findIndex((w) => w.id === id);
    if (idx !== -1) this.workspacesMem[idx] = updated;
    return updated;
  }

  async deleteWorkspace(id: string): Promise<boolean> {
    const db = getDb();
    if (db) {
      try {
        await db.delete(workspaces).where(eq(workspaces.id, id));
        this.dbConnected = true;
        this.dbLastError = null;
        return true;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    const before = this.workspacesMem.length;
    this.workspacesMem = this.workspacesMem.filter((w) => w.id !== id);
    return this.workspacesMem.length < before;
  }

  async cloneWorkspace(id: string, ownerId?: string): Promise<WorkspaceItem | undefined> {
    const source = await this.getWorkspace(id, ownerId);
    if (!source) return undefined;
    return this.createWorkspace({
      ownerId: ownerId ?? source.ownerId,
      title: `${source.title} (Copy)`,
      description: source.description,
      category: source.category,
      tags: [...source.tags],
      graph: structuredClone(source.graph),
    });
  }

  async listModels(): Promise<ModelArtifact[]> {
    const db = getDb();
    if (db) {
      try {
        const rows = await db.select().from(models).orderBy(desc(models.createdAt));
        this.dbConnected = true;
        this.dbLastError = null;
        return rows.map((r) => ({
          id: r.id,
          name: r.name,
          filename: r.filename,
          filePath: r.filePath,
          storageBackend: (r.storageBackend === 'rustfs' ? 'rustfs' : 'local') as 'rustfs' | 'local',
          objectKey: r.objectKey,
          engineObjectKey: r.engineObjectKey,
          sizeMb: r.sizeMb,
          framework: r.framework,
          precision: r.precision as ModelArtifact['precision'],
          inputShape: r.inputShape,
          fusibleLayers: r.fusibleLayers,
          totalLayers: r.totalLayers,
          enginePath: r.enginePath,
          layers: r.layersJson as unknown as ModelArtifact['layers'],
          edges: r.edgesJson as unknown as ModelArtifact['edges'],
        }));
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    return this.modelsMem;
  }

  async saveModel(model: ModelArtifact): Promise<ModelArtifact> {
    const db = getDb();
    if (db) {
      try {
        await db.insert(models).values({
          id: model.id,
          name: model.name,
          filename: model.filename,
          filePath: model.filePath,
          storageBackend: model.storageBackend || 'local',
          objectKey: model.objectKey ?? null,
          engineObjectKey: model.engineObjectKey ?? null,
          sizeMb: model.sizeMb,
          framework: model.framework,
          precision: model.precision,
          inputShape: model.inputShape,
          fusibleLayers: model.fusibleLayers,
          totalLayers: model.totalLayers,
          layersJson: model.layers as unknown as Array<Record<string, unknown>>,
          edgesJson: model.edges as unknown as Array<Record<string, unknown>>,
          enginePath: model.enginePath,
        });
        this.dbConnected = true;
        this.dbLastError = null;
        return model;
      } catch (err) {
        this.dbConnected = false;
        this.dbLastError = (err as Error).message;
      }
    }
    this.modelsMem.unshift(model);
    return model;
  }

  async updateModelEngine(
    id: string,
    precision: 'FP32' | 'FP16' | 'INT8',
    enginePath: string,
    engineObjectKey?: string | null,
  ): Promise<void> {
    const db = getDb();
    if (db) {
      try {
        await db
          .update(models)
          .set({
            precision,
            enginePath,
            ...(engineObjectKey !== undefined ? { engineObjectKey } : {}),
          })
          .where(eq(models.id, id));
        this.dbConnected = true;
        return;
      } catch (err) {
        this.dbLastError = (err as Error).message;
      }
    }
    const m = this.modelsMem.find((x) => x.id === id);
    if (m) {
      m.precision = precision;
      m.enginePath = enginePath;
      if (engineObjectKey !== undefined) {
        m.engineObjectKey = engineObjectKey;
      }
    }
  }

  getTelemetry(): TelemetrySnapshot {
    return this.telemetry;
  }

  ingestTelemetry(raw: Partial<TelemetrySnapshot>): TelemetrySnapshot {
    const prev = this.telemetry;
    const appendHist = (arr: number[], v: number | null | undefined) => {
      if (v === null || v === undefined || Number.isNaN(v)) return arr;
      return [...arr, v].slice(-20);
    };

    const next: TelemetrySnapshot = {
      ...prev,
      ...raw,
      timestamp: Date.now(),
      peakGpuUtil:
        raw.gpuUtilization !== null && raw.gpuUtilization !== undefined
          ? Math.max(prev.peakGpuUtil ?? 0, raw.gpuUtilization)
          : prev.peakGpuUtil,
      peakWarpOccupancy:
        raw.smWarpOccupancy !== null && raw.smWarpOccupancy !== undefined
          ? Math.max(prev.peakWarpOccupancy ?? 0, raw.smWarpOccupancy)
          : prev.peakWarpOccupancy,
      gpuUtilHistory: appendHist(prev.gpuUtilHistory, raw.gpuUtilization),
      warpHistory: appendHist(prev.warpHistory, raw.smWarpOccupancy),
      tensorCoreHistory: appendHist(prev.tensorCoreHistory, raw.tensorCoreActivity),
      pcieH2dHistory: appendHist(prev.pcieH2dHistory, raw.pcieH2dGbs),
      pcieD2hHistory: appendHist(prev.pcieD2hHistory, raw.pcieD2hGbs),
      tempHistory: appendHist(prev.tempHistory, raw.gpuTempC),
      powerHistory: appendHist(prev.powerHistory, raw.gpuPowerW),
      streamEvents: raw.streamEvents ?? prev.streamEvents,
    };
    this.telemetry = next;
    return next;
  }

  async saveProfilingRun(run: {
    workspaceId: string;
    durationMs: number;
    fps: number;
    smOccupancy: number;
    tensorCoreUtil: number;
    timeline: NsightStreamEvent[];
    nsysReportPath: string | null;
    nsysObjectKey?: string | null;
  }): Promise<ProfilingRunItem> {
    const db = getDb();
    if (db) {
      try {
        const [inserted] = await db
          .insert(profilingRuns)
          .values({
            workspaceId: run.workspaceId,
            workerId: this.worker.id,
            durationMs: run.durationMs,
            fps: run.fps,
            smOccupancy: run.smOccupancy,
            tensorCoreUtil: run.tensorCoreUtil,
            timelineJson: run.timeline as unknown as Array<Record<string, unknown>>,
            nsysReportPath: run.nsysReportPath,
            nsysObjectKey: run.nsysObjectKey ?? null,
          })
          .returning();
        this.dbConnected = true;
        return {
          id: inserted.id,
          workspaceId: inserted.workspaceId,
          workerId: inserted.workerId,
          durationMs: inserted.durationMs,
          fps: inserted.fps,
          smOccupancy: inserted.smOccupancy,
          tensorCoreUtil: inserted.tensorCoreUtil,
          timeline: run.timeline,
          nsysReportPath: inserted.nsysReportPath,
          nsysObjectKey: inserted.nsysObjectKey,
          createdAt: inserted.createdAt.toISOString(),
        };
      } catch (err) {
        this.dbLastError = (err as Error).message;
      }
    }

    const memRun: ProfilingRunItem = {
      id: this.nextRunId++,
      workspaceId: run.workspaceId,
      workerId: this.worker.id,
      durationMs: run.durationMs,
      fps: run.fps,
      smOccupancy: run.smOccupancy,
      tensorCoreUtil: run.tensorCoreUtil,
      timeline: run.timeline,
      nsysReportPath: run.nsysReportPath,
      nsysObjectKey: run.nsysObjectKey ?? null,
      createdAt: new Date().toISOString(),
    };
    this.profilingRunsMem.unshift(memRun);
    return memRun;
  }

  async listProfilingRuns(workspaceId?: string): Promise<ProfilingRunItem[]> {
    const db = getDb();
    if (db) {
      try {
        const rows = workspaceId
          ? await db
              .select()
              .from(profilingRuns)
              .where(eq(profilingRuns.workspaceId, workspaceId))
              .orderBy(desc(profilingRuns.createdAt))
              .limit(25)
          : await db.select().from(profilingRuns).orderBy(desc(profilingRuns.createdAt)).limit(25);
        this.dbConnected = true;
        return rows.map((r) => ({
          id: r.id,
          workspaceId: r.workspaceId,
          workerId: r.workerId,
          durationMs: r.durationMs,
          fps: r.fps,
          smOccupancy: r.smOccupancy,
          tensorCoreUtil: r.tensorCoreUtil,
          timeline: r.timelineJson as unknown as NsightStreamEvent[],
          nsysReportPath: r.nsysReportPath,
          nsysObjectKey: r.nsysObjectKey,
          createdAt: r.createdAt.toISOString(),
        }));
      } catch (err) {
        this.dbLastError = (err as Error).message;
      }
    }
    return workspaceId
      ? this.profilingRunsMem.filter((r) => r.workspaceId === workspaceId)
      : this.profilingRunsMem;
  }

  async listLogs(): Promise<SystemLogEntry[]> {
    const db = getDb();
    if (db) {
      try {
        const rows = await db
          .select()
          .from(systemLogs)
          .orderBy(desc(systemLogs.id))
          .limit(200);
        this.dbConnected = true;
        if (rows.length > 0 || this.logsMem.length === 0) {
          return rows.map((r) => ({
            id: r.id,
            timestampStr: r.timestampStr,
            level: r.level as SystemLogEntry['level'],
            source: r.source as SystemLogEntry['source'],
            message: r.message,
          }));
        }
      } catch (err) {
        this.dbLastError = (err as Error).message;
      }
    }
    return this.logsMem;
  }

  addLog(entry: Omit<SystemLogEntry, 'id' | 'timestampStr'>): SystemLogEntry {
    const now = new Date();
    const pad = (n: number, len = 2) => String(n).padStart(len, '0');
    const ts = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}.${pad(now.getMilliseconds(), 3)}`;
    const full: SystemLogEntry = {
      id: this.nextLogId++,
      timestampStr: ts,
      level: entry.level,
      source: entry.source,
      message: entry.message,
    };
    this.logsMem.unshift(full);
    if (this.logsMem.length > 250) {
      this.logsMem = this.logsMem.slice(0, 250);
    }

    const db = getDb();
    if (db) {
      db.insert(systemLogs)
        .values({
          timestampStr: full.timestampStr,
          level: full.level,
          source: full.source,
          message: full.message,
        })
        .catch(() => {});
    }
    return full;
  }

  async clearLogs(): Promise<void> {
    this.logsMem = [];
    const db = getDb();
    if (db) {
      try {
        await db.delete(systemLogs);
      } catch {
        // Ignore
      }
    }
  }
}

export const store = new StudioStore();
