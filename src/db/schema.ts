import {
  pgSchema,
  serial,
  text,
  integer,
  doublePrecision,
  boolean,
  jsonb,
  timestamp,
} from 'drizzle-orm/pg-core';

export const tensorstreamerSchema = pgSchema('tensorstreamer');

export const users = tensorstreamerSchema.table('users', {
  id: text('id').primaryKey(),
  name: text('name').notNull(),
  email: text('email').notNull().unique(),
  passwordHash: text('password_hash').notNull(),
  createdAt: timestamp('created_at').defaultNow().notNull(),
});

export const workers = tensorstreamerSchema.table('workers', {
  id: text('id').primaryKey(),
  name: text('name').notNull(),
  gpuModel: text('gpu_model').notNull(),
  cudaVersion: text('cuda_version').notNull(),
  driverVersion: text('driver_version').notNull(),
  vramTotalGb: doublePrecision('vram_total_gb').notNull(),
  vramUsedGb: doublePrecision('vram_used_gb').notNull(),
  smCount: integer('sm_count').notNull(),
  status: text('status').notNull(), // connected | no-gpu | offline
  fps: doublePrecision('fps').notNull().default(0),
  capabilitiesJson: jsonb('capabilities_json').$type<Record<string, unknown>>(),
  lastHeartbeat: timestamp('last_heartbeat').defaultNow(),
});

export const workspaces = tensorstreamerSchema.table('workspaces', {
  id: text('id').primaryKey(),
  ownerId: text('owner_id').references(() => users.id, { onDelete: 'cascade' }),
  slug: text('slug').notNull().unique(),
  title: text('title').notNull(),
  description: text('description').notNull(),
  category: text('category').notNull(),
  status: text('status').notNull().default('Idle'),
  deployed: boolean('deployed').notNull().default(false),
  tags: jsonb('tags').$type<string[]>().notNull(),
  miniPipeline: jsonb('mini_pipeline').$type<string[]>().notNull(),
  latencyMs: doublePrecision('latency_ms'),
  fps: doublePrecision('fps'),
  smOccupancy: doublePrecision('sm_occupancy'),
  vramGb: doublePrecision('vram_gb'),
  graphJson: jsonb('graph_json').$type<Record<string, unknown>>().notNull(),
  updatedAt: timestamp('updated_at').defaultNow().notNull(),
  createdAt: timestamp('created_at').defaultNow().notNull(),
});

export const models = tensorstreamerSchema.table('models', {
  id: text('id').primaryKey(),
  name: text('name').notNull(),
  filename: text('filename').notNull(),
  filePath: text('file_path').notNull(),
  storageBackend: text('storage_backend').notNull().default('local'),
  objectKey: text('object_key'),
  engineObjectKey: text('engine_object_key'),
  sizeMb: doublePrecision('size_mb').notNull(),
  framework: text('framework').notNull(),
  precision: text('precision').notNull(),
  inputShape: text('input_shape').notNull(),
  fusibleLayers: integer('fusible_layers').notNull(),
  totalLayers: integer('total_layers').notNull(),
  layersJson: jsonb('layers_json').$type<Record<string, unknown>[]>().notNull(),
  edgesJson: jsonb('edges_json').$type<Record<string, unknown>[]>().notNull(),
  enginePath: text('engine_path'),
  createdAt: timestamp('created_at').defaultNow().notNull(),
});

export const profilingRuns = tensorstreamerSchema.table('profiling_runs', {
  id: serial('id').primaryKey(),
  workspaceId: text('workspace_id')
    .references(() => workspaces.id, { onDelete: 'cascade' })
    .notNull(),
  workerId: text('worker_id').notNull(),
  durationMs: doublePrecision('duration_ms').notNull(),
  fps: doublePrecision('fps').notNull(),
  smOccupancy: doublePrecision('sm_occupancy').notNull(),
  tensorCoreUtil: doublePrecision('tensor_core_util').notNull(),
  timelineJson: jsonb('timeline_json').$type<Record<string, unknown>[]>().notNull(),
  nsysReportPath: text('nsys_report_path'),
  nsysObjectKey: text('nsys_object_key'),
  createdAt: timestamp('created_at').defaultNow().notNull(),
});

export const systemLogs = tensorstreamerSchema.table('system_logs', {
  id: serial('id').primaryKey(),
  timestampStr: text('timestamp_str').notNull(),
  level: text('level').notNull(),
  source: text('source').notNull(),
  message: text('message').notNull(),
  createdAt: timestamp('created_at').defaultNow().notNull(),
});
