import { drizzle, type NodePgDatabase } from 'drizzle-orm/node-postgres';
import { Pool } from 'pg';
import * as schema from './schema.ts';

declare global {
  var _tvPostgresPool: Pool | undefined;
}

export function isPostgresConfigured(): boolean {
  const host = process.env['DB_HOST'];
  const user = process.env['DB_USER'];
  const dbName = process.env['DB_NAME'];
  return Boolean(
    host &&
      host.trim().length > 0 &&
      user &&
      user.trim().length > 0 &&
      dbName &&
      dbName.trim().length > 0,
  );
}

let cachedDb: NodePgDatabase<typeof schema> | null = null;

export function getDb(): NodePgDatabase<typeof schema> | null {
  if (!isPostgresConfigured()) {
    return null;
  }
  if (!global._tvPostgresPool) {
    global._tvPostgresPool = new Pool({
      host: process.env['DB_HOST'],
      port: Number(process.env['DB_PORT'] || 5432),
      user: process.env['DB_USER'],
      password: process.env['DB_PASSWORD'] || '',
      database: process.env['DB_NAME'],
      max: 10,
      connectionTimeoutMillis: 10000,
    });
    global._tvPostgresPool.on('error', (err) => {
      console.error('[TensorStreamer DB] Idle pool error:', err.message);
    });
  }
  if (!cachedDb) {
    cachedDb = drizzle(global._tvPostgresPool, { schema });
  }
  return cachedDb;
}
