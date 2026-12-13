import { defineConfig } from 'drizzle-kit';
import * as dotenv from 'dotenv';

dotenv.config();

const host = process.env['DB_HOST'];
const port = Number(process.env['DB_PORT'] || 5432);
const user = process.env['DB_USER'];
const password = process.env['DB_PASSWORD'] || '';
const database = process.env['DB_NAME'];

if (!host) throw new Error('DB_HOST must be set in environment variables.');
if (!user) throw new Error('DB_USER must be set in environment variables.');
if (!database) throw new Error('DB_NAME must be set in environment variables.');

export default defineConfig({
  schema: './src/db/schema.ts',
  out: './drizzle',
  dialect: 'postgresql',
  schemaFilter: ['tensorstreamer'],
  dbCredentials: {
    host,
    port,
    user,
    password,
    database,
    ssl: false,
  },
  verbose: true,
});
