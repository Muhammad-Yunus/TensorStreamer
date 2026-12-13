import fs from 'fs';
import path from 'path';
import { Readable } from 'stream';
import { pipeline } from 'stream/promises';
import {
  CreateBucketCommand,
  DeleteObjectCommand,
  GetObjectCommand,
  HeadBucketCommand,
  ListObjectsV2Command,
  PutObjectCommand,
  S3Client,
} from '@aws-sdk/client-s3';
import type { RustfsObjectItem } from '../src/types/studio.ts';

export interface RustfsStatusInfo {
  configured: boolean;
  connected: boolean;
  bucket: string | null;
  region: string | null;
  endpoint: string | null;
  error: string | null;
}

class RustfsService {
  private client: S3Client | null = null;
  private cachedSignature = '';
  private connected = false;
  private lastError: string | null = null;

  private readEnvConfig() {
    const endpoint = (process.env['RUSTFS_ENDPOINT'] || '').trim();
    const bucket = (process.env['RUSTFS_BUCKET'] || '').trim();
    const region = (process.env['RUSTFS_REGION'] || 'us-east-1').trim();
    const accessKey = (process.env['RUSTFS_ACCESS_KEY'] || '').trim();
    const secretKey = (process.env['RUSTFS_SECRET_KEY'] || '').trim();
    return { endpoint, bucket, region, accessKey, secretKey };
  }

  isConfigured(): boolean {
    const { endpoint, bucket, accessKey, secretKey } = this.readEnvConfig();
    return Boolean(endpoint && bucket && accessKey && secretKey);
  }

  private getClient(): { client: S3Client; bucket: string; region: string; endpoint: string } {
    const { endpoint, bucket, region, accessKey, secretKey } = this.readEnvConfig();
    if (!endpoint || !bucket || !accessKey || !secretKey) {
      throw new Error(
        'RustFS is not configured. Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY, and RUSTFS_SECRET_KEY.',
      );
    }

    let parsed: URL;
    try {
      parsed = new URL(endpoint);
    } catch {
      throw new Error('Invalid RUSTFS_ENDPOINT URL format.');
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error('RUSTFS_ENDPOINT must use http:// or https://.');
    }

    const sig = `${endpoint}|${bucket}|${region}|${accessKey.slice(0, 4)}`;
    if (!this.client || this.cachedSignature !== sig) {
      this.client = new S3Client({
        region: region || 'us-east-1',
        endpoint: parsed.toString().replace(/\/$/, ''),
        forcePathStyle: true,
        credentials: {
          accessKeyId: accessKey,
          secretAccessKey: secretKey,
        },
      });
      this.cachedSignature = sig;
    }

    return { client: this.client, bucket, region, endpoint: parsed.origin };
  }

  getStatus(): RustfsStatusInfo {
    const { endpoint, bucket, region } = this.readEnvConfig();
    if (!this.isConfigured()) {
      return {
        configured: false,
        connected: false,
        bucket: bucket || null,
        region: region || null,
        endpoint: endpoint ? this.safeEndpointOrigin(endpoint) : null,
        error: 'RUSTFS_ENDPOINT / credentials not set (using local disk storage)',
      };
    }
    return {
      configured: true,
      connected: this.connected,
      bucket,
      region,
      endpoint: this.safeEndpointOrigin(endpoint),
      error: this.lastError,
    };
  }

  private safeEndpointOrigin(raw: string): string | null {
    try {
      return new URL(raw).origin;
    } catch {
      return null;
    }
  }

  sanitizeObjectKey(prefix: string, filename: string): string {
    const cleanPrefix = prefix
      .replace(/^\/+|\/+$/g, '')
      .replace(/[^a-zA-Z0-9/_-]/g, '_');
    const cleanFile = path
      .basename(filename)
      .replace(/[^a-zA-Z0-9._-]/g, '_');
    const key = cleanPrefix ? `${cleanPrefix}/${cleanFile}` : cleanFile;
    return this.validateObjectKey(key);
  }

  validateObjectKey(rawKey: string): string {
    const key = rawKey.trim().replace(/^\/+/, '');
    if (!key || key.length > 512) {
      throw new Error('Invalid RustFS object key.');
    }
    if (key.includes('..') || key.includes('\\') || !/^[a-zA-Z0-9._/-]+$/.test(key)) {
      throw new Error('Object key contains disallowed path characters.');
    }
    return key;
  }

  async probeAndEnsureBucket(): Promise<RustfsStatusInfo> {
    if (!this.isConfigured()) {
      this.connected = false;
      this.lastError = 'RUSTFS_ENDPOINT / credentials not set';
      return this.getStatus();
    }

    try {
      const { client, bucket } = this.getClient();
      try {
        await client.send(new HeadBucketCommand({ Bucket: bucket }));
      } catch (err) {
        const statusCode = (err as { $metadata?: { httpStatusCode?: number } })?.$metadata
          ?.httpStatusCode;
        const name = (err as { name?: string })?.name || '';
        if (statusCode === 404 || name === 'NotFound' || name === 'NoSuchBucket') {
          await client.send(new CreateBucketCommand({ Bucket: bucket }));
        } else {
          throw err;
        }
      }
      this.connected = true;
      this.lastError = null;
    } catch (err) {
      this.connected = false;
      this.lastError = (err as Error).message;
    }
    return this.getStatus();
  }

  async uploadBuffer(
    key: string,
    body: Buffer | string,
    contentType = 'application/octet-stream',
  ): Promise<{ key: string; bucket: string; sizeBytes: number; etag?: string }> {
    const safeKey = this.validateObjectKey(key);
    const { client, bucket } = this.getClient();
    const buf = typeof body === 'string' ? Buffer.from(body, 'utf-8') : body;
    try {
      const res = await client.send(
        new PutObjectCommand({
          Bucket: bucket,
          Key: safeKey,
          Body: buf,
          ContentType: contentType,
        }),
      );
      this.connected = true;
      this.lastError = null;
      return {
        key: safeKey,
        bucket,
        sizeBytes: buf.length,
        etag: res.ETag?.replace(/"/g, ''),
      };
    } catch (err) {
      this.connected = false;
      this.lastError = (err as Error).message;
      throw err;
    }
  }

  async uploadFile(
    key: string,
    localFilePath: string,
    contentType = 'application/octet-stream',
  ): Promise<{ key: string; bucket: string; sizeBytes: number; etag?: string }> {
    const safeKey = this.validateObjectKey(key);
    const { client, bucket } = this.getClient();
    const stat = fs.statSync(localFilePath);
    const stream = fs.createReadStream(localFilePath);
    try {
      const res = await client.send(
        new PutObjectCommand({
          Bucket: bucket,
          Key: safeKey,
          Body: stream,
          ContentLength: stat.size,
          ContentType: contentType,
        }),
      );
      this.connected = true;
      this.lastError = null;
      return {
        key: safeKey,
        bucket,
        sizeBytes: stat.size,
        etag: res.ETag?.replace(/"/g, ''),
      };
    } catch (err) {
      this.connected = false;
      this.lastError = (err as Error).message;
      throw err;
    }
  }

  async downloadToFile(key: string, destLocalPath: string): Promise<number> {
    const safeKey = this.validateObjectKey(key);
    const { client, bucket } = this.getClient();
    try {
      const res = await client.send(
        new GetObjectCommand({
          Bucket: bucket,
          Key: safeKey,
        }),
      );
      if (!res.Body) {
        throw new Error(`Empty response body for RustFS key "${safeKey}"`);
      }
      fs.mkdirSync(path.dirname(destLocalPath), { recursive: true });
      const nodeStream =
        res.Body instanceof Readable
          ? res.Body
          : Readable.from(res.Body as AsyncIterable<Uint8Array>);
      await pipeline(nodeStream, fs.createWriteStream(destLocalPath));
      this.connected = true;
      this.lastError = null;
      return fs.statSync(destLocalPath).size;
    } catch (err) {
      this.lastError = (err as Error).message;
      throw err;
    }
  }

  async getObjectStream(key: string): Promise<{
    stream: Readable;
    contentType: string;
    contentLength?: number;
  }> {
    const safeKey = this.validateObjectKey(key);
    const { client, bucket } = this.getClient();
    const res = await client.send(
      new GetObjectCommand({
        Bucket: bucket,
        Key: safeKey,
      }),
    );
    if (!res.Body) {
      throw new Error(`Object "${safeKey}" has no readable body.`);
    }
    const stream =
      res.Body instanceof Readable
        ? res.Body
        : Readable.from(res.Body as AsyncIterable<Uint8Array>);
    this.connected = true;
    this.lastError = null;
    return {
      stream,
      contentType: res.ContentType || 'application/octet-stream',
      contentLength: res.ContentLength,
    };
  }

  async listObjects(prefix?: string): Promise<RustfsObjectItem[]> {
    const { client, bucket } = this.getClient();
    const safePrefix = prefix
      ? prefix.replace(/^\/+/, '').replace(/[^a-zA-Z0-9._/-]/g, '_')
      : undefined;
    try {
      const res = await client.send(
        new ListObjectsV2Command({
          Bucket: bucket,
          Prefix: safePrefix || undefined,
          MaxKeys: 200,
        }),
      );
      this.connected = true;
      this.lastError = null;
      const contents = res.Contents || [];
      return contents
        .filter((item): item is typeof item & { Key: string } => Boolean(item.Key))
        .map((item) => {
          const key = item.Key;
          const sizeBytes = Number(item.Size || 0);
          const slashIdx = key.indexOf('/');
          return {
            key,
            filename: path.basename(key),
            prefix: slashIdx > 0 ? key.slice(0, slashIdx) : 'root',
            sizeBytes,
            sizeMb: Math.round((sizeBytes / (1024 * 1024)) * 100) / 100,
            lastModified: item.LastModified ? item.LastModified.toISOString() : null,
            etag: item.ETag?.replace(/"/g, ''),
          };
        })
        .sort((a, b) => (b.lastModified || '').localeCompare(a.lastModified || ''));
    } catch (err) {
      this.connected = false;
      this.lastError = (err as Error).message;
      throw err;
    }
  }

  async deleteObject(key: string): Promise<void> {
    const safeKey = this.validateObjectKey(key);
    const { client, bucket } = this.getClient();
    await client.send(
      new DeleteObjectCommand({
        Bucket: bucket,
        Key: safeKey,
      }),
    );
    this.connected = true;
    this.lastError = null;
  }
}

export const rustfsService = new RustfsService();
