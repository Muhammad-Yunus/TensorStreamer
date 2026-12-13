import crypto from 'crypto';
import type { NextFunction, Request, Response } from 'express';
import { store } from './store.ts';
import type { UserProfile } from '../src/types/studio.ts';

const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const TOKEN_SECRET = process.env['SESSION_SECRET']?.trim() || crypto.randomBytes(32).toString('hex');

const revokedTokens = new Set<string>();

export interface AuthenticatedRequest extends Request {
  user?: UserProfile;
  authToken?: string;
}

export function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

export function verifyPassword(password: string, storedHash: string): boolean {
  const parts = storedHash.split(':');
  if (parts.length !== 2) return false;
  const [salt, expectedHex] = parts;
  if (!salt || !expectedHex) return false;
  const derived = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(expectedHex, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

interface TokenPayload {
  uid: string;
  email: string;
  exp: number;
  jti: string;
}

export function issueSessionToken(user: UserProfile): string {
  const payload: TokenPayload = {
    uid: user.id,
    email: user.email,
    exp: Date.now() + SESSION_TTL_MS,
    jti: crypto.randomBytes(12).toString('hex'),
  };
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', TOKEN_SECRET).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

export function verifySessionToken(token: string): TokenPayload | null {
  if (!token || revokedTokens.has(token)) return null;
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  if (!encoded || !sig) return null;

  const expectedSig = crypto.createHmac('sha256', TOKEN_SECRET).update(encoded).digest();
  let providedSig: Buffer;
  try {
    providedSig = Buffer.from(sig, 'base64url');
  } catch {
    return null;
  }
  if (expectedSig.length !== providedSig.length || !crypto.timingSafeEqual(expectedSig, providedSig)) {
    return null;
  }

  try {
    const parsed = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as TokenPayload;
    if (!parsed.uid || !parsed.exp || parsed.exp < Date.now()) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function revokeSessionToken(token: string): void {
  if (token) revokedTokens.add(token);
}

export function extractBearerToken(req: Request): string | null {
  const header = req.headers.authorization;
  if (!header || !header.startsWith('Bearer ')) return null;
  const token = header.slice('Bearer '.length).trim();
  return token || null;
}

export async function resolveUserFromToken(token: string | null): Promise<UserProfile | null> {
  if (!token) return null;
  const payload = verifySessionToken(token);
  if (!payload) return null;
  const user = await store.findUserById(payload.uid);
  return user ? { id: user.id, name: user.name, email: user.email, createdAt: user.createdAt } : null;
}

export async function requireAuth(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction,
): Promise<void> {
  const token = extractBearerToken(req);
  const user = await resolveUserFromToken(token);
  if (!user) {
    res.status(401).json({ error: 'Authentication required. Please sign in.' });
    return;
  }
  req.user = user;
  req.authToken = token || undefined;
  next();
}

const STREAM_KEY_TTL_MS = 24 * 60 * 60 * 1000;

interface StreamKeyPayload {
  scope: 'egress_stream';
  uid: string;
  wid: string;
  exp: number;
}

export function issueStreamKey(userId: string, workspaceId: string): string {
  const payload: StreamKeyPayload = {
    scope: 'egress_stream',
    uid: userId,
    wid: workspaceId,
    exp: Date.now() + STREAM_KEY_TTL_MS,
  };
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', TOKEN_SECRET).update(`stream:${encoded}`).digest('base64url');
  return `${encoded}.${sig}`;
}

export function verifyStreamKey(streamKey: string, workspaceId: string): boolean {
  if (!streamKey || !workspaceId) return false;
  const parts = streamKey.split('.');
  if (parts.length !== 2) return false;
  const [encoded, sig] = parts;
  if (!encoded || !sig) return false;

  const expectedSig = crypto.createHmac('sha256', TOKEN_SECRET).update(`stream:${encoded}`).digest();
  let providedSig: Buffer;
  try {
    providedSig = Buffer.from(sig, 'base64url');
  } catch {
    return false;
  }
  if (expectedSig.length !== providedSig.length || !crypto.timingSafeEqual(expectedSig, providedSig)) {
    return false;
  }

  try {
    const parsed = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as StreamKeyPayload;
    return (
      parsed.scope === 'egress_stream' &&
      parsed.wid === workspaceId &&
      Boolean(parsed.uid) &&
      typeof parsed.exp === 'number' &&
      parsed.exp > Date.now()
    );
  } catch {
    return false;
  }
}
