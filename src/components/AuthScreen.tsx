import React, { useState } from 'react';
import { Lock, Mail, User, AlertCircle } from 'lucide-react';
import type { UserProfile } from '../types/studio';

interface AuthScreenProps {
  onAuthenticated: (token: string, user: UserProfile) => void;
}

export const AuthScreen: React.FC<AuthScreenProps> = ({ onAuthenticated }) => {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (mode === 'register') {
      if (name.trim().length < 2) {
        setError('Name must be at least 2 characters.');
        return;
      }
      if (password.length < 8) {
        setError('Password must be at least 8 characters long.');
        return;
      }
      if (password !== confirmPassword) {
        setError('Password and Confirm Password do not match.');
        return;
      }
    }

    setSubmitting(true);
    try {
      const endpoint = mode === 'login' ? '/api/auth/login' : '/api/auth/register';
      const body =
        mode === 'login'
          ? { email: email.trim(), password }
          : { name: name.trim(), email: email.trim(), password, confirmPassword };

      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = (await res.json()) as {
        token?: string;
        user?: UserProfile;
        error?: string;
      };
      if (!res.ok || !data.token || !data.user) {
        setError(data.error || 'Authentication failed.');
        return;
      }
      onAuthenticated(data.token, data.user);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen w-screen bg-[#F3F4F6] text-[#0F1115] flex items-center justify-center p-4">
      <div className="w-full max-w-[420px] bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg overflow-hidden">
        {/* Brand Header */}
        <div className="px-6 py-5 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center gap-3">
          <div className="w-9 h-9 rounded-md bg-[#EBF5FF] border border-[#0078D4]/30 flex items-center justify-center shrink-0">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <polygon
                points="12,2 21,7 21,17 12,22 3,17 3,7"
                stroke="#0078D4"
                strokeWidth="2"
                fill="#0078D4"
                fillOpacity="0.16"
              />
              <circle cx="12" cy="12" r="3" fill="#0078D4" />
            </svg>
          </div>
          <div>
            <div className="text-[16px] font-semibold tracking-tight text-[#0F1115]">
              TensorStreamer
            </div>
            <div className="text-[11.5px] text-[#5C6A79]">
              CUDA • TensorRT • DeepStream Visual IDE
            </div>
          </div>
        </div>

        {/* Mode Switch Tabs */}
        <div className="grid grid-cols-2 border-b border-[#E2E8F0] bg-[#F8FAFC]">
          <button
            type="button"
            onClick={() => {
              setMode('login');
              setError(null);
            }}
            className={`py-2.5 text-[12.5px] font-medium border-b-2 transition-colors ${
              mode === 'login'
                ? 'text-[#0078D4] border-[#0078D4] bg-[#FFFFFF]'
                : 'text-[#5C6A79] border-transparent hover:text-[#0F1115]'
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('register');
              setError(null);
            }}
            className={`py-2.5 text-[12.5px] font-medium border-b-2 transition-colors ${
              mode === 'register'
                ? 'text-[#0078D4] border-[#0078D4] bg-[#FFFFFF]'
                : 'text-[#5C6A79] border-transparent hover:text-[#0F1115]'
            }`}
          >
            Register Account
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4">
          {error && (
            <div className="p-2.5 bg-[#FDE7E9] border border-[#F5B7BC] rounded-md text-[12px] text-[#A80000] flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {mode === 'register' && (
            <div>
              <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
                Full Name
              </label>
              <div className="relative">
                <User className="w-4 h-4 text-[#8B949E] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Enter your name"
                  className="w-full h-9 pl-9 pr-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
              </div>
            </div>
          )}

          <div>
            <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
              Email Address
            </label>
            <div className="relative">
              <Mail className="w-4 h-4 text-[#8B949E] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@domain.com"
                className="w-full h-9 pl-9 pr-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
              />
            </div>
          </div>

          <div>
            <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
              Password {mode === 'register' && <span className="text-[#5C6A79]">(min 8 chars)</span>}
            </label>
            <div className="relative">
              <Lock className="w-4 h-4 text-[#8B949E] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="password"
                required
                minLength={mode === 'register' ? 8 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full h-9 pl-9 pr-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
              />
            </div>
          </div>

          {mode === 'register' && (
            <div>
              <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
                Confirm Password
              </label>
              <div className="relative">
                <Lock className="w-4 h-4 text-[#8B949E] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  required
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full h-9 pl-9 pr-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full h-9 mt-2 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-60 text-white text-[12.5px] font-medium rounded-md transition-colors"
          >
            {submitting
              ? mode === 'login'
                ? 'Signing in...'
                : 'Creating account...'
              : mode === 'login'
                ? 'Sign In to Studio'
                : 'Create Account & Continue'}
          </button>
        </form>
      </div>
    </div>
  );
};
