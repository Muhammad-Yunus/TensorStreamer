import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Cloud, Download, RefreshCw, Search, Trash2, Upload } from 'lucide-react';
import type {
  ProfilingRunItem,
  RustfsObjectItem,
  SystemLogEntry,
  SystemStatusInfo,
  TelemetrySnapshot,
  WorkerInfo,
} from '../types/studio';

interface TelemetryMonitorViewProps {
  telemetry: TelemetrySnapshot | null;
  worker: WorkerInfo | null;
  systemStatus: SystemStatusInfo | null;
  authFetch: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
  logs: SystemLogEntry[];
  profilingRuns: ProfilingRunItem[];
}

function getNsightEventColor(
  color: string | undefined,
  lane: string,
  label = '',
): string {
  if (color === 'cyan') return '#0284C7';
  if (color === 'emerald') return '#107C41';
  if (color === 'amber') return '#D97706';
  if (color === 'orange') return '#D83B01';
  if (color === 'blue') return '#0078D4';
  const key = `${lane} ${label}`.toLowerCase();
  if (key.includes('h2d') || key.includes('memcpy')) return '#0284C7';
  if (key.includes('d2h')) return '#107C41';
  if (key.includes('nvtx')) return '#D97706';
  if (key.includes('trt') || key.includes('infer')) return '#D83B01';
  return '#0078D4';
}

function formatNsightDuration(ms: number): string {
  if (ms > 0 && ms < 0.1) {
    return `${(ms * 1000).toFixed(1)} µs`;
  }
  return `${ms.toFixed(3)} ms`;
}

function sortNsightLanes(lanes: string[]): string[] {
  const rank = (lane: string) => {
    const l = lane.toLowerCase();
    if (l.includes('nvtx')) return 0;
    if (l.includes('h2d')) return 1;
    if (l.includes('d2h')) return 3;
    return 2;
  };
  return [...lanes].sort((a, b) => {
    const ra = rank(a);
    const rb = rank(b);
    if (ra !== rb) return ra - rb;
    return a.localeCompare(b, undefined, { numeric: true });
  });
}

function RealSparkline({
  data,
  stroke = '#107C41',
  fill = '#107C41',
  fillOpacity = 0.12,
}: {
  data: number[];
  stroke?: string;
  fill?: string;
  fillOpacity?: number;
}) {
  if (data.length < 2) {
    return (
      <div className="w-20 h-7 flex items-center justify-end text-[10px] font-mono text-[#8B949E]">
        —
      </div>
    );
  }
  const min = Math.min(...data) * 0.92;
  const max = Math.max(...data) * 1.05 || 100;
  const range = Math.max(1, max - min);
  const w = 100;
  const h = 30;
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * w;
    const y = h - ((v - min) / range) * (h - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const linePath = `M${pts.join(' L')}`;
  const areaPath = `${linePath} L${w},${h} L0,${h} Z`;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-20 h-7 shrink-0" preserveAspectRatio="none">
      <path d={areaPath} fill={fill} fillOpacity={fillOpacity} />
      <path d={linePath} fill="none" stroke={stroke} strokeWidth="1.6" />
    </svg>
  );
}

export const TelemetryMonitorView: React.FC<TelemetryMonitorViewProps> = ({
  telemetry,
  worker,
  systemStatus,
  authFetch,
  logs,
  profilingRuns,
}) => {
  const [sourceFilter, setSourceFilter] = useState<string>('All Logs');
  const [activeLevels, setActiveLevels] = useState<Record<string, boolean>>({
    INFO: true,
    WARN: true,
    ERROR: true,
    DEBUG: true,
  });
  const [logSearch, setLogSearch] = useState('');
  const [selectedRunId, setSelectedRunId] = useState<number | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);

  const [storageObjects, setStorageObjects] = useState<RustfsObjectItem[]>([]);
  const [storagePrefix, setStoragePrefix] = useState<string>('');
  const [storageLoading, setStorageLoading] = useState(false);
  const [storageUploading, setStorageUploading] = useState(false);
  const [storageError, setStorageError] = useState<string | null>(null);
  const storageFileRef = useRef<HTMLInputElement | null>(null);

  const loadStorageObjects = async (prefixOverride?: string) => {
    const pfx = prefixOverride !== undefined ? prefixOverride : storagePrefix;
    setStorageLoading(true);
    setStorageError(null);
    try {
      const qs = pfx ? `?prefix=${encodeURIComponent(pfx)}` : '';
      const res = await authFetch(`/api/storage/objects${qs}`);
      const data = (await res.json()) as { objects?: RustfsObjectItem[]; error?: string };
      setStorageObjects(data.objects || []);
      if (!res.ok || data.error) setStorageError(data.error || 'Failed to list RustFS objects');
    } catch (err) {
      setStorageError((err as Error).message);
    } finally {
      setStorageLoading(false);
    }
  };

  useEffect(() => {
    void loadStorageObjects('');
  }, []);

  const handleUploadStorageFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setStorageUploading(true);
    setStorageError(null);
    try {
      const buf = await file.arrayBuffer();
      const targetPrefix = storagePrefix || 'files';
      const res = await authFetch('/api/storage/upload', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'x-filename': file.name,
          'x-prefix': targetPrefix,
        },
        body: buf,
      });
      const data = (await res.json()) as { error?: string };
      if (!res.ok) {
        setStorageError(data.error || 'Failed to upload to RustFS');
        return;
      }
      await loadStorageObjects();
    } catch (err) {
      setStorageError((err as Error).message);
    } finally {
      setStorageUploading(false);
      e.target.value = '';
    }
  };

  const handleDownloadStorageFile = async (key: string) => {
    const res = await authFetch(`/api/storage/download?key=${encodeURIComponent(key)}`);
    if (!res.ok) {
      const data = (await res.json().catch(() => ({}))) as { error?: string };
      setStorageError(data.error || 'Download failed');
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = key.split('/').pop() || 'artifact.bin';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDeleteStorageFile = async (key: string) => {
    const res = await authFetch('/api/storage/object', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key }),
    });
    if (!res.ok) {
      const data = (await res.json().catch(() => ({}))) as { error?: string };
      setStorageError(data.error || 'Delete failed');
      return;
    }
    await loadStorageObjects();
  };

  const t = telemetry;
  const hasGpu = Boolean(t?.hasGpu);

  const filteredLogs = useMemo(() => {
    return logs.filter((l) => {
      if (sourceFilter !== 'All Logs' && l.source !== sourceFilter) return false;
      if (!activeLevels[l.level]) return false;
      if (logSearch.trim()) {
        const q = logSearch.toLowerCase();
        return (
          l.message.toLowerCase().includes(q) ||
          l.source.toLowerCase().includes(q) ||
          l.level.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [logs, sourceFilter, activeLevels, logSearch]);

  const toggleLevel = (lvl: string) => {
    setActiveLevels((prev) => ({ ...prev, [lvl]: !prev[lvl] }));
  };

  const vramPct =
    t?.vramUsedGb !== null && t?.vramTotalGb
      ? Math.min(100, Math.round((t.vramUsedGb / t.vramTotalGb) * 100))
      : 0;

  const sources = [
    'All Logs',
    'Express BE',
    'Python Worker',
    'TensorRT',
    'DeepStream',
    'Nsight nsys',
    'CUDA',
  ];

  const selectedRun = useMemo(() => {
    if (selectedRunId !== null) {
      return profilingRuns.find((r) => r.id === selectedRunId) || profilingRuns[0] || null;
    }
    return profilingRuns[0] || null;
  }, [profilingRuns, selectedRunId]);

  const activeTimelineEvents = useMemo(() => {
    if (selectedRun) {
      return selectedRun.timeline ?? [];
    }
    return t?.streamEvents ?? [];
  }, [t?.streamEvents, selectedRun]);

  const timelineBounds = useMemo(() => {
    if (activeTimelineEvents.length === 0) {
      return { minStart: 0, maxEnd: 1, totalSpan: 1 };
    }
    const minStart = Math.min(...activeTimelineEvents.map((e) => e.startMs));
    const maxEnd = Math.max(...activeTimelineEvents.map((e) => e.startMs + e.durationMs));
    return {
      minStart,
      maxEnd,
      totalSpan: Math.max(0.005, maxEnd - minStart),
    };
  }, [activeTimelineEvents]);

  const selectedEvent = useMemo(() => {
    if (!selectedEventId) return activeTimelineEvents[0] || null;
    return activeTimelineEvents.find((e) => e.id === selectedEventId) || activeTimelineEvents[0] || null;
  }, [activeTimelineEvents, selectedEventId]);

  const lanes = useMemo(() => {
    return sortNsightLanes(Array.from(new Set(activeTimelineEvents.map((e) => e.lane))));
  }, [activeTimelineEvents]);

  return (
    <div className="h-full overflow-y-auto px-7 py-5 bg-[#F3F4F6] space-y-4">
      <div>
        <h1 className="text-[22px] font-semibold tracking-tight text-[#0F1115]">
          Resource Monitoring &amp; System Logs
        </h1>
        <p className="text-[13px] text-[#5C6A79] mt-0.5">
          {hasGpu
            ? `Live NVML & Nsight hardware telemetry from ${worker?.gpuModel} (PID ${worker?.pid ?? '—'})`
            : `Internal Python worker active (PID ${worker?.pid ?? '—'}) — No NVIDIA GPU hardware detected on this host`}
        </p>
      </div>

      {/* Top Row: 5 KPI Cards (Real values or N/A) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[10.5px] font-medium tracking-wider text-[#5C6A79]">
                GPU UTILIZATION
              </div>
              <div className="text-[20px] font-semibold font-mono tabular-nums text-[#0F1115] mt-1">
                {t?.gpuUtilization !== null && t?.gpuUtilization !== undefined
                  ? `${t.gpuUtilization.toFixed(1)}%`
                  : 'N/A'}
              </div>
            </div>
            <RealSparkline data={t?.gpuUtilHistory ?? []} stroke="#107C41" fill="#107C41" />
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[#5C6A79] mt-2">
            {hasGpu
              ? `Peak ${t?.peakGpuUtil !== null && t?.peakGpuUtil !== undefined ? `${t.peakGpuUtil}%` : '—'}`
              : 'NVML / nvidia-smi unavailable'}
          </div>
        </div>

        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 flex flex-col justify-between">
          <div>
            <div className="text-[10.5px] font-medium tracking-wider text-[#5C6A79]">
              VRAM USAGE
            </div>
            <div className="text-[20px] font-semibold font-mono tabular-nums text-[#0F1115] mt-1">
              {t?.vramUsedGb !== null && t?.vramTotalGb !== null && t
                ? `${t.vramUsedGb.toFixed(1)} / ${t.vramTotalGb.toFixed(1)} GB`
                : 'N/A'}
            </div>
          </div>
          <div className="mt-2">
            <div className="h-1.5 bg-[#EDF2F7] rounded-full overflow-hidden mb-1.5">
              <div className="h-full bg-[#0078D4]" style={{ width: `${vramPct}%` }} />
            </div>
            <div className="text-[11px] font-mono tabular-nums text-[#5C6A79]">
              {hasGpu ? `${vramPct}% allocated` : 'No device memory'}
            </div>
          </div>
        </div>

        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[10.5px] font-medium tracking-wider text-[#5C6A79]">
                PIPELINE THROUGHPUT
              </div>
              <div className="text-[20px] font-semibold font-mono tabular-nums text-[#0F1115] mt-1">
                {t?.fps !== null && t?.fps !== undefined ? `${t.fps.toFixed(1)} FPS` : 'Idle'}
              </div>
            </div>
            <RealSparkline data={t?.warpHistory ?? []} stroke="#107C41" fill="#107C41" />
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[#5C6A79] mt-2">
            Latency:{' '}
            {t?.latencyMs !== null && t?.latencyMs !== undefined ? `${t.latencyMs} ms` : '—'}
          </div>
        </div>

        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[10.5px] font-medium tracking-wider text-[#5C6A79]">
                GPU TEMP &amp; POWER
              </div>
              <div className="text-[20px] font-semibold font-mono tabular-nums text-[#0F1115] mt-1">
                {t?.gpuTempC !== null && t?.gpuTempC !== undefined ? `${t.gpuTempC}°C` : 'N/A'}
              </div>
            </div>
            <RealSparkline data={t?.tempHistory ?? []} stroke="#D83B01" fill="#D83B01" />
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[#5C6A79] mt-2">
            Power:{' '}
            {t?.gpuPowerW !== null && t?.gpuPowerW !== undefined ? `${t.gpuPowerW} W` : 'N/A'}
          </div>
        </div>

        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 flex flex-col justify-between">
          <div>
            <div className="text-[10.5px] font-medium tracking-wider text-[#5C6A79]">
              PCIE BANDWIDTH
            </div>
            <div className="text-[13px] font-semibold font-mono tabular-nums text-[#0F1115] mt-1.5">
              {t?.pcieH2dGbs !== null && t?.pcieD2hGbs !== null && t
                ? `H2D: ${t.pcieH2dGbs} · D2H: ${t.pcieD2hGbs} GB/s`
                : 'N/A'}
            </div>
          </div>
          <div className="mt-1.5 flex items-center gap-2">
            <RealSparkline data={t?.pcieH2dHistory ?? []} stroke="#0284C7" fill="#0284C7" />
            <RealSparkline data={t?.pcieD2hHistory ?? []} stroke="#0D9488" fill="#0D9488" />
          </div>
        </div>
      </div>

      {/* Middle Row: Real Nsight Timeline + Real Capability Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
        <div className="lg:col-span-8 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="text-[11.5px] font-semibold tracking-wider text-[#0F1115]">
              NSIGHT CUDA STREAM CONCURRENCY TIMELINE
            </div>
            {selectedRun && (
              <div className="text-[11px] font-mono tabular-nums text-[#5C6A79]">
                Run #{selectedRun.id} · {selectedRun.durationMs.toFixed(1)} ms ·{' '}
                {selectedRun.fps.toFixed(1)} FPS
              </div>
            )}
          </div>

          {lanes.length === 0 ? (
            <div className="h-[190px] bg-[#F8FAFC] border border-[#E2E8F0] rounded flex items-center justify-center text-[12px] font-mono text-[#5C6A79] px-4 text-center">
              {selectedRun
                ? `Run #${selectedRun.id} recorded 0 CUDA kernel or memcpy trace events. Ensure the pipeline executes CUDA/TensorRT ops on an NVIDIA GPU and re-run Profile (Nsight).`
                : 'No Nsight Systems (nsys) trace events recorded yet. Run Profile (Nsight) from the Node Editor on a GPU host to capture real kernel & memcpy lanes.'}
            </div>
          ) : (
            <div className="space-y-2.5 text-[11.5px]">
              {/* Legend & Normalized Time Ruler */}
              <div className="flex flex-wrap items-center justify-between gap-2 pb-1.5 border-b border-[#E2E8F0]">
                <div className="flex flex-wrap items-center gap-3 text-[10.5px] font-mono text-[#5C6A79]">
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-[#D97706]" />
                    NVTX Stage
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-[#0284C7]" />
                    H2D Memcpy
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-[#0078D4]" />
                    CUDA Kernel
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-[#D83B01]" />
                    TensorRT
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-[#107C41]" />
                    D2H Memcpy
                  </span>
                </div>
                <span className="text-[10.5px] font-mono tabular-nums text-[#5C6A79]">
                  {activeTimelineEvents.length} events • Span {formatNsightDuration(timelineBounds.totalSpan)}
                </span>
              </div>

              <div className="grid grid-cols-12 items-center text-[10px] font-mono tabular-nums text-[#8B949E]">
                <div className="col-span-4 pr-3">LANE</div>
                <div className="col-span-8 flex items-center justify-between px-0.5">
                  <span>0.00 ms</span>
                  <span>{formatNsightDuration(timelineBounds.totalSpan * 0.25)}</span>
                  <span>{formatNsightDuration(timelineBounds.totalSpan * 0.5)}</span>
                  <span>{formatNsightDuration(timelineBounds.totalSpan * 0.75)}</span>
                  <span>{formatNsightDuration(timelineBounds.totalSpan)}</span>
                </div>
              </div>

              {lanes.map((lane) => {
                const laneEvents = activeTimelineEvents.filter((e) => e.lane === lane);
                return (
                  <div key={lane} className="grid grid-cols-12 items-center">
                    <div className="col-span-4 text-[#0F1115] truncate pr-3 font-mono" title={lane}>
                      {lane}
                    </div>
                    <div className="col-span-8 h-7 bg-[#F8FAFC] border border-[#E2E8F0] rounded relative overflow-hidden">
                      {laneEvents.map((ev) => {
                        const laneColor = getNsightEventColor(ev.color, ev.lane, ev.label);
                        const rawLeft =
                          ((ev.startMs - timelineBounds.minStart) / timelineBounds.totalSpan) * 100;
                        const leftPct = Math.max(0, Math.min(98.5, rawLeft));
                        const rawWidth = (ev.durationMs / timelineBounds.totalSpan) * 100;
                        const widthPct = Math.max(1.5, Math.min(100 - leftPct, rawWidth));
                        const isSelected = selectedEvent?.id === ev.id;
                        return (
                          <button
                            key={ev.id}
                            type="button"
                            onClick={() => setSelectedEventId(ev.id)}
                            style={{
                              left: `${leftPct}%`,
                              width: `${widthPct}%`,
                              backgroundColor: laneColor,
                            }}
                            title={`${ev.label} (${formatNsightDuration(ev.durationMs)}) — ${ev.details || ev.lane}`}
                            className={`absolute top-1 bottom-1 rounded px-1.5 text-[10px] font-mono tabular-nums text-white flex items-center truncate text-left transition-opacity ${
                              isSelected ? 'ring-2 ring-[#0F1115] ring-offset-1 z-10' : 'hover:opacity-90'
                            }`}
                          >
                            {widthPct > 8 ? `${ev.label} (${formatNsightDuration(ev.durationMs)})` : ''}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}

              {selectedEvent && (
                <div className="mt-2 px-3 py-2 bg-[#F8FAFC] border border-[#E2E8F0] rounded flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="w-2.5 h-2.5 rounded-sm shrink-0"
                      style={{
                        backgroundColor: getNsightEventColor(
                          selectedEvent.color,
                          selectedEvent.lane,
                          selectedEvent.label,
                        ),
                      }}
                    />
                    <span className="font-semibold text-[#0F1115] truncate">
                      {selectedEvent.label}
                    </span>
                    <span className="text-[#5C6A79] truncate">
                      {selectedEvent.details || selectedEvent.lane}
                    </span>
                  </div>
                  <div className="text-[#0F1115] tabular-nums shrink-0">
                    Start +{selectedEvent.startMs.toFixed(3)} ms • Dur{' '}
                    <span className="font-semibold text-[#0078D4]">
                      {formatNsightDuration(selectedEvent.durationMs)}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Real Runtime Capability Matrix */}
        <div className="lg:col-span-4 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4">
          <div className="text-[11.5px] font-semibold tracking-wider text-[#0F1115] mb-3">
            HOST RUNTIME &amp; DATABASE CAPABILITIES
          </div>
          <div className="space-y-1.5 font-mono text-[11px]">
            <div className="flex items-center justify-between py-1 border-b border-[#E2E8F0]">
              <span className="text-[#5C6A79]">Database</span>
              <span className={systemStatus?.databaseConnected ? 'text-[#107C41]' : 'text-[#D83B01]'}>
                {systemStatus?.databaseConnected ? 'PostgreSQL Connected' : 'Memory Fallback'}
              </span>
            </div>
            <div className="flex items-center justify-between py-1 border-b border-[#E2E8F0]">
              <span className="text-[#5C6A79]">RustFS Storage</span>
              <span
                className={
                  systemStatus?.rustfsConnected
                    ? 'text-[#107C41]'
                    : systemStatus?.rustfsConfigured
                      ? 'text-[#D83B01]'
                      : 'text-[#5C6A79]'
                }
              >
                {systemStatus?.rustfsConnected
                  ? `Connected (${systemStatus.rustfsBucket})`
                  : systemStatus?.rustfsConfigured
                    ? 'Configured (Offline)'
                    : 'Local Disk'}
              </span>
            </div>
            {(
              [
                ['NVIDIA GPU', worker?.capabilities.hasGpu],
                ['NVML', worker?.capabilities.nvml],
                ['CUDA / nvcc', worker?.capabilities.cuda],
                ['NVRTC JIT', worker?.capabilities.nvrtc],
                ['TensorRT SDK', worker?.capabilities.tensorrt],
                ['trtexec CLI', worker?.capabilities.trtexec],
                ['PyTorch (.pt)', worker?.capabilities.torch],
                ['DeepStream', worker?.capabilities.deepstream],
                ['Nsight nsys', worker?.capabilities.nsight],
              ] as const
            ).map(([label, ok]) => (
              <div
                key={label}
                className="flex items-center justify-between py-1 border-b border-[#E2E8F0] last:border-0"
              >
                <span className="text-[#5C6A79]">{label}</span>
                <span className={ok ? 'text-[#107C41]' : 'text-[#A80000]'}>
                  {ok ? 'Available' : 'Unavailable'}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Real Saved Nsight Profiling Runs History */}
      <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4">
        <div className="flex items-center justify-between mb-3">
          <div className="text-[11.5px] font-semibold tracking-wider text-[#0F1115]">
            NSIGHT SYSTEMS PROFILING RUNS ({profilingRuns.length})
          </div>
          <div className="text-[11px] font-mono text-[#5C6A79]">
            Measured via nsys profile + nsys stats
          </div>
        </div>

        {profilingRuns.length === 0 ? (
          <div className="py-6 text-center text-[12px] font-mono text-[#5C6A79] bg-[#F8FAFC] border border-[#E2E8F0] rounded">
            No saved Nsight profiling captures yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[11.5px]">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#5C6A79] text-[10.5px]">
                  <th className="py-2 pr-4">RUN ID</th>
                  <th className="py-2 pr-4">WORKSPACE</th>
                  <th className="py-2 pr-4">DURATION</th>
                  <th className="py-2 pr-4">MEASURED FPS</th>
                  <th className="py-2 pr-4">KERNEL EVENTS</th>
                  <th className="py-2 pr-4">NSYS REPORT</th>
                  <th className="py-2 text-right">CAPTURED AT</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {profilingRuns.map((run) => {
                  const active = selectedRun?.id === run.id;
                  return (
                    <tr
                      key={run.id}
                      onClick={() => setSelectedRunId(run.id)}
                      className={`cursor-pointer transition-colors ${
                        active ? 'bg-[#EBF5FF]' : 'hover:bg-[#F8FAFC]'
                      }`}
                    >
                      <td className="py-2 pr-4 text-[#0F1115] tabular-nums">#{run.id}</td>
                      <td className="py-2 pr-4 text-[#5C6A79]">{run.workspaceId}</td>
                      <td className="py-2 pr-4 text-[#0F1115] tabular-nums">
                        {run.durationMs.toFixed(2)} ms
                      </td>
                      <td className="py-2 pr-4 text-[#107C41] font-medium tabular-nums">
                        {run.fps.toFixed(1)} FPS
                      </td>
                      <td className="py-2 pr-4 text-[#0F1115] tabular-nums">
                        {run.timeline.length}
                      </td>
                      <td className="py-2 pr-4 text-[#5C6A79] truncate max-w-[220px]">
                        {run.nsysReportPath || 'N/A'}
                      </td>
                      <td className="py-2 text-right text-[#5C6A79] tabular-nums">
                        {new Date(run.createdAt).toLocaleString()}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* RustFS Object Storage Bucket Explorer */}
      <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <div className="text-[11.5px] font-semibold tracking-wider text-[#0F1115] flex items-center gap-1.5">
              <Cloud className="w-3.5 h-3.5 text-[#0078D4]" />
              <span>
                RUSTFS OBJECT STORAGE
                {systemStatus?.rustfsBucket ? ` (${systemStatus.rustfsBucket})` : ''}
              </span>
            </div>
            <div className="text-[11px] font-mono text-[#5C6A79] mt-0.5">
              {systemStatus?.rustfsConfigured
                ? `${systemStatus.rustfsEndpoint || 'Configured endpoint'} • ${storageObjects.length} objects`
                : 'Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY & RUSTFS_SECRET_KEY to enable S3 persistence'}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={storageFileRef}
              type="file"
              onChange={handleUploadStorageFile}
              className="hidden"
            />
            {(['', 'models', 'engines', 'profiles', 'workspaces', 'files'] as const).map((pfx) => (
              <button
                key={pfx || 'all'}
                type="button"
                onClick={() => {
                  setStoragePrefix(pfx);
                  void loadStorageObjects(pfx);
                }}
                className={`px-2 py-1 rounded text-[11px] font-mono border transition-colors ${
                  storagePrefix === pfx
                    ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
                    : 'bg-[#F8FAFC] border-[#E2E8F0] text-[#5C6A79] hover:text-[#0F1115]'
                }`}
              >
                {pfx ? `${pfx}/` : 'All'}
              </button>
            ))}
            <button
              type="button"
              disabled={storageLoading}
              onClick={() => loadStorageObjects()}
              className="h-7 px-2.5 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[11.5px] text-[#0F1115] flex items-center gap-1.5"
            >
              <RefreshCw className={`w-3 h-3 ${storageLoading ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
            <button
              type="button"
              disabled={storageUploading || !systemStatus?.rustfsConfigured}
              onClick={() => storageFileRef.current?.click()}
              className="h-7 px-3 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-50 text-white rounded text-[11.5px] font-medium flex items-center gap-1.5"
            >
              <Upload className="w-3 h-3" />
              <span>{storageUploading ? 'Uploading...' : 'Upload File'}</span>
            </button>
          </div>
        </div>

        {storageError && (
          <div className="mb-3 px-3 py-2 bg-[#FDE7E9] border border-[#F5B7BC] rounded text-[11.5px] font-mono text-[#A80000]">
            {storageError}
          </div>
        )}

        {storageObjects.length === 0 ? (
          <div className="py-5 text-center text-[12px] font-mono text-[#5C6A79] bg-[#F8FAFC] border border-[#E2E8F0] rounded">
            {!systemStatus?.rustfsConfigured
              ? 'RustFS credentials are not configured in server environment.'
              : storageLoading
                ? 'Loading bucket objects...'
                : 'No artifacts stored in this bucket prefix yet.'}
          </div>
        ) : (
          <div className="overflow-x-auto max-h-56 overflow-y-auto">
            <table className="w-full text-left font-mono text-[11.5px]">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#5C6A79] text-[10.5px]">
                  <th className="py-2 pr-4">OBJECT KEY</th>
                  <th className="py-2 pr-4">CATEGORY</th>
                  <th className="py-2 pr-4">SIZE</th>
                  <th className="py-2 pr-4">MODIFIED</th>
                  <th className="py-2 text-right">ACTIONS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {storageObjects.map((obj) => (
                  <tr key={obj.key} className="hover:bg-[#F8FAFC]">
                    <td className="py-2 pr-4 text-[#0F1115] truncate max-w-[320px]" title={obj.key}>
                      {obj.key}
                    </td>
                    <td className="py-2 pr-4 text-[#5C6A79]">{obj.prefix}</td>
                    <td className="py-2 pr-4 text-[#0F1115] tabular-nums">{obj.sizeMb} MB</td>
                    <td className="py-2 pr-4 text-[#5C6A79] tabular-nums">
                      {obj.lastModified ? new Date(obj.lastModified).toLocaleString() : '—'}
                    </td>
                    <td className="py-2 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => handleDownloadStorageFile(obj.key)}
                          title="Download"
                          className="h-6 px-2 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] rounded inline-flex items-center gap-1 text-[10.5px]"
                        >
                          <Download className="w-3 h-3" />
                          <span>Get</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteStorageFile(obj.key)}
                          title="Delete"
                          className="h-6 w-6 bg-[#FFFFFF] hover:bg-[#FDE7E9] border border-[#CBD5E1] text-[#A80000] rounded inline-flex items-center justify-center"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* System & Worker Logs */}
      <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4">
        <div className="text-[11.5px] font-semibold tracking-wider text-[#0F1115] mb-3">
          SYSTEM &amp; WORKER LOGS
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#E2E8F0]">
          <div className="flex flex-wrap items-center gap-1.5">
            {sources.map((src) => {
              const active = sourceFilter === src;
              const label = src === 'All Logs' ? `All Logs (${logs.length})` : src;
              return (
                <button
                  key={src}
                  type="button"
                  onClick={() => setSourceFilter(src)}
                  className={`px-2.5 py-1 rounded text-[11.5px] font-medium border transition-colors ${
                    active
                      ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
                      : 'bg-[#F8FAFC] border-[#E2E8F0] text-[#5C6A79] hover:text-[#0F1115] hover:border-[#CBD5E1]'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            {(
              [
                ['INFO', 'bg-[#EBF5FF] text-[#0078D4] border-[#0078D4]/30'],
                ['WARN', 'bg-[#FFF4CE] text-[#D83B01] border-[#D83B01]/30'],
                ['ERROR', 'bg-[#FDE7E9] text-[#A80000] border-[#A80000]/30'],
                ['DEBUG', 'bg-[#EDF2F7] text-[#5C6A79] border-[#CBD5E1]'],
              ] as const
            ).map(([lvl, activeCls]) => (
              <button
                key={lvl}
                type="button"
                onClick={() => toggleLevel(lvl)}
                className={`px-2 py-0.5 rounded text-[10.5px] font-mono font-medium border transition-opacity ${activeCls} ${
                  activeLevels[lvl] ? 'opacity-100' : 'opacity-35'
                }`}
              >
                {lvl}
              </button>
            ))}

            <div className="relative ml-1">
              <Search className="w-3.5 h-3.5 text-[#8B949E] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={logSearch}
                onChange={(e) => setLogSearch(e.target.value)}
                placeholder="Search"
                className="w-44 h-7 pl-8 pr-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[11.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
              />
            </div>
          </div>
        </div>

        <div className="divide-y divide-[#E2E8F0] max-h-[260px] overflow-y-auto font-mono text-[11.5px]">
          {filteredLogs.length === 0 ? (
            <div className="py-6 text-center text-[#5C6A79]">No logs match active filters.</div>
          ) : (
            filteredLogs.map((log) => (
              <div
                key={log.id}
                className="py-2 px-1 flex items-center gap-4 hover:bg-[#F8FAFC] transition-colors"
              >
                <span className="text-[#8B949E] tabular-nums shrink-0">{log.timestampStr}</span>
                <span
                  className={`w-14 shrink-0 font-medium ${
                    log.level === 'WARN'
                      ? 'text-[#D83B01]'
                      : log.level === 'ERROR'
                        ? 'text-[#A80000]'
                        : log.level === 'DEBUG'
                          ? 'text-[#5C6A79]'
                          : 'text-[#0078D4]'
                  }`}
                >
                  [{log.level}]
                </span>
                <span className="text-[#5C6A79] w-32 shrink-0">[{log.source}]</span>
                <span className="text-[#0F1115] truncate">{log.message}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
