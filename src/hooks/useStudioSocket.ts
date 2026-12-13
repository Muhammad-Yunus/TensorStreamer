import { useEffect, useRef, useState } from 'react';
import type {
  NsightProfileProgress,
  RtspEgressStatus,
  SystemLogEntry,
  SystemStatusInfo,
  TelemetrySnapshot,
  WorkerInfo,
  WorkspaceDebugSnapshot,
} from '../types/studio';

export interface BuildProgressEvent {
  modelId: string;
  progress: number;
  line: string;
  done: boolean;
  error?: boolean;
  precision?: 'FP32' | 'FP16' | 'INT8';
  engineName: string;
  enginePath?: string;
  engineObjectKey?: string;
}

export function useStudioSocket(authToken: string | null) {
  const [worker, setWorker] = useState<WorkerInfo | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [logs, setLogs] = useState<SystemLogEntry[]>([]);
  const [liveProfiling, setLiveProfiling] = useState(true);
  const [systemStatus, setSystemStatus] = useState<SystemStatusInfo | null>(null);
  const [buildProgress, setBuildProgress] = useState<BuildProgressEvent | null>(null);
  const [rtspEgress, setRtspEgress] = useState<RtspEgressStatus | null>(null);
  const [nsightProgress, setNsightProgress] = useState<NsightProfileProgress | null>(null);
  const [nodeDebugByWs, setNodeDebugByWs] = useState<Record<string, WorkspaceDebugSnapshot>>({});
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!authToken) {
      setWorker(null);
      setTelemetry(null);
      setLogs([]);
      setSystemStatus(null);
      setRtspEgress(null);
      setNsightProgress(null);
      setNodeDebugByWs({});
      setConnected(false);
      wsRef.current?.close();
      wsRef.current = null;
      return;
    }

    let closed = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/client`);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'AUTH', token: authToken }));
        setConnected(true);
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data) as { type: string; payload: unknown };
          if (msg.type === 'INIT_STATE') {
            const init = msg.payload as {
              worker: WorkerInfo;
              telemetry: TelemetrySnapshot;
              logs: SystemLogEntry[];
              liveProfiling: boolean;
              systemStatus: SystemStatusInfo;
              rtspEgress?: RtspEgressStatus | null;
            };
            setWorker(init.worker);
            setTelemetry(init.telemetry);
            setLogs(init.logs);
            setLiveProfiling(init.liveProfiling);
            setSystemStatus(init.systemStatus);
            setRtspEgress(init.rtspEgress ?? null);
          } else if (msg.type === 'TELEMETRY_TICK') {
            const snap = msg.payload as TelemetrySnapshot;
            setTelemetry(snap);
            setWorker((prev) =>
              prev
                ? {
                    ...prev,
                    fps: snap.fps ?? 0,
                    vramUsedGb: snap.vramUsedGb ?? prev.vramUsedGb,
                  }
                : prev,
            );
          } else if (msg.type === 'WORKER_STATUS') {
            setWorker(msg.payload as WorkerInfo);
          } else if (msg.type === 'LOG_EVENT') {
            const entry = msg.payload as SystemLogEntry;
            setLogs((prev) => [entry, ...prev].slice(0, 250));
          } else if (msg.type === 'BUILD_TRT_PROGRESS') {
            setBuildProgress(msg.payload as BuildProgressEvent);
          } else if (msg.type === 'RTSP_EGRESS_STATUS') {
            setRtspEgress((msg.payload as RtspEgressStatus | null) ?? null);
          } else if (msg.type === 'NODE_DEBUG_SNAPSHOT') {
            const snap = msg.payload as WorkspaceDebugSnapshot;
            if (snap?.workspaceId) {
              setNodeDebugByWs((prev) => ({ ...prev, [snap.workspaceId]: snap }));
            }
          } else if (msg.type === 'PIPELINE_STATUS') {
            const st = msg.payload as { workspaceId?: string; running?: boolean };
            if (st?.workspaceId && !st.running) {
              setNodeDebugByWs((prev) => {
                if (!(st.workspaceId! in prev)) return prev;
                const copy = { ...prev };
                delete copy[st.workspaceId!];
                return copy;
              });
            }
          } else if (msg.type === 'NSIGHT_PROFILE_PROGRESS') {
            setNsightProgress((msg.payload as NsightProfileProgress | null) ?? null);
          } else if (msg.type === 'PROFILING_STATE') {
            const p = msg.payload as { liveProfiling: boolean };
            setLiveProfiling(p.liveProfiling);
          }
        } catch {
          // Ignore malformed WS frame
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (!closed && authToken) {
          reconnectTimer = setTimeout(connect, 1800);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, [authToken]);

  return {
    worker,
    telemetry,
    logs,
    setLogs,
    liveProfiling,
    setLiveProfiling,
    systemStatus,
    buildProgress,
    rtspEgress,
    nsightProgress,
    setNsightProgress,
    nodeDebugByWs,
    connected,
  };
}
