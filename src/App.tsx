import { useCallback, useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { AuthScreen } from './components/AuthScreen';
import { StudioShell } from './components/StudioShell';
import { WorkspacesView } from './components/WorkspacesView';
import { NodeEditorView } from './components/NodeEditorView';
import { ModelInspectorView } from './components/ModelInspectorView';
import { TelemetryMonitorView } from './components/TelemetryMonitorView';
import { useStudioSocket } from './hooks/useStudioSocket';
import type {
  ModelArtifact,
  NavRoute,
  ProfilingRunItem,
  UserProfile,
  WorkspaceItem,
} from './types/studio';

function parseRouteFromPath(): { route: NavRoute; workspaceId?: string } {
  const path = window.location.pathname;
  if (path.startsWith('/canvas')) {
    const parts = path.split('/').filter(Boolean);
    return { route: 'canvas', workspaceId: parts[1] };
  }
  if (path.startsWith('/models')) return { route: 'models' };
  if (path.startsWith('/telemetry')) return { route: 'telemetry' };
  return { route: 'workspaces' };
}

export default function App() {
  const initial = parseRouteFromPath();
  const [authToken, setAuthToken] = useState<string | null>(null);
  const [currentUser, setCurrentUser] = useState<UserProfile | null>(null);

  const [activeRoute, setActiveRoute] = useState<NavRoute>(initial.route);
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>(initial.workspaceId || '');
  const [models, setModels] = useState<ModelArtifact[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [profilingRuns, setProfilingRuns] = useState<ProfilingRunItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [triggerBuildSignal, setTriggerBuildSignal] = useState(0);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [profilingNsight, setProfilingNsight] = useState(false);

  const {
    worker,
    telemetry,
    logs,
    liveProfiling,
    setLiveProfiling,
    systemStatus,
    buildProgress,
    rtspEgress,
    nsightProgress,
    setNsightProgress,
    nodeDebugByWs,
  } = useStudioSocket(authToken);

  const handleLogout = useCallback(async () => {
    const tokenSnapshot = authToken;
    setAuthToken(null);
    setCurrentUser(null);
    setWorkspaces([]);
    setModels([]);
    setProfilingRuns([]);
    setActiveWorkspaceId('');
    setSelectedModelId('');
    setBannerError(null);
    if (tokenSnapshot) {
      try {
        await fetch('/api/auth/logout', {
          method: 'POST',
          headers: { Authorization: `Bearer ${tokenSnapshot}` },
        });
      } catch {
        // Ignore network errors on logout cleanup
      }
    }
  }, [authToken]);

  const authFetch = useCallback(
    async (input: RequestInfo | URL, init: RequestInit = {}) => {
      const headers = new Headers(init.headers);
      if (authToken) {
        headers.set('Authorization', `Bearer ${authToken}`);
      }
      const res = await fetch(input, { ...init, headers });
      if (res.status === 401) {
        setAuthToken(null);
        setCurrentUser(null);
      }
      return res;
    },
    [authToken],
  );

  useEffect(() => {
    if (buildProgress?.done && !buildProgress.error && (buildProgress.enginePath || buildProgress.engineObjectKey)) {
      setModels((prev) =>
        prev.map((m) =>
          m.id === buildProgress.modelId
            ? {
                ...m,
                enginePath: buildProgress.enginePath || m.enginePath,
                engineObjectKey: buildProgress.engineObjectKey ?? m.engineObjectKey,
                precision: buildProgress.precision || m.precision,
              }
            : m,
        ),
      );
    }
  }, [buildProgress]);

  useEffect(() => {
    if (!authToken) {
      setLoading(false);
      return;
    }

    let cancelled = false;
    const loadInitial = async () => {
      setLoading(true);
      try {
        const [wsRes, modelsRes, runsRes] = await Promise.all([
          authFetch('/api/workspaces'),
          authFetch('/api/models'),
          authFetch('/api/profiling-runs'),
        ]);
        if (cancelled) return;

        if (wsRes.ok) {
          const wsJson = (await wsRes.json()) as { workspaces: WorkspaceItem[] };
          const list = wsJson.workspaces || [];
          setWorkspaces(list);
          if (list.length > 0) {
            const found = list.find(
              (w) => w.id === activeWorkspaceId || w.slug === activeWorkspaceId,
            );
            setActiveWorkspaceId(found ? found.id : list[0]!.id);
          }
        }
        if (modelsRes.ok) {
          const mJson = (await modelsRes.json()) as { models: ModelArtifact[] };
          const loadedModels = mJson.models || [];
          setModels(loadedModels);
          if (loadedModels.length > 0) {
            setSelectedModelId(loadedModels[0]!.id);
          }
        }
        if (runsRes.ok) {
          const rJson = (await runsRes.json()) as { runs: ProfilingRunItem[] };
          setProfilingRuns(rJson.runs || []);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void loadInitial();
    return () => {
      cancelled = true;
    };
  }, [authToken]);

  useEffect(() => {
    const onPopState = () => {
      const parsed = parseRouteFromPath();
      setActiveRoute(parsed.route);
      if (parsed.workspaceId) setActiveWorkspaceId(parsed.workspaceId);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback(
    (route: NavRoute, workspaceId?: string) => {
      setActiveRoute(route);
      const targetId = workspaceId || activeWorkspaceId;
      if (workspaceId) setActiveWorkspaceId(workspaceId);
      const targetPath =
        route === 'canvas' && targetId
          ? `/canvas/${targetId}`
          : route === 'canvas'
            ? '/canvas'
            : route === 'models'
              ? '/models'
              : route === 'telemetry'
                ? '/telemetry'
                : '/workspaces';
      if (window.location.pathname !== targetPath) {
        window.history.pushState({}, '', targetPath);
      }
    },
    [activeWorkspaceId],
  );

  const activeWorkspace =
    workspaces.find((w) => w.id === activeWorkspaceId) || workspaces[0] || null;
  const isPipelineRunning = activeWorkspace?.status === 'Active';

  const handleSelectWorkspace = (ws: WorkspaceItem) => {
    setActiveWorkspaceId(ws.id);
    if (activeRoute === 'canvas') {
      window.history.pushState({}, '', `/canvas/${ws.id}`);
    }
  };

  const handleCreateWorkspace = async (payload: {
    title: string;
    description: string;
    category: WorkspaceItem['category'];
    tags?: string[];
    graph?: WorkspaceItem['graph'];
  }): Promise<WorkspaceItem | undefined> => {
    const res = await authFetch('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = (await res.json()) as { workspace?: WorkspaceItem; error?: string };
    if (!res.ok || !data.workspace) {
      setBannerError(data.error || 'Failed to create workspace');
      return undefined;
    }
    setWorkspaces((prev) => [data.workspace!, ...prev]);
    setActiveWorkspaceId(data.workspace.id);
    return data.workspace;
  };

  const handleCloneWorkspace = async (ws: WorkspaceItem) => {
    const res = await authFetch(`/api/workspaces/${ws.id}/clone`, { method: 'POST' });
    const data = (await res.json()) as { workspace?: WorkspaceItem };
    if (data.workspace) {
      setWorkspaces((prev) => [data.workspace!, ...prev]);
    }
  };

  const handleDeleteWorkspace = async (ws: WorkspaceItem) => {
    const res = await authFetch(`/api/workspaces/${ws.id}`, { method: 'DELETE' });
    if (res.ok) {
      setWorkspaces((prev) => prev.filter((item) => item.id !== ws.id));
      if (activeWorkspaceId === ws.id) {
        setActiveWorkspaceId('');
      }
    }
  };

  const handleSaveGraph = async (workspaceId: string, graph: WorkspaceItem['graph']) => {
    const miniPipeline = graph.nodes.map((n) => n.data.label);
    setWorkspaces((prev) =>
      prev.map((w) => (w.id === workspaceId ? { ...w, graph, miniPipeline } : w)),
    );
    await authFetch(`/api/workspaces/${workspaceId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ graph }),
    });
  };

  const handleRunOrStopPipeline = async () => {
    if (!activeWorkspace) return;
    setBannerError(null);
    if (isPipelineRunning) {
      await authFetch(`/api/workspaces/${activeWorkspace.id}/stop`, { method: 'POST' });
      setWorkspaces((prev) =>
        prev.map((w) => (w.id === activeWorkspace.id ? { ...w, status: 'Idle' } : w)),
      );
    } else {
      const res = await authFetch(`/api/workspaces/${activeWorkspace.id}/run`, { method: 'POST' });
      const data = (await res.json()) as { running?: boolean; error?: string };
      if (!res.ok || !data.running) {
        setBannerError(data.error || 'Failed to start GPU pipeline');
        return;
      }
      setWorkspaces((prev) =>
        prev.map((w) => (w.id === activeWorkspace.id ? { ...w, status: 'Active' } : w)),
      );
    }
  };

  const handleProfileNsight = async () => {
    if (!activeWorkspace || profilingNsight) return;
    setBannerError(null);
    setProfilingNsight(true);
    setNsightProgress({
      workspaceId: activeWorkspace.id,
      stage: 'init',
      progress: 6,
      message: 'Dispatching Nsight Systems trace request to Python GPU worker...',
      done: false,
    });
    try {
      const res = await authFetch(`/api/workspaces/${activeWorkspace.id}/profile`, { method: 'POST' });
      const data = (await res.json()) as {
        profiled?: boolean;
        run?: ProfilingRunItem;
        error?: string;
      };
      if (!res.ok || !data.profiled) {
        setBannerError(data.error || 'Nsight profiling failed');
        return;
      }
      if (data.run) {
        setProfilingRuns((prev) => [data.run!, ...prev]);
      }
      navigate('telemetry');
    } catch (err) {
      setBannerError((err as Error).message || 'Nsight profiling request failed');
    } finally {
      setProfilingNsight(false);
    }
  };

  const downloadWithAuth = async (url: string, fallbackFilename: string) => {
    const res = await authFetch(url);
    if (!res.ok) {
      const err = (await res.json().catch(() => ({}))) as { error?: string };
      setBannerError(err.error || 'Failed to download artifact');
      return;
    }
    const blob = await res.blob();
    const disposition = res.headers.get('content-disposition') || '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match?.[1] || fallbackFilename;
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = objUrl;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(objUrl);
  };

  const handleExportModel = () => {
    const activeModel = models.find((m) => m.id === selectedModelId) || models[0];
    if (!activeModel) {
      setBannerError('No model loaded to export.');
      return;
    }
    void downloadWithAuth(`/api/models/${activeModel.id}/export-onnx`, activeModel.filename);
  };

  const handleExportEngine = (model: ModelArtifact) => {
    if (!model.enginePath && !model.engineObjectKey) {
      setBannerError('Compile a TensorRT .engine artifact first.');
      return;
    }
    const base = model.filename.replace(/\.(onnx|pt|pth)$/i, '');
    void downloadWithAuth(`/api/models/${model.id}/export-engine`, `${base}.engine`);
  };

  const handleToggleLiveProfiling = async () => {
    const res = await authFetch('/api/telemetry/toggle-profiling', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: !liveProfiling }),
    });
    if (res.ok) {
      const data = (await res.json()) as { liveProfiling: boolean };
      setLiveProfiling(data.liveProfiling);
    }
  };

  const handleExportNsys = async () => {
    await downloadWithAuth('/api/telemetry/export-nsys', 'tensorstreamer_nsight_capture.nsys-rep');
  };

  const handleRestartWorker = async () => {
    await authFetch('/api/worker/restart', { method: 'POST' });
  };

  if (!authToken || !currentUser) {
    return (
      <AuthScreen
        onAuthenticated={(token, user) => {
          setAuthToken(token);
          setCurrentUser(user);
        }}
      />
    );
  }

  if (loading) {
    return (
      <div className="h-screen w-screen bg-[#F3F4F6] flex items-center justify-center text-[#5C6A79] text-[13px] font-mono">
        Loading TensorStreamer workspace...
      </div>
    );
  }

  return (
    <StudioShell
      activeRoute={activeRoute}
      onNavigate={navigate}
      workspaces={workspaces}
      activeWorkspace={activeWorkspace}
      onSelectWorkspace={handleSelectWorkspace}
      currentUser={currentUser}
      onLogout={() => {
        void handleLogout();
      }}
      worker={worker}
      systemStatus={systemStatus}
      liveProfiling={liveProfiling}
      isPipelineRunning={isPipelineRunning}
      profilingNsight={profilingNsight}
      nsightProgress={nsightProgress}
      onNewWorkspace={() => {
        navigate('workspaces');
        setCreateModalOpen(true);
      }}
      onRunPipeline={() => {
        void handleRunOrStopPipeline();
      }}
      onProfileNsight={() => {
        void handleProfileNsight();
      }}
      onBuildEngine={() => setTriggerBuildSignal((s) => s + 1)}
      onExportOnnx={handleExportModel}
      onToggleLiveProfiling={() => {
        void handleToggleLiveProfiling();
      }}
      onExportNsys={() => {
        void handleExportNsys();
      }}
      onRestartWorker={() => {
        void handleRestartWorker();
      }}
      logs={logs}
    >
      <div className="h-full flex flex-col overflow-hidden">
        {bannerError && (
          <div className="shrink-0 bg-[#FDE7E9] border-b border-[#F5B7BC] px-4 py-2 flex items-center justify-between text-[12px] font-mono text-[#A80000]">
            <span>{bannerError}</span>
            <button
              type="button"
              onClick={() => setBannerError(null)}
              className="text-[#A80000] hover:text-[#0F1115]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        <div className="flex-1 min-h-0 overflow-hidden">
          {activeRoute === 'workspaces' && (
            <WorkspacesView
              workspaces={workspaces}
              worker={worker}
              systemStatus={systemStatus}
              authFetch={authFetch}
              onOpenCanvas={(ws) => {
                handleSelectWorkspace(ws);
                navigate('canvas', ws.id);
              }}
              onCloneWorkspace={handleCloneWorkspace}
              onDeleteWorkspace={handleDeleteWorkspace}
              onCreateWorkspace={handleCreateWorkspace}
              createModalOpen={createModalOpen}
              onOpenCreateModal={() => setCreateModalOpen(true)}
              onCloseCreateModal={() => setCreateModalOpen(false)}
            />
          )}

          {activeRoute === 'canvas' && (
            <NodeEditorView
              workspace={activeWorkspace}
              onSaveGraph={handleSaveGraph}
              onCreateWorkspace={() => {
                navigate('workspaces');
                setCreateModalOpen(true);
              }}
              authFetch={authFetch}
              telemetry={telemetry}
              logs={logs}
              worker={worker}
              rtspEgress={rtspEgress}
              isPipelineRunning={isPipelineRunning}
              nodeDebug={activeWorkspace ? (nodeDebugByWs[activeWorkspace.id] ?? null) : null}
            />
          )}

          {activeRoute === 'models' && (
            <ModelInspectorView
              models={models}
              selectedModelId={selectedModelId}
              onSelectModelId={setSelectedModelId}
              worker={worker}
              systemStatus={systemStatus}
              authFetch={authFetch}
              onModelUploaded={(m) => {
                setModels((prev) => [m, ...prev]);
                setSelectedModelId(m.id);
              }}
              onExportEngine={handleExportEngine}
              buildProgress={buildProgress}
              triggerBuildSignal={triggerBuildSignal}
            />
          )}

          {activeRoute === 'telemetry' && (
            <TelemetryMonitorView
              telemetry={telemetry}
              worker={worker}
              systemStatus={systemStatus}
              authFetch={authFetch}
              logs={logs}
              profilingRuns={profilingRuns}
            />
          )}
        </div>
      </div>
    </StudioShell>
  );
}
