import React, { useMemo, useRef, useState } from 'react';
import {
  CloudUpload,
  Copy,
  Download,
  ExternalLink,
  Layers,
  LayoutGrid,
  List,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { SystemStatusInfo, WorkerInfo, WorkspaceCategory, WorkspaceItem } from '../types/studio';
import {
  PROJECT_PRESETS,
  type PresetComplexity,
  type ProjectPreset,
} from '../utils/presetCatalog';

interface WorkspacesViewProps {
  workspaces: WorkspaceItem[];
  worker: WorkerInfo | null;
  systemStatus: SystemStatusInfo | null;
  authFetch: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
  onOpenCanvas: (ws: WorkspaceItem) => void;
  onCloneWorkspace: (ws: WorkspaceItem) => void;
  onDeleteWorkspace: (ws: WorkspaceItem) => void;
  onCreateWorkspace: (payload: {
    title: string;
    description: string;
    category: WorkspaceItem['category'];
    tags?: string[];
    graph?: WorkspaceItem['graph'];
  }) => Promise<WorkspaceItem | undefined>;
  createModalOpen: boolean;
  onOpenCreateModal: () => void;
  onCloseCreateModal: () => void;
}

export const WorkspacesView: React.FC<WorkspacesViewProps> = ({
  workspaces,
  worker,
  systemStatus,
  authFetch,
  onOpenCanvas,
  onCloneWorkspace,
  onDeleteWorkspace,
  onCreateWorkspace,
  createModalOpen,
  onOpenCreateModal,
  onCloseCreateModal,
}) => {
  const [activeCategory, setActiveCategory] = useState<WorkspaceCategory>('All');
  const [filterQuery, setFilterQuery] = useState('');
  const [sortBy, setSortBy] = useState<'recent' | 'fps' | 'latency'>('recent');
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');

  const [presetsModalOpen, setPresetsModalOpen] = useState(false);
  const [presetFilter, setPresetFilter] = useState<'All' | PresetComplexity>('All');
  const [launchingPresetId, setLaunchingPresetId] = useState<string | null>(null);
  const [archivingId, setArchivingId] = useState<string | null>(null);
  const [archiveNotice, setArchiveNotice] = useState<{
    id: string;
    ok: boolean;
    text: string;
  } | null>(null);

  const [newTitle, setNewTitle] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [newCategory, setNewCategory] = useState<WorkspaceItem['category']>('DeepStream');
  const [submitting, setSubmitting] = useState(false);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const counts = useMemo(() => {
    return {
      All: workspaces.length,
      DeepStream: workspaces.filter((w) => w.category === 'DeepStream').length,
      TensorRT: workspaces.filter((w) => w.category === 'TensorRT').length,
      'Custom CUDA': workspaces.filter((w) => w.category === 'Custom CUDA').length,
      'RTSP Streams': workspaces.filter((w) => w.category === 'RTSP Streams').length,
      Deployed: workspaces.filter((w) => w.deployed).length,
    };
  }, [workspaces]);

  const activeRunningCount = useMemo(
    () => workspaces.filter((w) => w.status === 'Active').length,
    [workspaces],
  );

  const filteredWorkspaces = useMemo(() => {
    let list = [...workspaces];
    if (activeCategory !== 'All') {
      if (activeCategory === 'Deployed') {
        list = list.filter((w) => w.deployed);
      } else {
        list = list.filter((w) => w.category === activeCategory);
      }
    }

    if (filterQuery.trim()) {
      const q = filterQuery.toLowerCase();
      list = list.filter(
        (w) =>
          w.title.toLowerCase().includes(q) ||
          w.description.toLowerCase().includes(q) ||
          w.tags.some((t) => t.toLowerCase().includes(q)),
      );
    }

    if (sortBy === 'fps') {
      list.sort((a, b) => (b.fps ?? -1) - (a.fps ?? -1));
    } else if (sortBy === 'latency') {
      list.sort((a, b) => (a.latencyMs ?? 1e9) - (b.latencyMs ?? 1e9));
    }
    return list;
  }, [workspaces, activeCategory, filterQuery, sortBy]);

  const filteredPresets = useMemo(() => {
    if (presetFilter === 'All') return PROJECT_PRESETS;
    return PROJECT_PRESETS.filter((p) => p.complexity === presetFilter);
  }, [presetFilter]);

  const handleLaunchPreset = async (preset: ProjectPreset) => {
    if (launchingPresetId) return;
    setLaunchingPresetId(preset.id);
    try {
      const graph = preset.buildGraph();
      const created = await onCreateWorkspace({
        title: preset.title,
        description: preset.description,
        category: preset.category,
        tags: preset.tags,
        graph,
      });
      if (created) {
        setPresetsModalOpen(false);
        onOpenCanvas(created);
      }
    } finally {
      setLaunchingPresetId(null);
    }
  };

  const handleExportJson = (ws: WorkspaceItem) => {
    const blob = new Blob([JSON.stringify(ws, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${ws.slug}.tensorstreamer.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleArchiveRustfs = async (ws: WorkspaceItem) => {
    setArchivingId(ws.id);
    setArchiveNotice(null);
    try {
      const res = await authFetch(`/api/workspaces/${ws.id}/archive-rustfs`, { method: 'POST' });
      const data = (await res.json()) as { bucket?: string; key?: string; error?: string };
      if (!res.ok) {
        setArchiveNotice({ id: ws.id, ok: false, text: data.error || 'Failed to archive to RustFS' });
      } else {
        setArchiveNotice({
          id: ws.id,
          ok: true,
          text: `Archived "${ws.slug}" -> ${data.bucket}/${data.key}`,
        });
      }
    } catch (err) {
      setArchiveNotice({ id: ws.id, ok: false, text: (err as Error).message });
    } finally {
      setArchivingId(null);
    }
  };

  const handleImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<WorkspaceItem>;
      if (!parsed.title || !parsed.graph) return;
      await onCreateWorkspace({
        title: parsed.title,
        description: parsed.description || 'Imported TensorStreamer pipeline',
        category: parsed.category || 'DeepStream',
        tags: parsed.tags,
        graph: parsed.graph,
      });
    } finally {
      e.target.value = '';
    }
  };

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || submitting) return;
    setSubmitting(true);
    try {
      await onCreateWorkspace({
        title: newTitle.trim(),
        description: newDesc.trim() || `${newCategory} pipeline workspace`,
        category: newCategory,
      });
      setNewTitle('');
      setNewDesc('');
      onCloseCreateModal();
    } finally {
      setSubmitting(false);
    }
  };

  const filterTabs: Array<{ key: WorkspaceCategory; label: string }> = [
    { key: 'All', label: `All Workspaces (${counts.All})` },
    { key: 'DeepStream', label: `DeepStream (${counts.DeepStream})` },
    { key: 'TensorRT', label: `TensorRT (${counts.TensorRT})` },
    { key: 'Custom CUDA', label: `Custom CUDA (${counts['Custom CUDA']})` },
    { key: 'RTSP Streams', label: `RTSP Streams (${counts['RTSP Streams']})` },
    { key: 'Deployed', label: `Deployed (${counts.Deployed})` },
  ];

  return (
    <div className="h-full overflow-y-auto px-7 py-6 bg-[#F3F4F6] text-[#0F1115]">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-semibold tracking-tight text-[#0F1115]">
            Workspaces &amp; Pipelines
          </h1>
          <p className="text-[13px] text-[#5C6A79] mt-1 tabular-nums">
            {workspaces.length} Saved Workspaces · {activeRunningCount} Running · Worker:{' '}
            {worker?.gpuModel || 'Probing...'}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPresetsModalOpen(true)}
            className="h-8 px-3 bg-[#EBF5FF] hover:bg-[#DCEEFF] border border-[#0078D4]/40 rounded-md text-[12px] text-[#0078D4] font-medium flex items-center gap-1.5 transition-colors"
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Starter Presets ({PROJECT_PRESETS.length})</span>
          </button>

          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleImportJson}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] font-medium flex items-center gap-1.5 transition-colors"
          >
            <Upload className="w-3.5 h-3.5 text-[#5C6A79]" />
            <span>Import JSON</span>
          </button>
        </div>
      </div>

      {/* Filter Tabs + Search + Sort + Grid/List Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E8F0] pb-2 mb-5">
        <div className="flex items-center gap-5 overflow-x-auto">
          {filterTabs.map((tab) => {
            const active = activeCategory === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                onClick={() => setActiveCategory(tab.key)}
                className={`pb-2.5 -mb-[9px] text-[12.5px] font-medium whitespace-nowrap transition-colors border-b-2 ${
                  active
                    ? 'text-[#0078D4] border-[#0078D4]'
                    : 'text-[#5C6A79] border-transparent hover:text-[#0F1115]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#8B949E] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              placeholder="Filter workspaces..."
              className="w-48 h-8 pl-8 pr-2.5 bg-[#FFFFFF] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4]"
            />
          </div>

          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as 'recent' | 'fps' | 'latency')}
            aria-label="Sort workspaces"
            className="h-8 px-2.5 bg-[#FFFFFF] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] focus:outline-none focus:border-[#0078D4]"
          >
            <option value="recent">Last Modified</option>
            <option value="fps">Highest FPS</option>
            <option value="latency">Lowest Latency</option>
          </select>

          <div className="flex items-center bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-0.5">
            <button
              type="button"
              onClick={() => setViewMode('grid')}
              aria-label="Grid View"
              className={`p-1.5 rounded ${
                viewMode === 'grid'
                  ? 'bg-[#EDF2F7] text-[#0F1115]'
                  : 'text-[#5C6A79] hover:text-[#0F1115]'
              }`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setViewMode('list')}
              aria-label="List View"
              className={`p-1.5 rounded ${
                viewMode === 'list'
                  ? 'bg-[#EDF2F7] text-[#0F1115]'
                  : 'text-[#5C6A79] hover:text-[#0F1115]'
              }`}
            >
              <List className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Empty State */}
      {filteredWorkspaces.length === 0 ? (
        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-12 text-center max-w-xl mx-auto mt-10">
          <p className="text-[15px] text-[#0F1115] font-semibold">
            {workspaces.length === 0
              ? 'No pipeline workspaces created yet'
              : 'No matching workspaces found'}
          </p>
          <p className="text-[12.5px] text-[#5C6A79] mt-1.5">
            {workspaces.length === 0
              ? 'Start immediately from 10 curated presets (Simple to Advanced), create an empty workspace, or import a JSON graph.'
              : 'Adjust your filter query or launch one of the 10 starter presets.'}
          </p>
          <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => setPresetsModalOpen(true)}
              className="h-9 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12.5px] font-medium rounded-md inline-flex items-center gap-1.5"
            >
              <Sparkles className="w-4 h-4" />
              <span>Browse 10 Starter Presets</span>
            </button>
            <button
              type="button"
              onClick={onOpenCreateModal}
              className="h-9 px-4 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12.5px] font-medium rounded-md inline-flex items-center gap-1.5"
            >
              <Plus className="w-4 h-4" />
              <span>Create Blank Workspace</span>
            </button>
          </div>
        </div>
      ) : viewMode === 'grid' ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4 pb-6">
          {filteredWorkspaces.map((ws) => (
            <div
              key={ws.id}
              className="bg-[#FFFFFF] border border-[#CBD5E1] hover:border-[#94A3B8] rounded-lg p-4 flex flex-col justify-between transition-colors"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <h2 className="text-[14.5px] font-semibold text-[#0F1115] leading-snug">
                    {ws.title}
                  </h2>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-medium ${
                        ws.status === 'Active'
                          ? 'bg-[#E6F4EA] text-[#107C41]'
                          : ws.status === 'Error'
                            ? 'bg-[#FDE7E9] text-[#A80000]'
                            : 'bg-[#EDF2F7] text-[#5C6A79]'
                      }`}
                    >
                      {ws.status}
                    </span>
                    <button
                      type="button"
                      onClick={() => onDeleteWorkspace(ws)}
                      title="Delete Workspace"
                      className="text-[#8B949E] hover:text-[#A80000] transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                <p className="text-[12px] text-[#5C6A79] mt-1.5 leading-relaxed line-clamp-2 min-h-[38px]">
                  {ws.description}
                </p>

                {/* Real Pipeline Node Schematic from ws.graph.nodes */}
                <div className="mt-3 bg-[#EDF2F7] border border-[#E2E8F0] rounded-md px-2.5 py-2.5 flex items-center gap-1.5 overflow-x-auto min-h-[44px]">
                  {ws.miniPipeline.length === 0 ? (
                    <span className="text-[11px] font-mono text-[#8B949E]">
                      Empty graph — open canvas to add nodes
                    </span>
                  ) : (
                    ws.miniPipeline.map((step, i) => (
                      <React.Fragment key={`${ws.id}-step-${i}`}>
                        <span className="bg-[#FFFFFF] border border-[#CBD5E1] rounded px-2 py-1 text-[10.5px] font-mono text-[#0F1115] whitespace-nowrap shrink-0">
                          {step}
                        </span>
                        {i < ws.miniPipeline.length - 1 && (
                          <span className="text-[#5C6A79] text-[11px] shrink-0">→</span>
                        )}
                      </React.Fragment>
                    ))
                  )}
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-[#5C6A79]">
                  {ws.tags.map((tag, idx) => (
                    <React.Fragment key={tag}>
                      {idx > 0 && <span aria-hidden="true">·</span>}
                      <span className="whitespace-nowrap">{tag}</span>
                    </React.Fragment>
                  ))}
                </div>

                <div className="mt-2.5 text-[11px] font-mono tabular-nums text-[#5C6A79] truncate">
                  {ws.latencyMs !== null ? `Latency: ${ws.latencyMs} ms` : 'Not profiled'} ·{' '}
                  {ws.fps !== null ? `${ws.fps} FPS` : '0 FPS'} · Nodes: {ws.graph.nodes.length}
                </div>
              </div>

              <div className="mt-3.5 grid grid-cols-4 gap-1.5">
                <button
                  type="button"
                  onClick={() => onOpenCanvas(ws)}
                  className="col-span-2 h-8 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[11.5px] font-medium rounded-md flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Open Canvas</span>
                </button>
                <button
                  type="button"
                  onClick={() => onCloneWorkspace(ws)}
                  title="Clone workspace"
                  className="h-8 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[11.5px] font-medium rounded-md flex items-center justify-center gap-1 transition-colors whitespace-nowrap"
                >
                  <Copy className="w-3.5 h-3.5 text-[#5C6A79]" />
                  <span>Clone</span>
                </button>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => handleExportJson(ws)}
                    title="Export JSON"
                    className="flex-1 h-8 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] rounded-md flex items-center justify-center transition-colors"
                  >
                    <Download className="w-3.5 h-3.5 text-[#5C6A79]" />
                  </button>
                  <button
                    type="button"
                    disabled={archivingId === ws.id}
                    onClick={() => handleArchiveRustfs(ws)}
                    title={
                      systemStatus?.rustfsConfigured
                        ? `Backup to RustFS (${systemStatus.rustfsBucket})`
                        : 'Backup to RustFS'
                    }
                    className="flex-1 h-8 bg-[#FFFFFF] hover:bg-[#EBF5FF] border border-[#CBD5E1] text-[#0078D4] disabled:opacity-50 rounded-md flex items-center justify-center transition-colors"
                  >
                    <CloudUpload className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
              {archiveNotice && archiveNotice.id === ws.id && (
                <div
                  className={`mt-2 px-2 py-1 rounded text-[10.5px] font-mono truncate border ${
                    archiveNotice.ok
                      ? 'bg-[#E6F4EA] border-[#107C41]/30 text-[#107C41]'
                      : 'bg-[#FDE7E9] border-[#F5B7BC] text-[#A80000]'
                  }`}
                  title={archiveNotice.text}
                >
                  {archiveNotice.text}
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg overflow-hidden mb-6">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] text-[#5C6A79] bg-[#F8FAFC]">
                <th className="py-2.5 px-4 font-medium">Workspace</th>
                <th className="py-2.5 px-4 font-medium">Category</th>
                <th className="py-2.5 px-4 font-medium">Status</th>
                <th className="py-2.5 px-4 font-medium text-right">Latency</th>
                <th className="py-2.5 px-4 font-medium text-right">FPS</th>
                <th className="py-2.5 px-4 font-medium text-right">Nodes</th>
                <th className="py-2.5 px-4 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {filteredWorkspaces.map((ws) => (
                <tr key={ws.id} className="hover:bg-[#EDF2F7]/60">
                  <td className="py-2.5 px-4">
                    <div className="font-medium text-[#0F1115]">{ws.title}</div>
                    <div className="text-[11px] font-mono text-[#5C6A79]">{ws.slug}</div>
                  </td>
                  <td className="py-2.5 px-4 text-[#0F1115]">{ws.category}</td>
                  <td className="py-2.5 px-4">
                    <span
                      className={ws.status === 'Active' ? 'text-[#107C41] font-medium' : 'text-[#5C6A79]'}
                    >
                      {ws.status}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    {ws.latencyMs !== null ? `${ws.latencyMs} ms` : '—'}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    {ws.fps !== null ? ws.fps : '—'}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    {ws.graph.nodes.length}
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <div className="inline-flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onOpenCanvas(ws)}
                        className="px-2.5 py-1 bg-[#0078D4] hover:bg-[#106EBE] text-white rounded text-[11px] font-medium"
                      >
                        Open Canvas
                      </button>
                      <button
                        type="button"
                        onClick={() => onCloneWorkspace(ws)}
                        className="px-2 py-1 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] rounded text-[11px]"
                      >
                        Clone
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* 10 Starter Project Presets Modal */}
      {presetsModalOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/40 z-50 flex items-center justify-center px-4 py-6"
          onClick={() => setPresetsModalOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl max-h-[88vh] bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg flex flex-col overflow-hidden"
          >
            <div className="px-5 py-3.5 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center justify-between shrink-0">
              <div>
                <h2 className="text-[15px] font-semibold text-[#0F1115]">
                  Starter Pipeline Presets ({PROJECT_PRESETS.length})
                </h2>
                <p className="text-[12px] text-[#5C6A79] mt-0.5">
                  Select a verified CUDA, TensorRT, or DeepStream pipeline from simple passthrough to
                  multi-stream perception ensemble.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPresetsModalOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="px-5 py-2.5 border-b border-[#E2E8F0] bg-[#FFFFFF] flex items-center gap-2 shrink-0">
              {(
                [
                  ['All', `All (${PROJECT_PRESETS.length})`],
                  ['Simple', 'Simple (1–3)'],
                  ['Intermediate', 'Intermediate (4–7)'],
                  ['Advanced', 'Advanced (8–10)'],
                ] as const
              ).map(([key, label]) => {
                const active = presetFilter === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setPresetFilter(key)}
                    className={`h-7 px-3 rounded text-[12px] font-medium border transition-colors ${
                      active
                        ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
                        : 'bg-[#F8FAFC] border-[#E2E8F0] text-[#5C6A79] hover:text-[#0F1115]'
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="flex-1 overflow-y-auto p-5 bg-[#F3F4F6] grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {filteredPresets.map((preset) => {
                const graph = preset.buildGraph();
                const isLaunching = launchingPresetId === preset.id;
                const badgeCls =
                  preset.complexity === 'Simple'
                    ? 'bg-[#E6F4EA] text-[#107C41]'
                    : preset.complexity === 'Intermediate'
                      ? 'bg-[#EBF5FF] text-[#0078D4]'
                      : 'bg-[#FFF4CE] text-[#D83B01]';

                return (
                  <div
                    key={preset.id}
                    className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4 flex flex-col justify-between"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <h3 className="text-[13.5px] font-semibold text-[#0F1115] leading-snug">
                          {preset.title}
                        </h3>
                        <span
                          className={`px-2 py-0.5 rounded text-[10.5px] font-medium shrink-0 ${badgeCls}`}
                        >
                          {preset.complexity}
                        </span>
                      </div>

                      <p className="text-[12px] text-[#5C6A79] mt-1.5 leading-relaxed">
                        {preset.description}
                      </p>

                      <div className="mt-2.5 bg-[#EDF2F7] border border-[#E2E8F0] rounded px-2.5 py-2 flex items-center gap-1.5 overflow-x-auto">
                        {graph.nodes.map((node, idx) => (
                          <React.Fragment key={`${preset.id}-${node.id}`}>
                            <span className="bg-[#FFFFFF] border border-[#CBD5E1] rounded px-1.5 py-0.5 text-[10px] font-mono text-[#0F1115] whitespace-nowrap shrink-0">
                              {node.data.label}
                            </span>
                            {idx < graph.nodes.length - 1 && (
                              <span className="text-[#5C6A79] text-[10px] shrink-0">→</span>
                            )}
                          </React.Fragment>
                        ))}
                      </div>
                    </div>

                    <div className="mt-3 pt-2.5 border-t border-[#E2E8F0] flex items-center justify-between gap-2">
                      <span className="text-[11px] font-mono tabular-nums text-[#5C6A79]">
                        {preset.category} · {graph.nodes.length} nodes · {graph.edges.length} links
                      </span>
                      <button
                        type="button"
                        disabled={Boolean(launchingPresetId)}
                        onClick={() => handleLaunchPreset(preset)}
                        className="h-8 px-3 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-60 text-white text-[11.5px] font-medium rounded-md flex items-center gap-1.5 shrink-0"
                      >
                        <ExternalLink className="w-3.5 h-3.5" />
                        <span>{isLaunching ? 'Creating...' : 'Use Preset'}</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Create Workspace Modal */}
      {createModalOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/35 z-50 flex items-center justify-center px-4"
          onClick={onCloseCreateModal}
        >
          <form
            onSubmit={handleCreateSubmit}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-5"
          >
            <div className="flex items-center justify-between pb-3 mb-4 border-b border-[#E2E8F0]">
              <h2 className="text-[15px] font-semibold text-[#0F1115]">New Pipeline Workspace</h2>
              <button
                type="button"
                onClick={onCloseCreateModal}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3.5 text-[12px]">
              <div>
                <label className="block text-[#0F1115] font-medium mb-1">Workspace Name</label>
                <input
                  type="text"
                  required
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="e.g. Highway Detection FP16"
                  className="w-full h-9 px-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
              </div>
              <div>
                <label className="block text-[#0F1115] font-medium mb-1">
                  Execution Runtime Category
                </label>
                <select
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value as WorkspaceItem['category'])}
                  className="w-full h-9 px-3 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                >
                  <option value="DeepStream">DeepStream</option>
                  <option value="TensorRT">TensorRT</option>
                  <option value="Custom CUDA">Custom CUDA</option>
                  <option value="RTSP Streams">RTSP Streams</option>
                </select>
              </div>
              <div>
                <label className="block text-[#0F1115] font-medium mb-1">Description</label>
                <textarea
                  rows={3}
                  value={newDesc}
                  onChange={(e) => setNewDesc(e.target.value)}
                  placeholder="Describe streams, TensorRT precision, and target GPU..."
                  className="w-full p-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
              </div>
            </div>
            <div className="mt-5 flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  onCloseCreateModal();
                  setPresetsModalOpen(true);
                }}
                className="text-[11.5px] font-medium text-[#0078D4] hover:underline"
              >
                Or pick from 10 Starter Presets →
              </button>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onCloseCreateModal}
                  className="h-8 px-3.5 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] rounded-md"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submitting}
                  className="h-8 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md"
                >
                  {submitting ? 'Creating...' : 'Create Workspace'}
                </button>
              </div>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
