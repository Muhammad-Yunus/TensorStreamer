import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import {
  ChevronDown,
  ChevronRight,
  Cloud,
  Download,
  FolderOpen,
  HardDrive,
  Layers,
  Maximize2,
  Network,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  computeNetronDagLayout,
  formatTensorDims,
  getNetronAttrLines,
} from '../utils/netronLayout';
import type {
  LocalModelCandidate,
  ModelArtifact,
  ModelLayerNode,
  RustfsObjectItem,
  SystemStatusInfo,
  WorkerInfo,
} from '../types/studio';

interface ModelInspectorViewProps {
  models: ModelArtifact[];
  selectedModelId: string;
  onSelectModelId: (id: string) => void;
  worker: WorkerInfo | null;
  systemStatus: SystemStatusInfo | null;
  authFetch: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
  onModelUploaded: (model: ModelArtifact) => void;
  onExportEngine: (model: ModelArtifact) => void;
  buildProgress: {
    modelId: string;
    progress: number;
    line: string;
    done: boolean;
    error?: boolean;
    engineName: string;
    enginePath?: string;
    engineObjectKey?: string;
    precision?: 'FP32' | 'FP16' | 'INT8';
  } | null;
  triggerBuildSignal: number;
}

/**
 * Fluent UI Light & Azure Studio Section 5.B Netron Layer Category Tokens
 */
const LIGHT_LAYER_STYLES: Record<
  ModelLayerNode['colorClass'],
  { headerBg: string; headerText: string; dot: string }
> = {
  slate: { headerBg: '#E2E8F0', headerText: '#1E293B', dot: '#64748B' },
  blue: { headerBg: '#E0F2FE', headerText: '#0369A1', dot: '#0284C7' },
  emerald: { headerBg: '#DCFCE7', headerText: '#15803D', dot: '#107C41' },
  teal: { headerBg: '#DCFCE7', headerText: '#15803D', dot: '#0D9488' },
  amber: { headerBg: '#FEF3C7', headerText: '#B45309', dot: '#D97706' },
  indigo: { headerBg: '#F3E8FF', headerText: '#6D28D9', dot: '#7C3AED' },
};

interface LayerNodeData extends Record<string, unknown> {
  layer: ModelLayerNode;
  attrs: string[];
  width: number;
}

function NetronLayerNode({ data, selected }: NodeProps<Node<LayerNodeData>>) {
  const { layer, attrs, width } = data;
  const palette = LIGHT_LAYER_STYLES[layer.colorClass] || LIGHT_LAYER_STYLES.slate;
  const hasAttrs = attrs.length > 0;

  return (
    <div
      style={{
        width,
        backgroundColor: '#FFFFFF',
        borderColor: selected ? '#0078D4' : '#CBD5E1',
        borderWidth: selected ? 1.5 : 1,
      }}
      className="rounded-md border border-solid overflow-hidden transition-colors select-none"
    >
      <Handle
        type="target"
        position={Position.Top}
        className="!w-1.5 !h-1.5 !bg-[#94A3B8] !border-0 !opacity-0"
      />

      {/* Netron Operator Header Strip */}
      <div
        style={{ backgroundColor: palette.headerBg, color: palette.headerText }}
        className={`px-2.5 py-1 text-[11.5px] font-semibold leading-tight truncate ${
          hasAttrs ? 'text-left border-b border-[#E2E8F0]' : 'text-center'
        }`}
        title={layer.name}
      >
        {layer.opType}
      </div>

      {/* Optional Weight / Tensor Attribute Rows (just like Netron W / B / shape blocks) */}
      {hasAttrs && (
        <div className="px-2.5 py-1.5 bg-[#FFFFFF] space-y-0.5 text-left font-mono text-[10px] leading-snug text-[#5C6A79] tabular-nums">
          {attrs.map((line, idx) => {
            const splitIdx = line.indexOf(' ');
            const keyPart = splitIdx > 0 ? line.slice(0, splitIdx) : line;
            const valPart = splitIdx > 0 ? line.slice(splitIdx + 1) : '';
            return (
              <div key={idx} className="truncate">
                <span className="font-semibold text-[#0F1115]">{keyPart}</span>
                {valPart ? <span className="text-[#5C6A79]"> {valPart}</span> : null}
              </div>
            );
          })}
        </div>
      )}

      <Handle
        type="source"
        position={Position.Bottom}
        className="!w-1.5 !h-1.5 !bg-[#94A3B8] !border-0 !opacity-0"
      />
    </div>
  );
}

interface NetronEdgeData extends Record<string, unknown> {
  label: string;
  highlighted?: boolean;
}

function NetronEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  selected,
  markerEnd,
}: EdgeProps<Edge<NetronEdgeData>>) {
  const [edgePath, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
    curvature: 0.35,
  });

  const active = Boolean(selected || data?.highlighted);

  return (
    <>
      <BaseEdge
        id={id}
        path={edgePath}
        markerEnd={markerEnd}
        style={{
          stroke: active ? '#0078D4' : '#64748B',
          strokeWidth: active ? 1.8 : 1.25,
        }}
      />
      {data?.label && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px,${labelY}px)`,
              pointerEvents: 'none',
            }}
            className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono tabular-nums whitespace-nowrap border ${
              active
                ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
                : 'bg-[#FFFFFF] border-[#CBD5E1] text-[#5C6A79]'
            }`}
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

const netronNodeTypes = { netronLayer: NetronLayerNode };
const netronEdgeTypes = { netronEdge: NetronEdge };

const CanvasController: React.FC<{
  focusLayerId: string | null;
  compactMode: boolean;
  onToggleCompact: () => void;
  modelId: string;
}> = ({ focusLayerId, compactMode, onToggleCompact, modelId }) => {
  const { zoomIn, zoomOut, zoomTo, fitView } = useReactFlow();

  useEffect(() => {
    const timer = setTimeout(() => {
      void fitView({ padding: 0.12, maxZoom: 1.05, duration: 220 });
    }, 60);
    return () => clearTimeout(timer);
  }, [modelId, compactMode, fitView]);

  useEffect(() => {
    if (!focusLayerId) return;
    void fitView({
      nodes: [{ id: focusLayerId }],
      padding: 0.85,
      maxZoom: 1.15,
      duration: 240,
    });
  }, [focusLayerId, fitView]);

  return (
    <>
      {/* Top-Left Netron Zoom Controls (resembling Netron reference images) */}
      <div className="absolute top-3 left-3 bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-1 flex items-center gap-1 z-10">
        <button
          type="button"
          onClick={() => zoomIn({ duration: 150 })}
          title="Zoom In"
          className="w-7 h-7 rounded hover:bg-[#EDF2F7] text-[#5C6A79] hover:text-[#0F1115] flex items-center justify-center"
        >
          <ZoomIn className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => zoomOut({ duration: 150 })}
          title="Zoom Out"
          className="w-7 h-7 rounded hover:bg-[#EDF2F7] text-[#5C6A79] hover:text-[#0F1115] flex items-center justify-center"
        >
          <ZoomOut className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => fitView({ padding: 0.14, maxZoom: 1.05, duration: 200 })}
          title="Fit Graph"
          className="w-7 h-7 rounded hover:bg-[#EDF2F7] text-[#5C6A79] hover:text-[#0F1115] flex items-center justify-center"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Bottom Floating Canvas Bar */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-[#FFFFFF] border border-[#CBD5E1] rounded-md px-3 py-1.5 flex items-center gap-4 text-[11.5px] text-[#5C6A79] z-10">
        <button
          type="button"
          onClick={() => zoomTo(1, { duration: 200 })}
          className="flex items-center gap-1.5 hover:text-[#0F1115] whitespace-nowrap"
        >
          <ZoomIn className="w-3.5 h-3.5" />
          <span>Zoom 100%</span>
        </button>
        <button
          type="button"
          onClick={() => fitView({ padding: 0.14, maxZoom: 1.05, duration: 200 })}
          className="flex items-center gap-1.5 hover:text-[#0F1115] whitespace-nowrap"
        >
          <Maximize2 className="w-3.5 h-3.5" />
          <span>Fit</span>
        </button>
        <button
          type="button"
          onClick={() => fitView({ padding: 0.2, maxZoom: 1.0, duration: 200 })}
          className="flex items-center gap-1.5 hover:text-[#0F1115] whitespace-nowrap"
        >
          <Network className="w-3.5 h-3.5" />
          <span>Auto-Layout</span>
        </button>
        <button
          type="button"
          onClick={onToggleCompact}
          className={`flex items-center gap-1.5 whitespace-nowrap ${
            compactMode ? 'text-[#0078D4] font-medium' : 'hover:text-[#0F1115]'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>{compactMode ? 'Detailed Nodes' : 'Compact Nodes'}</span>
        </button>
      </div>
    </>
  );
};

export const ModelInspectorView: React.FC<ModelInspectorViewProps> = ({
  models,
  selectedModelId,
  onSelectModelId,
  worker,
  systemStatus,
  authFetch,
  onModelUploaded,
  onExportEngine,
  buildProgress,
  triggerBuildSignal,
}) => {
  const activeModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) || models[0] || null,
    [models, selectedModelId],
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [diskModalOpen, setDiskModalOpen] = useState(false);
  const [scanDir, setScanDir] = useState('');
  const [allowedRoots, setAllowedRoots] = useState<string[]>([]);
  const [localCandidates, setLocalCandidates] = useState<LocalModelCandidate[]>([]);
  const [manualLocalPath, setManualLocalPath] = useState('');
  const [scanningDisk, setScanningDisk] = useState(false);
  const [loadingLocal, setLoadingLocal] = useState(false);
  const [diskError, setDiskError] = useState<string | null>(null);

  const [rustfsModalOpen, setRustfsModalOpen] = useState(false);
  const [rustfsPrefix, setRustfsPrefix] = useState<string>('models');
  const [rustfsObjects, setRustfsObjects] = useState<RustfsObjectItem[]>([]);
  const [rustfsStatus, setRustfsStatus] = useState<{
    configured: boolean;
    connected: boolean;
    bucket: string | null;
    endpoint: string | null;
    error: string | null;
  } | null>(null);
  const [loadingRustfsList, setLoadingRustfsList] = useState(false);
  const [loadingRustfsKey, setLoadingRustfsKey] = useState<string | null>(null);
  const [rustfsError, setRustfsError] = useState<string | null>(null);

  const [layerSearch, setLayerSearch] = useState('');
  const [collapsedStages, setCollapsedStages] = useState<Record<string, boolean>>({});
  const [selectedLayerId, setSelectedLayerId] = useState<string>('');
  const [focusLayerId, setFocusLayerId] = useState<string | null>(null);
  const [compactMode, setCompactMode] = useState(false);

  const [precision, setPrecision] = useState<'FP32' | 'FP16' | 'INT8'>('FP16');
  const [calibrationCache, setCalibrationCache] = useState(false);
  const [workspaceMb, setWorkspaceMb] = useState(2048);
  const [dynamicShapes, setDynamicShapes] = useState(
    'min=(1,3,640,640), opt=(1,3,640,640), max=(4,3,640,640)',
  );
  const [building, setBuilding] = useState(false);
  const [localProgress, setLocalProgress] = useState(0);
  const [compilerLines, setCompilerLines] = useState<string[]>([]);

  useEffect(() => {
    if (activeModel && activeModel.layers.length > 0) {
      if (selectedModelId !== activeModel.id) {
        onSelectModelId(activeModel.id);
      }
      if (!activeModel.layers.some((l) => l.id === selectedLayerId)) {
        setSelectedLayerId(activeModel.layers[0]!.id);
      }
    }
    setFocusLayerId(null);
  }, [activeModel?.id]);

  useEffect(() => {
    if (buildProgress && buildProgress.modelId === activeModel?.id) {
      setLocalProgress(buildProgress.progress);
      setCompilerLines((prev) => [...prev.slice(-10), buildProgress.line]);
      if (buildProgress.done) {
        setBuilding(false);
      }
    }
  }, [buildProgress, activeModel?.id]);

  const scanLocalDirectory = async (dir?: string) => {
    setScanningDisk(true);
    setDiskError(null);
    try {
      const qs = dir && dir.trim() ? `?dir=${encodeURIComponent(dir.trim())}` : '';
      const res = await authFetch(`/api/models/scan-local${qs}`);
      const data = (await res.json()) as {
        directory?: string;
        allowedRoots?: string[];
        files?: LocalModelCandidate[];
        error?: string;
      };
      if (!res.ok) {
        setDiskError(data.error || 'Failed to scan local directory');
        return;
      }
      setScanDir(data.directory || '');
      setAllowedRoots(data.allowedRoots || []);
      setLocalCandidates(data.files || []);
    } catch (err) {
      setDiskError((err as Error).message);
    } finally {
      setScanningDisk(false);
    }
  };

  const fetchRustfsObjects = async (prefixOverride?: string) => {
    const pfx = prefixOverride !== undefined ? prefixOverride : rustfsPrefix;
    setLoadingRustfsList(true);
    setRustfsError(null);
    try {
      const qs = pfx ? `?prefix=${encodeURIComponent(pfx)}` : '';
      const res = await authFetch(`/api/storage/objects${qs}`);
      const data = (await res.json()) as {
        status?: {
          configured: boolean;
          connected: boolean;
          bucket: string | null;
          endpoint: string | null;
          error: string | null;
        };
        objects?: RustfsObjectItem[];
        error?: string;
      };
      if (data.status) setRustfsStatus(data.status);
      setRustfsObjects(data.objects || []);
      if (!res.ok || data.error) {
        setRustfsError(data.error || 'Failed to query RustFS bucket');
      }
    } catch (err) {
      setRustfsError((err as Error).message);
    } finally {
      setLoadingRustfsList(false);
    }
  };

  const handleOpenRustfsModal = () => {
    setRustfsModalOpen(true);
    setRustfsError(null);
    void fetchRustfsObjects(rustfsPrefix);
  };

  const handleInspectRustfsModel = async (key: string) => {
    setLoadingRustfsKey(key);
    setRustfsError(null);
    try {
      const res = await authFetch('/api/models/load-rustfs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key }),
      });
      const data = (await res.json()) as { model?: ModelArtifact; error?: string };
      if (!res.ok || !data.model) {
        setRustfsError(data.error || 'Failed to inspect model from RustFS');
        return;
      }
      onModelUploaded(data.model);
      onSelectModelId(data.model.id);
      setRustfsModalOpen(false);
    } catch (err) {
      setRustfsError((err as Error).message);
    } finally {
      setLoadingRustfsKey(null);
    }
  };

  const handleDeleteRustfsObject = async (key: string) => {
    setRustfsError(null);
    try {
      const res = await authFetch('/api/storage/object', {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key }),
      });
      if (!res.ok) {
        const d = (await res.json().catch(() => ({}))) as { error?: string };
        setRustfsError(d.error || 'Failed to delete object');
        return;
      }
      await fetchRustfsObjects();
    } catch (err) {
      setRustfsError((err as Error).message);
    }
  };

  const handleDownloadRustfsObject = async (key: string) => {
    const res = await authFetch(`/api/storage/download?key=${encodeURIComponent(key)}`);
    if (!res.ok) {
      const d = (await res.json().catch(() => ({}))) as { error?: string };
      setRustfsError(d.error || 'Download failed');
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

  const handleOpenDiskModal = () => {
    setDiskModalOpen(true);
    setDiskError(null);
    void scanLocalDirectory(scanDir || undefined);
  };

  const handleLoadLocalPath = async (targetPath: string) => {
    const trimmed = targetPath.trim();
    if (!trimmed) {
      setDiskError('Enter or select a local .onnx, .pt, or .pth file path.');
      return;
    }
    setLoadingLocal(true);
    setDiskError(null);
    try {
      const res = await authFetch('/api/models/load-local', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ localPath: trimmed }),
      });
      const data = (await res.json()) as { model?: ModelArtifact; error?: string };
      if (!res.ok || !data.model) {
        setDiskError(data.error || 'Failed to inspect local model file');
        return;
      }
      onModelUploaded(data.model);
      onSelectModelId(data.model.id);
      setDiskModalOpen(false);
    } catch (err) {
      setDiskError((err as Error).message);
    } finally {
      setLoadingLocal(false);
    }
  };

  const handleUploadModel = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    try {
      const buf = await file.arrayBuffer();
      const res = await authFetch('/api/models/upload', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'x-filename': file.name,
        },
        body: buf,
      });
      const data = (await res.json()) as { model?: ModelArtifact; error?: string };
      if (!res.ok || !data.model) {
        setUploadError(data.error || 'Failed to parse model file');
        return;
      }
      onModelUploaded(data.model);
      onSelectModelId(data.model.id);
    } catch (err) {
      setUploadError((err as Error).message);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleBuildTrt = async () => {
    if (!activeModel || building) return;
    setBuilding(true);
    setLocalProgress(5);
    setCompilerLines([`Dispatching ${activeModel.filename} to internal TensorRT builder...`]);
    try {
      const res = await authFetch('/api/models/build-trt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: activeModel.id,
          precision,
          workspaceMb,
          dynamicShapes,
          calibrationCache,
        }),
      });
      const data = (await res.json()) as { error?: string };
      if (!res.ok) {
        setBuilding(false);
        setLocalProgress(0);
        setCompilerLines((prev) => [...prev, data.error || 'TensorRT build unavailable']);
      }
    } catch (err) {
      setBuilding(false);
      setCompilerLines((prev) => [...prev, (err as Error).message]);
    }
  };

  useEffect(() => {
    if (triggerBuildSignal > 0 && activeModel) {
      void handleBuildTrt();
    }
  }, [triggerBuildSignal]);

  const selectedLayer = useMemo(() => {
    if (!activeModel) return null;
    return activeModel.layers.find((l) => l.id === selectedLayerId) || activeModel.layers[0] || null;
  }, [activeModel, selectedLayerId]);

  const stages = useMemo(() => {
    if (!activeModel) return [];
    const grouped = new Map<string, ModelLayerNode[]>();
    for (const layer of activeModel.layers) {
      if (
        layerSearch.trim() &&
        !layer.treeLabel.toLowerCase().includes(layerSearch.toLowerCase()) &&
        !layer.name.toLowerCase().includes(layerSearch.toLowerCase())
      ) {
        continue;
      }
      const list = grouped.get(layer.stage) || [];
      list.push(layer);
      grouped.set(layer.stage, list);
    }
    return Array.from(grouped.entries());
  }, [activeModel, layerSearch]);

  // Run Dagre Sugiyama hierarchical DAG layout once per model/compact toggle
  const dagLayout = useMemo(() => {
    if (!activeModel) return null;
    return computeNetronDagLayout(activeModel.layers, activeModel.edges, compactMode);
  }, [activeModel, compactMode]);

  const flowNodes: Node<LayerNodeData>[] = useMemo(() => {
    if (!activeModel || !dagLayout) return [];
    return activeModel.layers.map((layer) => {
      const pos = dagLayout.positions.get(layer.id) || layer.position;
      const dim = dagLayout.dimensions.get(layer.id) || { width: 120, height: 32 };
      return {
        id: layer.id,
        type: 'netronLayer',
        selected: layer.id === selectedLayerId,
        position: pos,
        width: dim.width,
        height: dim.height,
        data: {
          layer,
          attrs: getNetronAttrLines(layer, compactMode),
          width: dim.width,
        },
      };
    });
  }, [activeModel, dagLayout, selectedLayerId, compactMode]);

  // Show edge shape badges selectively to avoid label pileups on dense graphs:
  // Always display on edges connected to selected node, Input/Output edges, or shape-changing hops
  const flowEdges: Edge<NetronEdgeData>[] = useMemo(() => {
    if (!activeModel) return [];
    const layerById = new Map(activeModel.layers.map((l) => [l.id, l]));
    const outDegree = new Map<string, number>();
    for (const e of activeModel.edges) {
      outDegree.set(e.source, (outDegree.get(e.source) || 0) + 1);
    }

    return activeModel.edges.map((e) => {
      const src = layerById.get(e.source);
      const dst = layerById.get(e.target);
      const isConnectedToSelected =
        Boolean(selectedLayerId) && (e.source === selectedLayerId || e.target === selectedLayerId);
      const isBoundaryEdge =
        src?.stage === 'Inputs' || dst?.stage === 'Outputs';
      const formattedShape = formatTensorDims(e.label);
      const shapeChanged =
        Boolean(src?.outputShape && dst?.outputShape && src.outputShape !== dst.outputShape);

      const showLabel =
        Boolean(formattedShape) &&
        (isConnectedToSelected ||
          isBoundaryEdge ||
          (activeModel.edges.length <= 45 && (shapeChanged || (outDegree.get(e.source) || 0) === 1)));

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        type: 'netronEdge',
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 11,
          height: 11,
          color: isConnectedToSelected ? '#0078D4' : '#64748B',
        },
        data: {
          label: showLabel ? formattedShape : '',
          highlighted: isConnectedToSelected,
        },
      };
    });
  }, [activeModel, selectedLayerId]);

  const trtAvailable = Boolean(worker?.capabilities.tensorrt || worker?.capabilities.trtexec);
  const torchAvailable = Boolean(worker?.capabilities.torch);
  const isActivePyTorch = Boolean(activeModel && /\.(pt|pth)$/i.test(activeModel.filename));

  return (
    <div className="h-full flex flex-col px-6 py-5 bg-[#F3F4F6] text-[#0F1115] overflow-hidden">
      <div className="mb-4 shrink-0 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-semibold tracking-tight text-[#0F1115]">
            Model Inspector &amp; TensorRT Converter
          </h1>
          <p className="text-[13px] text-[#5C6A79] mt-0.5">
            Inspect real <span className="font-mono text-[#0F1115]">.onnx</span> or{' '}
            <span className="font-mono text-[#0F1115]">.pt / .pth</span> graphs from upload or local
            disk and compile TensorRT <span className="font-mono text-[#0F1115]">.engine</span>{' '}
            artifacts
          </p>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".onnx,.pt,.pth"
            onChange={handleUploadModel}
            className="hidden"
          />
          <button
            type="button"
            onClick={handleOpenRustfsModal}
            className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors"
          >
            <Cloud className="w-3.5 h-3.5 text-[#0078D4]" />
            <span>Load from RustFS</span>
          </button>
          <button
            type="button"
            onClick={handleOpenDiskModal}
            className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors"
          >
            <HardDrive className="w-3.5 h-3.5 text-[#5C6A79]" />
            <span>Load from Disk</span>
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
            className="h-8 px-3.5 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>{uploading ? 'Parsing & Uploading...' : 'Upload .onnx / .pt'}</span>
          </button>
        </div>
      </div>

      {uploadError && (
        <div className="mb-3 px-3 py-2 bg-[#FDE7E9] border border-[#F5B7BC] rounded-md text-[12px] text-[#A80000] font-mono">
          {uploadError}
        </div>
      )}

      {!activeModel ? (
        <div className="flex-1 flex items-center justify-center">
          <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-10 text-center max-w-lg">
            <h2 className="text-[15px] font-semibold text-[#0F1115]">No Models Loaded</h2>
            <p className="text-[12.5px] text-[#5C6A79] mt-1.5">
              Upload a real <span className="font-mono text-[#0F1115]">.onnx</span>,{' '}
              <span className="font-mono text-[#0F1115]">.pt</span>, or{' '}
              <span className="font-mono text-[#0F1115]">.pth</span> file (automatically stored in
              RustFS when configured) or load directly from RustFS bucket / local disk.
            </p>
            <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={handleOpenRustfsModal}
                className="h-9 px-4 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12.5px] font-medium rounded-md inline-flex items-center gap-1.5"
              >
                <Cloud className="w-4 h-4 text-[#0078D4]" />
                <span>Load from RustFS</span>
              </button>
              <button
                type="button"
                onClick={handleOpenDiskModal}
                className="h-9 px-4 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12.5px] font-medium rounded-md inline-flex items-center gap-1.5"
              >
                <HardDrive className="w-4 h-4 text-[#5C6A79]" />
                <span>Load from Disk</span>
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="h-9 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12.5px] font-medium rounded-md inline-flex items-center gap-1.5"
              >
                <Upload className="w-4 h-4" />
                <span>Select Model File</span>
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 overflow-hidden">
          {/* Left Column: Layer Explorer + Operator Parameters */}
          <div className="lg:col-span-3 flex flex-col gap-3.5 min-h-0 overflow-hidden">
            <div className="flex-1 min-h-0 bg-[#F8FAFC] border border-[#CBD5E1] rounded-lg flex flex-col overflow-hidden">
              <div className="px-3.5 py-2.5 bg-[#FFFFFF] border-b border-[#E2E8F0] text-[13px] font-semibold text-[#0F1115] flex items-center justify-between shrink-0">
                <span>Layer Explorer</span>
                <span className="text-[11px] font-mono tabular-nums text-[#5C6A79]">
                  {activeModel.layers.length} / {activeModel.totalLayers} ops
                </span>
              </div>
              <div className="p-2.5 border-b border-[#E2E8F0] bg-[#FFFFFF] shrink-0">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-[#8B949E] absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={layerSearch}
                    onChange={(e) => setLayerSearch(e.target.value)}
                    placeholder="Filter layers..."
                    className="w-full h-8 pl-8 pr-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[11.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                  />
                </div>
              </div>

              <div className="flex-1 overflow-y-auto p-2.5 text-[12px] space-y-1">
                <div className="flex items-center gap-1.5 text-[#0F1115] font-medium px-1 py-1">
                  <ChevronDown className="w-3.5 h-3.5 text-[#5C6A79]" />
                  <span className="truncate font-mono text-[11.5px]">{activeModel.filename}</span>
                </div>

                <div className="pl-2.5 space-y-1">
                  {stages.map(([stageName, items]) => {
                    const isCollapsed = Boolean(collapsedStages[stageName]) && !layerSearch;
                    return (
                      <div key={stageName}>
                        <button
                          type="button"
                          onClick={() =>
                            setCollapsedStages((prev) => ({
                              ...prev,
                              [stageName]: !prev[stageName],
                            }))
                          }
                          className="w-full flex items-center gap-1.5 px-1.5 py-1 text-[#5C6A79] hover:text-[#0F1115] rounded text-[11.5px] font-medium"
                        >
                          {isCollapsed ? (
                            <ChevronRight className="w-3 h-3 text-[#8B949E]" />
                          ) : (
                            <ChevronDown className="w-3 h-3 text-[#8B949E]" />
                          )}
                          <span>{stageName}</span>
                          <span className="ml-auto font-mono text-[10px] text-[#8B949E]">
                            {items.length}
                          </span>
                        </button>

                        {!isCollapsed && (
                          <div className="pl-2.5 space-y-0.5 mt-0.5">
                            {items.map((layer) => {
                              const palette =
                                LIGHT_LAYER_STYLES[layer.colorClass] || LIGHT_LAYER_STYLES.slate;
                              const isSel = layer.id === selectedLayerId;
                              return (
                                <button
                                  key={layer.id}
                                  type="button"
                                  onClick={() => {
                                    setSelectedLayerId(layer.id);
                                    setFocusLayerId(layer.id);
                                  }}
                                  className={`w-full px-2 py-1.5 rounded flex items-center gap-2 text-left text-[11px] transition-colors ${
                                    isSel
                                      ? 'bg-[#EBF5FF] text-[#0078D4] font-semibold border border-[#0078D4]/30'
                                      : 'text-[#0F1115] hover:bg-[#EDF2F7]'
                                  }`}
                                >
                                  <span
                                    className="w-2 h-2 rounded-sm shrink-0"
                                    style={{ backgroundColor: palette.dot }}
                                  />
                                  <span className="truncate font-mono">{layer.treeLabel}</span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3.5 shrink-0">
              <div className="text-[13px] font-semibold text-[#0F1115] pb-2 mb-2.5 border-b border-[#E2E8F0]">
                Operator Parameters
              </div>
              {selectedLayer && (
                <div className="space-y-1.5 text-[11.5px] font-mono tabular-nums text-[#0F1115]">
                  <div className="truncate" title={selectedLayer.name}>
                    <span className="text-[#5C6A79]">Operator: </span>
                    {selectedLayer.name}
                  </div>
                  <div>
                    <span className="text-[#5C6A79]">Type: </span>
                    {selectedLayer.opType}
                  </div>
                  <div>
                    <span className="text-[#5C6A79]">Kernel: </span>
                    {selectedLayer.kernel} | Stride: {selectedLayer.stride} | Pad:{' '}
                    {selectedLayer.padding}
                  </div>
                  <div className="truncate">
                    <span className="text-[#5C6A79]">Shapes: </span>
                    {selectedLayer.inputShape} {'->'} {selectedLayer.outputShape}
                  </div>
                  <div className="truncate">
                    <span className="text-[#5C6A79]">Weights: </span>
                    {selectedLayer.weightsDesc}
                  </div>
                  <div>
                    <span className="text-[#5C6A79]">Bias: </span>
                    {selectedLayer.bias ? 'True' : 'False'} | Groups: {selectedLayer.groups}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Center Netron DAG Canvas */}
          <div className="lg:col-span-6 tv-dot-grid border border-[#CBD5E1] rounded-lg relative overflow-hidden min-h-[420px]">
            <ReactFlowProvider>
              <ReactFlow
                nodes={flowNodes}
                edges={flowEdges}
                nodeTypes={netronNodeTypes}
                edgeTypes={netronEdgeTypes}
                onNodeClick={(_e, node) => {
                  setSelectedLayerId(node.id);
                }}
                minZoom={0.12}
                maxZoom={2.2}
                nodesDraggable={false}
                nodesConnectable={false}
                elementsSelectable
              >
                <Background
                  variant={BackgroundVariant.Dots}
                  color="#CBD5E1"
                  bgColor="#F8FAFC"
                  gap={20}
                  size={1.25}
                />
              </ReactFlow>
              <CanvasController
                focusLayerId={focusLayerId}
                compactMode={compactMode}
                onToggleCompact={() => setCompactMode((c) => !c)}
                modelId={activeModel.id}
              />
            </ReactFlowProvider>
          </div>

          {/* Right Panel: TensorRT Engine Converter */}
          <div className="lg:col-span-3 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-4 flex flex-col justify-between overflow-y-auto">
            <div className="space-y-4">
              <div className="flex items-center justify-between pb-2.5 border-b border-[#E2E8F0]">
                <h2 className="text-[14px] font-semibold text-[#0F1115]">
                  TensorRT Engine Converter
                </h2>
                <div className="flex items-center gap-2 text-[10.5px] font-mono">
                  {isActivePyTorch && (
                    <span className={torchAvailable ? 'text-[#107C41]' : 'text-[#D83B01]'}>
                      {torchAvailable ? 'PyTorch Ready' : 'No torch'}
                    </span>
                  )}
                  <span className={trtAvailable ? 'text-[#107C41]' : 'text-[#D83B01]'}>
                    {trtAvailable ? 'TRT Ready' : 'No TRT Host'}
                  </span>
                </div>
              </div>

              <div>
                <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
                  Source Model ({activeModel.framework})
                </label>
                <select
                  value={activeModel.id}
                  onChange={(e) => onSelectModelId(e.target.value)}
                  className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:border-[#0078D4]"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.filename} [{m.framework}] ({m.sizeMb} MB)
                    </option>
                  ))}
                </select>
                {isActivePyTorch && (
                  <div className="mt-1.5 text-[10.5px] font-mono text-[#5C6A79]">
                    Conversion path:{' '}
                    <span className="text-[#0F1115]">.pt → torch.onnx.export → .engine</span>
                  </div>
                )}
                <div className="mt-2 flex items-center justify-between gap-2 text-[10.5px] font-mono">
                  <span className="text-[#5C6A79]">Storage</span>
                  <span
                    className={`truncate max-w-[190px] px-1.5 py-0.5 rounded border ${
                      activeModel.storageBackend === 'rustfs' && activeModel.objectKey
                        ? 'bg-[#EBF5FF] border-[#0078D4]/30 text-[#0078D4]'
                        : 'bg-[#F8FAFC] border-[#CBD5E1] text-[#5C6A79]'
                    }`}
                    title={activeModel.objectKey || activeModel.filePath}
                  >
                    {activeModel.storageBackend === 'rustfs' && activeModel.objectKey
                      ? `RustFS: ${activeModel.objectKey}`
                      : 'Local Disk'}
                  </span>
                </div>
              </div>

              <div>
                <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
                  Precision Options
                </label>
                <div className="space-y-1.5 text-[12px]">
                  {(['FP32', 'FP16', 'INT8'] as const).map((val) => (
                    <label key={val} className="flex items-center gap-2 cursor-pointer text-[#0F1115]">
                      <input
                        type="radio"
                        name="trt-precision"
                        checked={precision === val}
                        onChange={() => setPrecision(val)}
                        className="accent-[#0078D4]"
                      />
                      <span>{val}</span>
                    </label>
                  ))}
                  <label className="flex items-center gap-2 pl-5 pt-0.5 cursor-pointer text-[11.5px] text-[#5C6A79]">
                    <input
                      type="checkbox"
                      checked={calibrationCache}
                      onChange={(e) => setCalibrationCache(e.target.checked)}
                      className="accent-[#0078D4]"
                    />
                    <span>Use INT8 calibration cache</span>
                  </label>
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-[11.5px] mb-1.5">
                  <span className="font-medium text-[#0F1115]">Workspace Size</span>
                  <span className="font-mono tabular-nums text-[#5C6A79]">
                    {workspaceMb} MB / 4096 MB
                  </span>
                </div>
                <input
                  type="range"
                  min={512}
                  max={4096}
                  step={256}
                  value={workspaceMb}
                  onChange={(e) => setWorkspaceMb(Number(e.target.value))}
                  className="w-full accent-[#0078D4] cursor-pointer"
                />
              </div>

              <div>
                <label className="block text-[11.5px] font-medium text-[#0F1115] mb-1.5">
                  Dynamic Shapes Profile
                </label>
                <input
                  type="text"
                  value={dynamicShapes}
                  onChange={(e) => setDynamicShapes(e.target.value)}
                  className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[10.5px] text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
              </div>

              <div>
                <div className="text-[11.5px] font-medium text-[#0F1115]">Layer Fusion Analysis</div>
                <div className="text-[11px] text-[#5C6A79] mt-0.5 font-mono tabular-nums">
                  Fusible Conv/Act pairs: {activeModel.fusibleLayers} / {activeModel.totalLayers}
                </div>
                {(activeModel.enginePath || activeModel.engineObjectKey) && (
                  <div className="mt-1.5 p-2 bg-[#E6F4EA] border border-[#107C41]/30 rounded flex items-center justify-between gap-2">
                    <span
                      className="text-[11px] text-[#107C41] font-mono truncate"
                      title={activeModel.engineObjectKey || activeModel.enginePath || ''}
                    >
                      {activeModel.engineObjectKey
                        ? `RustFS: ${activeModel.engineObjectKey}`
                        : activeModel.enginePath}
                    </span>
                    <button
                      type="button"
                      onClick={() => onExportEngine(activeModel)}
                      className="shrink-0 h-6 px-2 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[10.5px] text-[#0F1115] flex items-center gap-1"
                    >
                      <Download className="w-3 h-3" />
                      <span>.engine</span>
                    </button>
                  </div>
                )}
              </div>

              <div>
                <div className="flex items-center justify-between text-[11.5px] mb-1.5">
                  <span className="font-medium text-[#0F1115]">
                    {building ? 'Building TensorRT Engine...' : 'Compiler Output'}
                  </span>
                  <span className="font-mono tabular-nums text-[#0F1115]">{localProgress}%</span>
                </div>
                <div className="h-1.5 bg-[#EDF2F7] rounded-full overflow-hidden mb-2.5">
                  <div
                    className="h-full bg-[#0078D4] transition-all duration-300"
                    style={{ width: `${localProgress}%` }}
                  />
                </div>
                <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md p-2.5 font-mono text-[10.5px] text-[#5C6A79] space-y-1 min-h-[72px] max-h-[110px] overflow-y-auto">
                  {compilerLines.length === 0 ? (
                    <div>Ready to invoke trtexec / TensorRT Builder.</div>
                  ) : (
                    compilerLines.map((line, i) => (
                      <div key={i} className="break-words">
                        {line}
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={handleBuildTrt}
              disabled={building}
              className="w-full h-9 mt-4 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-60 text-white text-[12.5px] font-medium rounded-md transition-colors shrink-0"
            >
              {building ? 'Compiling Engine...' : 'Build TensorRT Engine'}
            </button>
          </div>
        </div>
      )}

      {/* Load Model from Local Server Disk Modal */}
      {diskModalOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/40 z-50 flex items-center justify-center px-4"
          onClick={() => setDiskModalOpen(false)}
        >
          <div
            className="w-full max-w-2xl bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 border-b border-[#E2E8F0]">
              <div>
                <h2 className="text-[15px] font-semibold text-[#0F1115]">
                  Load Model from Local Server Disk
                </h2>
                <p className="text-[12px] text-[#5C6A79] mt-0.5">
                  Scan allowed directories or specify an exact{' '}
                  <span className="font-mono text-[#0F1115]">.onnx</span>,{' '}
                  <span className="font-mono text-[#0F1115]">.pt</span>, or{' '}
                  <span className="font-mono text-[#0F1115]">.pth</span> path on this host.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDiskModalOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={scanDir}
                  onChange={(e) => setScanDir(e.target.value)}
                  placeholder="Directory to scan..."
                  className="flex-1 h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded font-mono text-[12px] text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
                <button
                  type="button"
                  onClick={() => scanLocalDirectory(scanDir)}
                  disabled={scanningDisk}
                  className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[12px] text-[#0F1115] flex items-center gap-1.5"
                >
                  <FolderOpen className="w-3.5 h-3.5 text-[#5C6A79]" />
                  <span>{scanningDisk ? 'Scanning...' : 'Scan Dir'}</span>
                </button>
              </div>

              {allowedRoots.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[10.5px] font-mono text-[#5C6A79]">Allowed roots:</span>
                  {allowedRoots.map((root) => (
                    <button
                      key={root}
                      type="button"
                      onClick={() => {
                        setScanDir(root);
                        void scanLocalDirectory(root);
                      }}
                      className={`px-2 py-0.5 rounded font-mono text-[10.5px] border transition-colors ${
                        scanDir === root
                          ? 'bg-[#0078D4] border-[#0078D4] text-white'
                          : 'bg-[#F8FAFC] border-[#CBD5E1] text-[#5C6A79] hover:text-[#0F1115]'
                      }`}
                    >
                      {root}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {diskError && (
              <div className="px-3 py-2 bg-[#FDE7E9] border border-[#F5B7BC] rounded text-[11.5px] font-mono text-[#A80000]">
                {diskError}
              </div>
            )}

            <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md max-h-56 overflow-y-auto divide-y divide-[#E2E8F0]">
              {localCandidates.length === 0 ? (
                <div className="py-8 text-center text-[12px] font-mono text-[#5C6A79]">
                  {scanningDisk
                    ? 'Scanning directory for .onnx / .pt / .pth models...'
                    : 'No .onnx, .pt, or .pth files found in this directory.'}
                </div>
              ) : (
                localCandidates.map((file) => (
                  <div
                    key={file.filePath}
                    className="px-3 py-2.5 flex items-center justify-between gap-3 hover:bg-[#EDF2F7]"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[12px] text-[#0F1115] truncate">
                          {file.filename}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-[#FFFFFF] border border-[#CBD5E1] font-mono text-[10px] text-[#5C6A79] uppercase">
                          .{file.format}
                        </span>
                        <span className="font-mono text-[10.5px] text-[#5C6A79] tabular-nums">
                          {file.sizeMb} MB
                        </span>
                      </div>
                      <div className="font-mono text-[10.5px] text-[#8B949E] truncate mt-0.5">
                        {file.filePath}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={loadingLocal}
                      onClick={() => handleLoadLocalPath(file.filePath)}
                      className="shrink-0 h-7 px-3 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-60 text-white text-[11.5px] font-medium rounded"
                    >
                      Inspect
                    </button>
                  </div>
                ))
              )}
            </div>

            <div className="pt-2 border-t border-[#E2E8F0]">
              <label className="block text-[11px] font-medium text-[#5C6A79] mb-1.5">
                Or enter direct file path inside allowed roots
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={manualLocalPath}
                  onChange={(e) => setManualLocalPath(e.target.value)}
                  placeholder="/content/yolov8n.pt or data/models/model.onnx"
                  className="flex-1 h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded font-mono text-[12px] text-[#0F1115] focus:outline-none focus:border-[#0078D4] focus:bg-[#FFFFFF]"
                />
                <button
                  type="button"
                  disabled={loadingLocal || !manualLocalPath.trim()}
                  onClick={() => handleLoadLocalPath(manualLocalPath)}
                  className="h-8 px-3.5 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-50 text-white text-[12px] font-medium rounded"
                >
                  {loadingLocal ? 'Loading...' : 'Load Path'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      {/* RustFS Bucket Model Browser Modal */}
      {rustfsModalOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/40 z-50 flex items-center justify-center px-4"
          onClick={() => setRustfsModalOpen(false)}
        >
          <div
            className="w-full max-w-2xl bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 border-b border-[#E2E8F0]">
              <div>
                <h2 className="text-[15px] font-semibold text-[#0F1115] flex items-center gap-2">
                  <Cloud className="w-4 h-4 text-[#0078D4]" />
                  <span>
                    RustFS Object Storage
                    {rustfsStatus?.bucket || systemStatus?.rustfsBucket
                      ? ` (${rustfsStatus?.bucket || systemStatus?.rustfsBucket})`
                      : ''}
                  </span>
                </h2>
                <p className="text-[12px] text-[#5C6A79] mt-0.5">
                  Browse uploaded models, compiled TensorRT engines, and artifacts in RustFS.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setRustfsModalOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                {(['models', 'engines', ''] as const).map((pfx) => {
                  const active = rustfsPrefix === pfx;
                  return (
                    <button
                      key={pfx || 'all'}
                      type="button"
                      onClick={() => {
                        setRustfsPrefix(pfx);
                        void fetchRustfsObjects(pfx);
                      }}
                      className={`h-7 px-2.5 rounded text-[11.5px] font-mono border transition-colors ${
                        active
                          ? 'bg-[#0078D4] border-[#0078D4] text-white'
                          : 'bg-[#F8FAFC] border-[#CBD5E1] text-[#5C6A79] hover:text-[#0F1115]'
                      }`}
                    >
                      {pfx ? `${pfx}/` : 'All Objects'}
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                disabled={loadingRustfsList}
                onClick={() => fetchRustfsObjects()}
                className="h-7 px-2.5 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[11.5px] text-[#0F1115] flex items-center gap-1.5"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingRustfsList ? 'animate-spin' : ''}`} />
                <span>Refresh</span>
              </button>
            </div>

            {rustfsError && (
              <div className="px-3 py-2 bg-[#FDE7E9] border border-[#F5B7BC] rounded text-[11.5px] font-mono text-[#A80000]">
                {rustfsError}
              </div>
            )}

            <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md max-h-64 overflow-y-auto divide-y divide-[#E2E8F0]">
              {!rustfsStatus?.configured && !systemStatus?.rustfsConfigured ? (
                <div className="py-8 px-4 text-center text-[12px] font-mono text-[#5C6A79]">
                  RustFS is not configured. Set RUSTFS_ENDPOINT, RUSTFS_BUCKET, RUSTFS_ACCESS_KEY,
                  and RUSTFS_SECRET_KEY in environment secrets.
                </div>
              ) : rustfsObjects.length === 0 ? (
                <div className="py-8 text-center text-[12px] font-mono text-[#5C6A79]">
                  {loadingRustfsList
                    ? 'Listing RustFS bucket objects...'
                    : 'No objects found under this prefix.'}
                </div>
              ) : (
                rustfsObjects.map((obj) => {
                  const isInspectable = /\.(onnx|pt|pth)$/i.test(obj.key);
                  return (
                    <div
                      key={obj.key}
                      className="px-3 py-2.5 flex items-center justify-between gap-3 hover:bg-[#EDF2F7]"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[12px] text-[#0F1115] truncate">
                            {obj.filename}
                          </span>
                          <span className="font-mono text-[10.5px] text-[#5C6A79] tabular-nums">
                            {obj.sizeMb} MB
                          </span>
                        </div>
                        <div className="font-mono text-[10.5px] text-[#8B949E] truncate mt-0.5">
                          {obj.key}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {isInspectable && (
                          <button
                            type="button"
                            disabled={loadingRustfsKey === obj.key}
                            onClick={() => handleInspectRustfsModel(obj.key)}
                            className="h-7 px-3 bg-[#0078D4] hover:bg-[#106EBE] disabled:opacity-60 text-white text-[11.5px] font-medium rounded"
                          >
                            {loadingRustfsKey === obj.key ? 'Loading...' : 'Inspect'}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleDownloadRustfsObject(obj.key)}
                          title="Download"
                          className="h-7 w-7 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#5C6A79] hover:text-[#0F1115] rounded flex items-center justify-center"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteRustfsObject(obj.key)}
                          title="Delete object"
                          className="h-7 w-7 bg-[#FFFFFF] hover:bg-[#FDE7E9] border border-[#CBD5E1] text-[#A80000] rounded flex items-center justify-center"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
