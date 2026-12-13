import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import {
  addEdge,
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  getBezierPath,
  Handle,
  Position,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Code2,
  Copy,
  Eye,
  Globe,
  Play,
  Save,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import {
  buildEdgeDataForPorts,
  getNodeInputs,
  getNodeOutputs,
  isPortConnectionCompatible,
  PORT_TYPE_META,
  validatePipelineGraph,
} from '../utils/graphValidation';
import { getDefaultCudaCodeForTemplate } from '../utils/cudaTemplates';
import { getNodeCanvasIcon, LIBRARY_ITEMS, type LibraryTemplate } from './NodeLibraryCatalog';
import type {
  NodeDebugSnapshot,
  PipelineEdgeData,
  PipelineNodeData,
  RtspEgressStatus,
  SystemLogEntry,
  TelemetrySnapshot,
  WorkerInfo,
  WorkspaceDebugSnapshot,
  WorkspaceItem,
} from '../types/studio';

interface NodeEditorViewProps {
  workspace: WorkspaceItem | null;
  onSaveGraph: (workspaceId: string, graph: WorkspaceItem['graph']) => Promise<void>;
  onCreateWorkspace: () => void;
  authFetch: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
  telemetry: TelemetrySnapshot | null;
  logs: SystemLogEntry[];
  worker?: WorkerInfo | null;
  rtspEgress?: RtspEgressStatus | null;
  isPipelineRunning?: boolean;
  nodeDebug?: WorkspaceDebugSnapshot | null;
}

const NodeDebugContext = createContext<{
  enabled: boolean;
  nodes: Record<string, NodeDebugSnapshot>;
}>({ enabled: false, nodes: {} });

const DEFAULT_CU_TEMPLATE = `extern "C" __global__
void custom_nv12_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        dst[y * width + x] = src[y * width + x];
    }
}`;

const CATEGORY_HEADER_STYLES: Record<
  PipelineNodeData['category'],
  { bg: string; text: string; badgeBg: string; badgeBorder: string }
> = {
  source: {
    bg: '#E2E8F0',
    text: '#1E293B',
    badgeBg: '#FFFFFF',
    badgeBorder: '#CBD5E1',
  },
  cuda: {
    bg: '#E0F2FE',
    text: '#0369A1',
    badgeBg: '#FFFFFF',
    badgeBorder: '#BAE6FD',
  },
  tensorrt: {
    bg: '#DCFCE7',
    text: '#15803D',
    badgeBg: '#FFFFFF',
    badgeBorder: '#BBF7D0',
  },
  deepstream: {
    bg: '#FEF3C7',
    text: '#B45309',
    badgeBg: '#FFFFFF',
    badgeBorder: '#FDE68A',
  },
  sink: {
    bg: '#F3E8FF',
    text: '#6D28D9',
    badgeBg: '#FFFFFF',
    badgeBorder: '#E9D5FF',
  },
};

function getSwimlaneColor(color: string | undefined, lane: string, label = ''): string {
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

function formatDockNsightDuration(ms: number): string {
  if (ms > 0 && ms < 0.1) {
    return `${(ms * 1000).toFixed(1)} µs`;
  }
  return `${ms.toFixed(3)} ms`;
}

function PipelineNode({ id, data, selected }: NodeProps<Node<PipelineNodeData>>) {
  const inputs = getNodeInputs(data);
  const outputs = getNodeOutputs(data);
  const rows = Math.max(inputs.length, outputs.length, 1);
  const catStyle = CATEGORY_HEADER_STYLES[data.category] || CATEGORY_HEADER_STYLES.source;
  const debugCtx = useContext(NodeDebugContext);
  const dbg = debugCtx.enabled ? debugCtx.nodes[id] : undefined;

  return (
    <div
      className={`min-w-[264px] max-w-[304px] bg-[#FFFFFF] rounded-lg overflow-hidden transition-colors ${
        selected
          ? 'border-[1.5px] border-[#0078D4]'
          : 'border border-[#CBD5E1] hover:border-[#94A3B8]'
      }`}
    >
      {/* Pastel Category Header Strip with n8n-style Left Icon Tile */}
      <div
        className="px-3 py-2.5 border-b border-[#E2E8F0] flex items-center gap-2.5"
        style={{ backgroundColor: catStyle.bg }}
      >
        <div
          className="w-9 h-9 rounded-md bg-[#FFFFFF] border flex items-center justify-center shrink-0"
          style={{
            borderColor: catStyle.badgeBorder,
            color: catStyle.text,
          }}
        >
          {getNodeCanvasIcon(data.templateId, data.category, data.label)}
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[12px] font-semibold leading-tight truncate" style={{ color: catStyle.text }}>
            {data.label}
          </div>
          <div className="text-[10px] text-[#5C6A79] leading-tight truncate mt-0.5">
            {data.subtitle}
          </div>
        </div>
        <span
          className="px-1.5 py-0.5 text-[9px] font-mono rounded border uppercase shrink-0 self-start"
          style={{
            backgroundColor: catStyle.badgeBg,
            borderColor: catStyle.badgeBorder,
            color: catStyle.text,
          }}
        >
          {data.category}
        </span>
      </div>

      {/* Separated Typed Input & Output Ports */}
      <div className="py-2 space-y-1.5 bg-[#FFFFFF]">
        {Array.from({ length: rows }).map((_, rowIdx) => {
          const inp = inputs[rowIdx];
          const out = outputs[rowIdx];
          const inpMeta = inp ? PORT_TYPE_META[inp.dataType] : null;
          const outMeta = out ? PORT_TYPE_META[out.dataType] : null;

          return (
            <div
              key={rowIdx}
              className="relative flex items-center justify-between gap-3 px-3 min-h-[20px]"
            >
              {/* Left Input Port */}
              {inp && inpMeta ? (
                <div className="flex items-center gap-1.5 min-w-0">
                  <Handle
                    id={inp.id}
                    type="target"
                    position={Position.Left}
                    style={{
                      backgroundColor: inpMeta.color,
                      borderColor: '#FFFFFF',
                      top: '50%',
                    }}
                    className="!w-2.5 !h-2.5 !border-2"
                  />
                  <span
                    className="w-1.5 h-1.5 rounded-sm shrink-0"
                    style={{ backgroundColor: inpMeta.color }}
                  />
                  <span className="text-[10px] font-mono text-[#0F1115] truncate">
                    {inp.label}
                  </span>
                </div>
              ) : (
                <div />
              )}

              {/* Right Output Port */}
              {out && outMeta ? (
                <div className="flex items-center gap-1.5 min-w-0 justify-end">
                  <span className="text-[10px] font-mono text-[#0F1115] truncate">
                    {out.label}
                  </span>
                  <span
                    className="text-[8.5px] font-mono px-1 rounded border shrink-0"
                    style={{
                      color: outMeta.color,
                      borderColor: `${outMeta.color}44`,
                      backgroundColor: `${outMeta.color}12`,
                    }}
                  >
                    {outMeta.shortLabel}
                  </span>
                  <Handle
                    id={out.id}
                    type="source"
                    position={Position.Right}
                    style={{
                      backgroundColor: outMeta.color,
                      borderColor: '#FFFFFF',
                      top: '50%',
                    }}
                    className="!w-2.5 !h-2.5 !border-2"
                  />
                </div>
              ) : (
                <div />
              )}
            </div>
          );
        })}
      </div>

      {dbg && (
        <div className="px-2.5 py-2 bg-[#F8FAFC] border-t border-[#E2E8F0] space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[9.5px] font-mono">
            <span className="text-[#0078D4] font-semibold truncate">{dbg.summary || 'active'}</span>
            <span className="text-[#107C41] tabular-nums shrink-0">{dbg.execMs.toFixed(2)} ms</span>
          </div>
          {dbg.jpegBase64 && (
            <img
              src={`data:image/jpeg;base64,${dbg.jpegBase64}`}
              alt={`${data.label} preview`}
              className="w-full h-[96px] object-cover rounded border border-[#CBD5E1] bg-[#0F1115]"
            />
          )}
          {!dbg.jpegBase64 && dbg.json && (
            <div className="text-[9px] font-mono text-[#5C6A79] bg-[#FFFFFF] border border-[#E2E8F0] rounded px-1.5 py-1 line-clamp-2 break-all">
              {JSON.stringify(dbg.json)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function TensorEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  selected,
}: EdgeProps<Edge<PipelineEdgeData>>) {
  const [edgePath, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  });

  const meta = data?.dataType ? PORT_TYPE_META[data.dataType] : null;
  const strokeColor = selected ? '#0078D4' : meta?.color || '#64748B';
  const label = data ? `${meta?.shortLabel || data.dtype} · ${data.tensorShape}` : 'Edge';

  return (
    <>
      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: strokeColor,
          strokeWidth: selected ? 2.2 : 1.6,
          strokeDasharray: data?.dataType === 'metadata_json' ? '5 3' : undefined,
        }}
      />
      <EdgeLabelRenderer>
        <div
          style={{
            position: 'absolute',
            transform: `translate(-50%, -50%) translate(${labelX}px,${labelY}px)`,
            pointerEvents: 'all',
          }}
          className={`px-2 py-0.5 rounded text-[9.5px] font-mono tabular-nums whitespace-nowrap border cursor-pointer ${
            selected
              ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
              : 'bg-[#FFFFFF] border-[#CBD5E1] text-[#5C6A79] hover:border-[#94A3B8]'
          }`}
        >
          {label}
        </div>
      </EdgeLabelRenderer>
    </>
  );
}

const nodeTypes = { pipelineNode: PipelineNode };
const edgeTypes = { tensorEdge: TensorEdge };

export const NodeEditorView: React.FC<NodeEditorViewProps> = ({
  workspace,
  onSaveGraph,
  onCreateWorkspace,
  authFetch,
  telemetry,
  logs,
  worker,
  rtspEgress,
  isPipelineRunning = false,
  nodeDebug = null,
}) => {
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<PipelineNodeData>>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge<PipelineEdgeData>>([]);
  const [copiedRtsp, setCopiedRtsp] = useState(false);
  const [copiedHttp, setCopiedHttp] = useState(false);
  const [streamKeyInfo, setStreamKeyInfo] = useState<{
    workspaceId: string;
    mjpegPath: string;
  } | null>(null);
  const [showLivePreview, setShowLivePreview] = useState(false);
  const [showNodeDebugPreviews, setShowNodeDebugPreviews] = useState(true);
  const [previewFailed, setPreviewFailed] = useState(false);

  useEffect(() => {
    if (!workspace) {
      setNodes([]);
      setEdges([]);
      setStreamKeyInfo(null);
      setShowLivePreview(false);
      return;
    }
    setNodes(
      workspace.graph.nodes.map((n) => ({
        ...n,
        type: 'pipelineNode',
      })) as Node<PipelineNodeData>[],
    );
    setEdges(
      workspace.graph.edges.map((e) => ({
        ...e,
        type: 'tensorEdge',
      })) as Edge<PipelineEdgeData>[],
    );
    setShowLivePreview(false);
    setPreviewFailed(false);

    let cancelled = false;
    void authFetch(`/api/workspaces/${workspace.id}/stream-key`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { mjpegPath?: string } | null) => {
        if (!cancelled && data?.mjpegPath) {
          setStreamKeyInfo({ workspaceId: workspace.id, mjpegPath: data.mjpegPath });
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [workspace?.id]);

  useEffect(() => {
    if (isPipelineRunning) {
      setPreviewFailed(false);
    }
  }, [isPipelineRunning]);

  const [leftDrawerOpen, setLeftDrawerOpen] = useState(true);
  const [rightPanelOpen, setRightPanelOpen] = useState(true);
  const [bottomDockOpen, setBottomDockOpen] = useState(true);
  const [validationOpen, setValidationOpen] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [libraryQuery, setLibraryQuery] = useState('');
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  const [rightTab, setRightTab] = useState<'parameters' | 'stream' | 'profiling'>('parameters');
  const [dockTab, setDockTab] = useState<'timeline' | 'logs' | 'sm' | 'memory'>('timeline');
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const [cudaModalOpen, setCudaModalOpen] = useState(false);
  const [cudaCode, setCudaCode] = useState(DEFAULT_CU_TEMPLATE);
  const [cudaCompileResult, setCudaCompileResult] = useState<{
    success: boolean;
    diagnostics: string[];
  } | null>(null);
  const [compilingCuda, setCompilingCuda] = useState(false);

  const selectedNode = useMemo(
    () => (selectedNodeId ? nodes.find((n) => n.id === selectedNodeId) || null : null),
    [nodes, selectedNodeId],
  );

  const selectedEdge = useMemo(
    () => (selectedEdgeId ? edges.find((e) => e.id === selectedEdgeId) || null : null),
    [edges, selectedEdgeId],
  );

  const validation = useMemo(() => {
    return validatePipelineGraph({
      nodes: nodes as WorkspaceItem['graph']['nodes'],
      edges: edges as WorkspaceItem['graph']['edges'],
    });
  }, [nodes, edges]);

  const persistGraph = async (
    nextNodes: Node<PipelineNodeData>[],
    nextEdges: Edge<PipelineEdgeData>[],
  ) => {
    if (!workspace) return;
    setSaving(true);
    try {
      await onSaveGraph(workspace.id, {
        nodes: nextNodes as WorkspaceItem['graph']['nodes'],
        edges: nextEdges as WorkspaceItem['graph']['edges'],
      });
    } finally {
      setSaving(false);
    }
  };

  const isValidConnection = useCallback(
    (connection: Connection | Edge<PipelineEdgeData>) => {
      if (connection.source === connection.target) return false;
      const srcNode = nodes.find((n) => n.id === connection.source);
      const dstNode = nodes.find((n) => n.id === connection.target);
      if (!srcNode || !dstNode) return false;

      const srcPort = getNodeOutputs(srcNode.data).find((p) => p.id === connection.sourceHandle);
      const dstPort = getNodeInputs(dstNode.data).find((p) => p.id === connection.targetHandle);
      const compat = isPortConnectionCompatible(srcPort, dstPort);
      return compat.ok;
    },
    [nodes],
  );

  const onConnect = useCallback(
    (connection: Connection) => {
      setConnectError(null);
      const srcNode = nodes.find((n) => n.id === connection.source);
      const dstNode = nodes.find((n) => n.id === connection.target);
      if (!srcNode || !dstNode) return;

      const srcPort = getNodeOutputs(srcNode.data).find((p) => p.id === connection.sourceHandle);
      const dstPort = getNodeInputs(dstNode.data).find((p) => p.id === connection.targetHandle);
      const compat = isPortConnectionCompatible(srcPort, dstPort);
      if (!compat.ok || !srcPort || !dstPort) {
        setConnectError(compat.reason || 'Incompatible node port types.');
        return;
      }

      const edgeData = buildEdgeDataForPorts(srcPort, dstPort, srcNode.data);
      setEdges((eds) => {
        const updated = addEdge(
          {
            ...connection,
            type: 'tensorEdge',
            data: edgeData,
          },
          eds,
        );
        persistGraph(nodes, updated);
        return updated;
      });
    },
    [nodes, workspace?.id],
  );

  const addTemplateNode = (tpl: LibraryTemplate, pos?: { x: number; y: number }) => {
    if (!workspace) return;
    const newId = `node-${Date.now().toString().slice(-5)}`;
    const newNode: Node<PipelineNodeData> = {
      id: newId,
      type: 'pipelineNode',
      position: pos ?? {
        x: 100 + (nodes.length % 4) * 260,
        y: 80 + Math.floor(nodes.length / 4) * 140,
      },
      data: {
        templateId: tpl.id,
        label: tpl.label,
        category: tpl.category,
        subtitle: tpl.subtitle,
        metaLines: ['Stream_0 (Async)'],
        inputs: tpl.inputs,
        outputs: tpl.outputs,
        cudaCode: tpl.category === 'cuda' ? getDefaultCudaCodeForTemplate(tpl.id) : undefined,
        params: {
          precision: 'FP16',
          batchSize: 1,
          cudaStreamId: 'Stream_0 (Async)',
          memoryMb: null,
          devicePtr: null,
          executionTimeMs: null,
          ...tpl.defaultParams,
        },
        streamStats: {
          priority: 'Normal (0)',
          asyncMode: true,
          nvtxRange: `tv::${tpl.id}`,
          registerPressure: null,
          sharedMemKb: null,
        },
        profilingStats: {
          smOccupancyPct: null,
          tensorCorePct: null,
          dramThroughputGbs: null,
          avgLatencyMs: null,
          p99LatencyMs: null,
        },
      },
    };
    const nextNodes = [...nodes, newNode];
    setNodes(nextNodes);
    setSelectedNodeId(newId);
    setSelectedEdgeId(null);
    persistGraph(nextNodes, edges);
  };

  const deleteSelectedNode = () => {
    if (!selectedNode) return;
    const nextNodes = nodes.filter((n) => n.id !== selectedNode.id);
    const nextEdges = edges.filter(
      (e) => e.source !== selectedNode.id && e.target !== selectedNode.id,
    );
    setNodes(nextNodes);
    setEdges(nextEdges);
    setSelectedNodeId(null);
    persistGraph(nextNodes, nextEdges);
  };

  const deleteSelectedEdge = () => {
    if (!selectedEdge) return;
    const nextEdges = edges.filter((e) => e.id !== selectedEdge.id);
    setEdges(nextEdges);
    setSelectedEdgeId(null);
    persistGraph(nodes, nextEdges);
  };

  const updateSelectedNodeParam = (
    key: keyof PipelineNodeData['params'],
    value: string | number | boolean,
    shouldPersist = false,
  ) => {
    if (!selectedNode) return;
    const nextNodes = nodes.map((n) =>
      n.id === selectedNode.id
        ? {
            ...n,
            data: {
              ...n.data,
              params: { ...n.data.params, [key]: value },
            },
          }
        : n,
    );
    setNodes(nextNodes);
    if (shouldPersist) {
      persistGraph(nextNodes, edges);
    }
  };

  const updateStreamStat = (key: 'priority' | 'asyncMode' | 'nvtxRange', value: string | boolean) => {
    if (!selectedNode) return;
    const nextNodes = nodes.map((n) =>
      n.id === selectedNode.id
        ? {
            ...n,
            data: {
              ...n.data,
              streamStats: {
                priority: n.data.streamStats?.priority || 'Normal (0)',
                asyncMode: n.data.streamStats?.asyncMode ?? true,
                nvtxRange: n.data.streamStats?.nvtxRange || 'tv::op',
                registerPressure: n.data.streamStats?.registerPressure ?? null,
                sharedMemKb: n.data.streamStats?.sharedMemKb ?? null,
                [key]: value,
              },
            },
          }
        : n,
    );
    setNodes(nextNodes);
    persistGraph(nextNodes, edges);
  };

  const handleCompileCuda = async () => {
    setCompilingCuda(true);
    setCudaCompileResult(null);
    try {
      const res = await authFetch('/api/cuda/compile', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          kernelName: selectedNode?.data.label || 'custom_kernel.cu',
          code: cudaCode,
        }),
      });
      const data = (await res.json()) as {
        success: boolean;
        diagnostics: string[];
        registersPerThread?: number | null;
        sharedMemBytes?: number | null;
      };
      setCudaCompileResult({
        success: Boolean(data.success),
        diagnostics: data.diagnostics || [],
      });
      if (selectedNode) {
        const nextNodes = nodes.map((n) =>
          n.id === selectedNode.id
            ? {
                ...n,
                data: {
                  ...n.data,
                  cudaCode,
                  streamStats: {
                    priority: n.data.streamStats?.priority || 'Normal (0)',
                    asyncMode: n.data.streamStats?.asyncMode ?? true,
                    nvtxRange: n.data.streamStats?.nvtxRange || 'tv::cuda',
                    registerPressure:
                      data.registersPerThread !== null && data.registersPerThread !== undefined
                        ? `${data.registersPerThread} regs/thread`
                        : n.data.streamStats?.registerPressure || null,
                    sharedMemKb:
                      data.sharedMemBytes !== null && data.sharedMemBytes !== undefined
                        ? Math.round((data.sharedMemBytes / 1024) * 100) / 100
                        : n.data.streamStats?.sharedMemKb || null,
                  },
                },
              }
            : n,
        );
        setNodes(nextNodes);
        persistGraph(nextNodes, edges);
      }
    } finally {
      setCompilingCuda(false);
    }
  };

  const groups: Array<LibraryTemplate['group']> = [
    'SOURCES',
    'DEEPSTREAM',
    'CUDA KERNELS (.cu)',
    'TENSORRT',
    'SINKS & OUTPUTS',
  ];

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center bg-[#F3F4F6] p-6">
        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-8 text-center max-w-md">
          <h2 className="text-[16px] font-semibold text-[#0F1115]">No Workspace Active</h2>
          <p className="text-[12.5px] text-[#5C6A79] mt-1.5">
            Create a workspace first to compose a CUDA, TensorRT, or DeepStream execution graph.
          </p>
          <button
            type="button"
            onClick={onCreateWorkspace}
            className="mt-4 h-9 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12.5px] font-medium rounded-md"
          >
            Create Workspace
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col overflow-hidden bg-[#F3F4F6]">
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Node Library */}
        {leftDrawerOpen ? (
          <aside className="w-[248px] shrink-0 bg-[#F8FAFC] border-r border-[#E2E8F0] flex flex-col overflow-hidden">
            <div className="h-10 px-3 bg-[#FFFFFF] border-b border-[#E2E8F0] flex items-center justify-between shrink-0">
              <span className="text-[11px] font-semibold tracking-wider text-[#0F1115]">
                NODE LIBRARY ({LIBRARY_ITEMS.length})
              </span>
              <button
                type="button"
                onClick={() => setLeftDrawerOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
            </div>

            <div className="p-2.5 border-b border-[#E2E8F0] bg-[#FFFFFF] shrink-0 space-y-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[#8B949E] absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={libraryQuery}
                  onChange={(e) => setLibraryQuery(e.target.value)}
                  placeholder="Search node library..."
                  className="w-full h-8 pl-8 pr-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[11.5px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                />
              </div>
              <div className="flex flex-wrap gap-2 text-[9.5px] font-mono">
                {(['video_stream', 'cuda_memory', 'tensor', 'metadata_json'] as const).map((dt) => (
                  <span key={dt} className="flex items-center gap-1 text-[#5C6A79]">
                    <span
                      className="w-2 h-2 rounded-sm"
                      style={{ backgroundColor: PORT_TYPE_META[dt].color }}
                    />
                    {PORT_TYPE_META[dt].shortLabel}
                  </span>
                ))}
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-2.5 space-y-3">
              {groups.map((grp) => {
                const items = LIBRARY_ITEMS.filter(
                  (item) =>
                    item.group === grp &&
                    item.label.toLowerCase().includes(libraryQuery.toLowerCase()),
                );
                if (items.length === 0) return null;
                const collapsed = Boolean(collapsedGroups[grp]);
                return (
                  <div key={grp}>
                    <button
                      type="button"
                      onClick={() =>
                        setCollapsedGroups((prev) => ({ ...prev, [grp]: !prev[grp] }))
                      }
                      className="w-full flex items-center gap-1.5 text-[10.5px] font-semibold tracking-wider text-[#5C6A79] hover:text-[#0F1115] mb-1.5"
                    >
                      {collapsed ? (
                        <ChevronRight className="w-3 h-3" />
                      ) : (
                        <ChevronDown className="w-3 h-3" />
                      )}
                      <span>{grp}</span>
                    </button>

                    {!collapsed && (
                      <div className="space-y-1 pl-1">
                        {items.map((item) => (
                          <button
                            key={item.id}
                            type="button"
                            draggable
                            onDragStart={(e) => {
                              e.dataTransfer.setData('application/tv-node', item.id);
                              e.dataTransfer.effectAllowed = 'move';
                            }}
                            onClick={() => addTemplateNode(item)}
                            className="w-full px-2 py-1.5 rounded-md hover:bg-[#EBF5FF] flex items-center gap-2 text-left text-[11.5px] text-[#0F1115] hover:text-[#0078D4] transition-colors group"
                          >
                            <span className="text-[#5C6A79] group-hover:text-[#0078D4] shrink-0">
                              {item.icon}
                            </span>
                            <span className="truncate">{item.label}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </aside>
        ) : (
          <div className="w-9 shrink-0 bg-[#F8FAFC] border-r border-[#E2E8F0] flex flex-col items-center pt-2.5">
            <button
              type="button"
              onClick={() => setLeftDrawerOpen(true)}
              className="p-1.5 rounded hover:bg-[#EDF2F7] text-[#5C6A79] hover:text-[#0F1115]"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Center React Flow Canvas */}
        <div
          className="flex-1 relative min-w-0 tv-line-grid"
          onDragOver={(e) => {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
          }}
          onDrop={(e) => {
            e.preventDefault();
            const tplId = e.dataTransfer.getData('application/tv-node');
            const tpl = LIBRARY_ITEMS.find((i) => i.id === tplId);
            if (!tpl) return;
            const bounds = e.currentTarget.getBoundingClientRect();
            addTemplateNode(tpl, {
              x: e.clientX - bounds.left - 110,
              y: e.clientY - bounds.top - 40,
            });
          }}
        >
          <NodeDebugContext.Provider
            value={{
              enabled: Boolean(isPipelineRunning && showNodeDebugPreviews),
              nodes: nodeDebug?.nodes || {},
            }}
          >
            <ReactFlow
              nodes={nodes}
              edges={edges}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onNodeDragStop={() => persistGraph(nodes, edges)}
              onConnect={onConnect}
              isValidConnection={isValidConnection}
              nodeTypes={nodeTypes}
              edgeTypes={edgeTypes}
              onNodeClick={(_e, node) => {
                setSelectedNodeId(node.id);
                setSelectedEdgeId(null);
                setRightPanelOpen(true);
              }}
              onEdgeClick={(_e, edge) => {
                setSelectedEdgeId(edge.id);
                setSelectedNodeId(null);
                setRightPanelOpen(true);
              }}
              fitView
              fitViewOptions={{ padding: 0.25 }}
            >
              <Background
                variant={BackgroundVariant.Lines}
                color="#E2E8F0"
                bgColor="#F8FAFC"
                gap={24}
                lineWidth={1}
              />
              <Controls position="bottom-left" />
            </ReactFlow>
          </NodeDebugContext.Provider>

          {/* Top-Left Live Interconnect Validation Badge */}
          <div className="absolute top-3 left-3 z-10 flex flex-col gap-2 max-w-md">
            <button
              type="button"
              onClick={() => setValidationOpen((v) => !v)}
              className={`h-8 px-3 rounded-md border text-[11.5px] font-mono tabular-nums flex items-center gap-2 ${
                validation.valid
                  ? 'bg-[#E6F4EA] border-[#107C41]/40 text-[#107C41]'
                  : 'bg-[#FDE7E9] border-[#A80000]/40 text-[#A80000]'
              }`}
            >
              {validation.valid ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[#107C41]" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-[#A80000]" />
              )}
              <span>
                {validation.valid
                  ? `Execution Graph Valid (${edges.length} links${
                      validation.warnings.length ? `, ${validation.warnings.length} warn` : ''
                    })`
                  : `Graph Invalid (${validation.errors.length} error${
                      validation.errors.length === 1 ? '' : 's'
                    })`}
              </span>
            </button>

            {connectError && (
              <div className="bg-[#FDE7E9] border border-[#A80000]/50 rounded-md px-3 py-2 text-[11px] font-mono text-[#A80000] flex items-start justify-between gap-2">
                <span>{connectError}</span>
                <button type="button" onClick={() => setConnectError(null)}>
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {validationOpen && (
              <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3 text-[11px] font-mono space-y-1.5 max-h-56 overflow-y-auto">
                <div className="text-[#0F1115] font-semibold">Interconnect Diagnostics</div>
                {validation.errors.length === 0 && validation.warnings.length === 0 && (
                  <div className="text-[#107C41]">
                    All port types (Stream / CUDA Mem / Tensor / JSON) &amp; DAG paths verified.
                  </div>
                )}
                {validation.errors.map((err, i) => (
                  <div key={`e-${i}`} className="text-[#A80000]">
                    [ERR] {err.message}
                  </div>
                ))}
                {validation.warnings.map((w, i) => (
                  <div key={`w-${i}`} className="text-[#D83B01]">
                    [WARN] {w.message}
                  </div>
                ))}
                {validation.executionOrder.length > 0 && (
                  <div className="pt-1 border-t border-[#E2E8F0] text-[#5C6A79]">
                    Topo Order:{' '}
                    {validation.executionOrder
                      .map((id) => nodes.find((n) => n.id === id)?.data.label || id)
                      .join(' → ')}
                  </div>
                )}
              </div>
            )}
          </div>

          {nodes.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg px-5 py-4 text-center max-w-sm">
                <div className="text-[13px] font-medium text-[#0F1115]">Empty Execution Graph</div>
                <div className="text-[11.5px] text-[#5C6A79] mt-1">
                  Add Sources, DeepStream, CUDA Kernels, TensorRT nodes, and Sinks. Connect matching
                  port types (Stream, CUDA Mem, Tensor, JSON).
                </div>
              </div>
            </div>
          )}

          {/* Top-Right Save & Debug Preview Actions */}
          <div className="absolute top-3 right-3 flex items-center gap-2 z-10">
            <button
              type="button"
              onClick={() => setShowNodeDebugPreviews((v) => !v)}
              title="Toggle per-node live visual/tensor debug previews on canvas"
              className={`h-8 px-2.5 rounded-md border text-[11.5px] font-medium flex items-center gap-1.5 transition-colors ${
                showNodeDebugPreviews
                  ? 'bg-[#EBF5FF] border-[#0078D4]/50 text-[#0078D4]'
                  : 'bg-[#FFFFFF] border-[#CBD5E1] text-[#5C6A79] hover:bg-[#EDF2F7]'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              <span>Node Previews</span>
            </button>
            <button
              type="button"
              onClick={() => persistGraph(nodes, edges)}
              disabled={saving}
              className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[11.5px] font-medium text-[#0F1115] flex items-center gap-1.5"
            >
              <Save className="w-3.5 h-3.5 text-[#5C6A79]" />
              <span>{saving ? 'Saving...' : 'Save Graph'}</span>
            </button>
            {!rightPanelOpen && (
              <button
                type="button"
                onClick={() => setRightPanelOpen(true)}
                className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[11.5px] font-medium text-[#0F1115]"
              >
                Node Properties
              </button>
            )}
          </div>
        </div>

        {/* Right Node-Level Settings & Properties Panel */}
        {rightPanelOpen && (
          <aside className="w-[300px] shrink-0 bg-[#F8FAFC] border-l border-[#E2E8F0] flex flex-col overflow-hidden">
            <div className="h-10 px-3.5 bg-[#FFFFFF] border-b border-[#E2E8F0] flex items-center justify-between shrink-0">
              <span className="text-[12.5px] font-semibold text-[#0F1115] truncate">
                {selectedEdge
                  ? `Edge: ${selectedEdge.data?.sourcePortLabel || selectedEdge.data?.dtype || 'Link'}`
                  : selectedNode
                    ? `Node Settings: ${selectedNode.data.label}`
                    : 'Node Properties'}
              </span>
              <button
                type="button"
                onClick={() => setRightPanelOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {!selectedNode && !selectedEdge ? (
              <div className="p-4 text-[12px] text-[#5C6A79]">
                Select any node or edge on the canvas to configure node-level CUDA, TensorRT, or
                DeepStream settings.
              </div>
            ) : selectedEdge ? (
              <div className="p-3.5 space-y-3 text-[12px] overflow-y-auto">
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5">
                  <div className="text-[10.5px] text-[#5C6A79]">Interconnect Data Type</div>
                  <div className="font-mono text-[#0F1115] mt-0.5">
                    {selectedEdge.data?.dataType
                      ? PORT_TYPE_META[selectedEdge.data.dataType].label
                      : selectedEdge.data?.dtype}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5">
                  <div className="text-[10.5px] text-[#5C6A79]">Payload / Shape</div>
                  <div className="font-mono text-[#0F1115] tabular-nums mt-0.5">
                    {selectedEdge.data?.tensorShape}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5">
                  <div className="text-[10.5px] text-[#5C6A79]">Memory Location</div>
                  <div className="font-mono text-[#107C41] mt-0.5">
                    {selectedEdge.data?.memoryLocation}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={deleteSelectedEdge}
                  className="w-full h-8 bg-[#FFFFFF] hover:bg-[#FDE7E9] border border-[#CBD5E1] hover:border-[#A80000]/40 text-[#A80000] text-[12px] font-medium rounded-md flex items-center justify-center gap-1.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Disconnect Edge</span>
                </button>
              </div>
            ) : (
              selectedNode && (
                <>
                  <div className="flex bg-[#FFFFFF] border-b border-[#E2E8F0] px-2 shrink-0">
                    {(
                      [
                        ['parameters', 'Node Config'],
                        ['stream', 'CUDA Stream'],
                        ['profiling', 'Profiling'],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setRightTab(key)}
                        className={`px-2.5 py-2 text-[11.5px] font-medium border-b-2 transition-colors ${
                          rightTab === key
                            ? 'text-[#0078D4] border-[#0078D4]'
                            : 'text-[#5C6A79] border-transparent hover:text-[#0F1115]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div className="flex-1 overflow-y-auto p-3.5 space-y-3 text-[12px]">
                    {rightTab === 'parameters' && (
                      <>
                        {selectedNode.data.params.rtspUrl !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              RTSP URI
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.rtspUrl}
                              onChange={(e) => updateSelectedNodeParam('rtspUrl', e.target.value)}
                              onBlur={() => persistGraph(nodes, edges)}
                              placeholder="rtsp://..."
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.filePath !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Source File Path
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.filePath}
                              onChange={(e) => updateSelectedNodeParam('filePath', e.target.value)}
                              onBlur={() => persistGraph(nodes, edges)}
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.resolution !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Frame Resolution
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.resolution}
                              onChange={(e) =>
                                updateSelectedNodeParam('resolution', e.target.value)
                              }
                              onBlur={() => persistGraph(nodes, edges)}
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.muxWidth !== undefined && (
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                                Mux Width
                              </label>
                              <input
                                type="number"
                                value={selectedNode.data.params.muxWidth}
                                onChange={(e) =>
                                  updateSelectedNodeParam(
                                    'muxWidth',
                                    Number(e.target.value) || 1920,
                                  )
                                }
                                onBlur={() => persistGraph(nodes, edges)}
                                className="w-full h-8 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono tabular-nums text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                              />
                            </div>
                            <div>
                              <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                                Mux Height
                              </label>
                              <input
                                type="number"
                                value={selectedNode.data.params.muxHeight}
                                onChange={(e) =>
                                  updateSelectedNodeParam(
                                    'muxHeight',
                                    Number(e.target.value) || 1080,
                                  )
                                }
                                onBlur={() => persistGraph(nodes, edges)}
                                className="w-full h-8 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono tabular-nums text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                              />
                            </div>
                          </div>
                        )}

                        {selectedNode.data.params.trackerType !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Tracker Backend
                            </label>
                            <select
                              value={selectedNode.data.params.trackerType}
                              onChange={(e) =>
                                updateSelectedNodeParam('trackerType', e.target.value, true)
                              }
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            >
                              <option value="ByteTrack">ByteTrack (IOU)</option>
                              <option value="NvDCF">NvDCF (Visual + KF)</option>
                              <option value="IOU">Fast IOU</option>
                            </select>
                          </div>
                        )}

                        {selectedNode.data.params.osdBoxThickness !== undefined && (
                          <div className="space-y-2">
                            <label className="flex items-center gap-2 text-[11.5px] text-[#0F1115]">
                              <input
                                type="checkbox"
                                checked={Boolean(selectedNode.data.params.osdShowLabels)}
                                onChange={(e) =>
                                  updateSelectedNodeParam('osdShowLabels', e.target.checked, true)
                                }
                                className="accent-[#0078D4]"
                              />
                              <span>Render Class &amp; Confidence Labels</span>
                            </label>
                          </div>
                        )}

                        {selectedNode.data.params.modelPath !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Engine / ONNX / .pt Path
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.modelPath}
                              onChange={(e) => updateSelectedNodeParam('modelPath', e.target.value)}
                              onBlur={() => persistGraph(nodes, edges)}
                              placeholder="data/models/model.fp16.engine"
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.confidence !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Confidence Threshold
                            </label>
                            <input
                              type="number"
                              step={0.05}
                              min={0.05}
                              max={0.99}
                              value={selectedNode.data.params.confidence}
                              onChange={(e) =>
                                updateSelectedNodeParam(
                                  'confidence',
                                  Number(e.target.value) || 0.4,
                                )
                              }
                              onBlur={() => persistGraph(nodes, edges)}
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono tabular-nums text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.kernelBlockDim !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              CUDA Block Dimensions
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.kernelBlockDim}
                              onChange={(e) =>
                                updateSelectedNodeParam('kernelBlockDim', e.target.value)
                              }
                              onBlur={() => persistGraph(nodes, edges)}
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {selectedNode.data.params.codec !== undefined && (
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                                Codec
                              </label>
                              <select
                                value={selectedNode.data.params.codec}
                                onChange={(e) =>
                                  updateSelectedNodeParam('codec', e.target.value, true)
                                }
                                className="w-full h-8 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                              >
                                <option>H.264</option>
                                <option>H.265</option>
                                <option>AV1</option>
                              </select>
                            </div>
                            {selectedNode.data.params.bitrate !== undefined && (
                              <div>
                                <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                                  Bitrate
                                </label>
                                <input
                                  type="text"
                                  value={selectedNode.data.params.bitrate}
                                  onChange={(e) =>
                                    updateSelectedNodeParam('bitrate', e.target.value)
                                  }
                                  onBlur={() => persistGraph(nodes, edges)}
                                  className="w-full h-8 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                                />
                              </div>
                            )}
                          </div>
                        )}

                        {(selectedNode.data.templateId === 'lib-sink-rtsp' ||
                          (selectedNode.data.category === 'sink' &&
                            selectedNode.data.label.toLowerCase().includes('rtsp'))) &&
                          (() => {
                            const bindHost =
                              selectedNode.data.params.rtspBindHost ?? '0.0.0.0';
                            const rtspPort = selectedNode.data.params.rtspPort ?? 8554;
                            const rawMount =
                              selectedNode.data.params.rtspMountPath ?? '/tensorstreamer/live';
                            const mountPath = rawMount.startsWith('/')
                              ? rawMount
                              : `/${rawMount}`;
                            const rtspProto =
                              selectedNode.data.params.rtspProtocol ?? 'RTSP (TCP/UDP)';
                            const liveMatchesWs =
                              rtspEgress && rtspEgress.workspaceId === workspace.id;
                            const displayHost =
                              bindHost && bindHost !== '0.0.0.0' && bindHost !== '::'
                                ? bindHost
                                : liveMatchesWs && rtspEgress.rtspUrl
                                  ? (() => {
                                      try {
                                        return new URL(rtspEgress.rtspUrl).hostname;
                                      } catch {
                                        return window.location.hostname || '127.0.0.1';
                                      }
                                    })()
                                  : window.location.hostname || '127.0.0.1';
                            const localRtspUrl = `rtsp://${displayHost}:${rtspPort}${mountPath}`;
                            const publicRtspUrl = liveMatchesWs ? rtspEgress?.publicRtspUrl || null : null;
                            const effectiveRtspUrl = publicRtspUrl || localRtspUrl;
                            const activeMjpegPath =
                              streamKeyInfo && streamKeyInfo.workspaceId === workspace.id
                                ? streamKeyInfo.mjpegPath
                                : '';
                            const httpMjpegUrl = activeMjpegPath
                              ? `${window.location.origin}${activeMjpegPath}`
                              : '';
                            const isNgrokHost = window.location.hostname.includes('ngrok');
                            const hasNativeRtsp = Boolean(
                              liveMatchesWs &&
                                rtspEgress?.active &&
                                (rtspEgress.backend === 'gst-rtsp-server' ||
                                  rtspEgress.backend === 'mediamtx-ffmpeg'),
                            );
                            const hasHttpOnly = Boolean(
                              liveMatchesWs &&
                                rtspEgress?.active &&
                                rtspEgress.backend === 'mjpeg-http',
                            );

                            return (
                              <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5 space-y-2.5">
                                <div className="flex items-center justify-between gap-2">
                                  <span className="text-[11px] font-semibold text-[#0F1115] flex items-center gap-1.5">
                                    <Globe className="w-3.5 h-3.5 text-[#0078D4]" />
                                    <span>Stream Egress Endpoints</span>
                                  </span>
                                  <span
                                    className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono border ${
                                      hasNativeRtsp
                                        ? 'bg-[#E6F4EA] border-[#107C41]/40 text-[#107C41]'
                                        : hasHttpOnly
                                          ? 'bg-[#EBF5FF] border-[#0078D4]/40 text-[#0078D4]'
                                          : 'bg-[#EDF2F7] border-[#CBD5E1] text-[#5C6A79]'
                                    }`}
                                  >
                                    {hasNativeRtsp
                                      ? rtspEgress?.backend === 'mediamtx-ffmpeg'
                                        ? 'RTSP + HTTP Live'
                                        : 'GstRtsp Live'
                                      : hasHttpOnly
                                        ? 'HTTP MJPEG Live'
                                        : isPipelineRunning
                                          ? 'Starting...'
                                          : 'Idle'}
                                  </span>
                                </div>

                                <div className="grid grid-cols-3 gap-2">
                                  <div className="col-span-2">
                                    <label className="block text-[10.5px] font-medium text-[#5C6A79] mb-1">
                                      Bind Host / IP
                                    </label>
                                    <input
                                      type="text"
                                      value={bindHost}
                                      onChange={(e) =>
                                        updateSelectedNodeParam('rtspBindHost', e.target.value)
                                      }
                                      onBlur={() => persistGraph(nodes, edges)}
                                      placeholder="0.0.0.0"
                                      className="w-full h-7 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded font-mono text-[11px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                                    />
                                  </div>
                                  <div>
                                    <label className="block text-[10.5px] font-medium text-[#5C6A79] mb-1">
                                      Port
                                    </label>
                                    <input
                                      type="number"
                                      min={1024}
                                      max={65535}
                                      value={rtspPort}
                                      onChange={(e) =>
                                        updateSelectedNodeParam(
                                          'rtspPort',
                                          Number(e.target.value) || 8554,
                                        )
                                      }
                                      onBlur={() => persistGraph(nodes, edges)}
                                      className="w-full h-7 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded font-mono tabular-nums text-[11px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                                    />
                                  </div>
                                </div>

                                <div className="grid grid-cols-2 gap-2">
                                  <div>
                                    <label className="block text-[10.5px] font-medium text-[#5C6A79] mb-1">
                                      Mount Path
                                    </label>
                                    <input
                                      type="text"
                                      value={rawMount}
                                      onChange={(e) =>
                                        updateSelectedNodeParam('rtspMountPath', e.target.value)
                                      }
                                      onBlur={() => persistGraph(nodes, edges)}
                                      placeholder="/tensorstreamer/live"
                                      className="w-full h-7 px-2 bg-[#EDF2F7] border border-[#CBD5E1] rounded font-mono text-[11px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                                    />
                                  </div>
                                  <div>
                                    <label className="block text-[10.5px] font-medium text-[#5C6A79] mb-1">
                                      Transport
                                    </label>
                                    <select
                                      value={rtspProto}
                                      onChange={(e) =>
                                        updateSelectedNodeParam(
                                          'rtspProtocol',
                                          e.target.value,
                                          true,
                                        )
                                      }
                                      className="w-full h-7 px-1.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded text-[11px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                                    >
                                      <option value="RTSP (TCP/UDP)">RTSP (TCP/UDP)</option>
                                      <option value="RTSP over TCP">RTSP over TCP</option>
                                    </select>
                                  </div>
                                </div>

                                {/* 1. Ngrok-Compatible HTTP MJPEG Stream (Port 3000) */}
                                {httpMjpegUrl && (
                                  <div className="bg-[#EBF5FF]/50 border border-[#0078D4]/30 rounded p-2 space-y-1.5">
                                    <div className="flex items-center justify-between gap-1">
                                      <span className="text-[10px] font-mono font-semibold text-[#0078D4]">
                                        HTTP STREAM (NGROK PORT 3000 READY)
                                      </span>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          void navigator.clipboard.writeText(httpMjpegUrl);
                                          setCopiedHttp(true);
                                          setTimeout(() => setCopiedHttp(false), 1500);
                                        }}
                                        className="text-[10px] font-mono text-[#0078D4] hover:underline flex items-center gap-1"
                                      >
                                        {copiedHttp ? (
                                          <>
                                            <Check className="w-3 h-3" />
                                            <span>Copied</span>
                                          </>
                                        ) : (
                                          <>
                                            <Copy className="w-3 h-3" />
                                            <span>Copy HTTP</span>
                                          </>
                                        )}
                                      </button>
                                    </div>
                                    <div className="font-mono text-[10px] text-[#0F1115] break-all select-all line-clamp-2">
                                      {httpMjpegUrl}
                                    </div>
                                    <div className="flex items-center justify-between gap-2 pt-0.5">
                                      <button
                                        type="button"
                                        disabled={!isPipelineRunning}
                                        onClick={() => {
                                          setPreviewFailed(false);
                                          setShowLivePreview((v) => !v);
                                        }}
                                        className="h-6 px-2 bg-[#FFFFFF] hover:bg-[#EDF2F7] disabled:opacity-50 border border-[#CBD5E1] rounded text-[10.5px] font-medium text-[#0F1115] flex items-center gap-1"
                                      >
                                        <Eye className="w-3 h-3 text-[#0078D4]" />
                                        <span>{showLivePreview ? 'Hide Preview' : 'Live Preview'}</span>
                                      </button>
                                      <span className="text-[9.5px] font-mono text-[#5C6A79]">
                                        Works in VLC / ffplay / Browser
                                      </span>
                                    </div>
                                    {showLivePreview && isPipelineRunning && activeMjpegPath && (
                                      <div className="pt-1">
                                        {previewFailed ? (
                                          <div className="p-2 bg-[#FFFFFF] border border-[#CBD5E1] rounded text-[10px] font-mono text-[#5C6A79]">
                                            Waiting for pipeline frames...
                                          </div>
                                        ) : (
                                          <img
                                            src={activeMjpegPath}
                                            alt="Live CUDA pipeline egress stream"
                                            referrerPolicy="no-referrer"
                                            onError={() => setPreviewFailed(true)}
                                            className="w-full rounded border border-[#CBD5E1] bg-[#0F1115]"
                                          />
                                        )}
                                      </div>
                                    )}
                                  </div>
                                )}

                                {/* 2. Native RTSP Server Endpoint (Port 8554) */}
                                <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded p-2 space-y-1.5">
                                  <div className="flex items-center justify-between gap-1">
                                    <span className="text-[10px] font-mono text-[#5C6A79]">
                                      {publicRtspUrl ? 'PUBLIC NGROK TCP RTSP URL' : 'RTSP PLAYBACK URL'}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        void navigator.clipboard.writeText(effectiveRtspUrl);
                                        setCopiedRtsp(true);
                                        setTimeout(() => setCopiedRtsp(false), 1500);
                                      }}
                                      className="text-[10px] font-mono text-[#0078D4] hover:underline flex items-center gap-1"
                                    >
                                      {copiedRtsp ? (
                                        <>
                                          <Check className="w-3 h-3" />
                                          <span>Copied</span>
                                        </>
                                      ) : (
                                        <>
                                          <Copy className="w-3 h-3" />
                                          <span>Copy RTSP</span>
                                        </>
                                      )}
                                    </button>
                                  </div>
                                  <div className="font-mono text-[10.5px] text-[#0F1115] break-all select-all">
                                    {effectiveRtspUrl}
                                  </div>
                                  <div className="text-[10px] font-mono text-[#5C6A79] break-all">
                                    CLI: ffplay -rtsp_transport tcp {effectiveRtspUrl}
                                  </div>
                                  {liveMatchesWs && rtspEgress?.message ? (
                                    <div
                                      className={`text-[10px] font-mono leading-snug ${
                                        hasNativeRtsp ? 'text-[#107C41]' : 'text-[#D83B01]'
                                      }`}
                                    >
                                      {rtspEgress.message}
                                    </div>
                                  ) : (
                                    <div className="text-[10px] font-mono text-[#5C6A79] leading-snug">
                                      Click Run Pipeline to start live HTTP MJPEG (port 3000) and bind RTSP on {bindHost}:{rtspPort}{mountPath}.
                                    </div>
                                  )}
                                  {isNgrokHost && !publicRtspUrl && (
                                    <div className="text-[9.5px] font-mono text-[#5C6A79] leading-snug border-t border-[#E2E8F0] pt-1">
                                      Note: .ngrok-free.dev proxies HTTP (port 3000) only. For external rtsp:// playback from Colab, open a TCP tunnel (ngrok tcp {rtspPort}) or use the HTTP Stream URL above.
                                    </div>
                                  )}
                                </div>
                              </div>
                            );
                          })()}

                        {selectedNode.data.params.brokerTopic !== undefined && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              JSON Message Topic
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.brokerTopic}
                              onChange={(e) =>
                                updateSelectedNodeParam('brokerTopic', e.target.value)
                              }
                              onBlur={() => persistGraph(nodes, edges)}
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        {(selectedNode.data.params.webhookUrl !== undefined ||
                          selectedNode.data.templateId === 'lib-sink-webhook') && (
                          <div>
                            <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                              Webhook Endpoint URL
                            </label>
                            <input
                              type="text"
                              value={selectedNode.data.params.webhookUrl ?? ''}
                              onChange={(e) =>
                                updateSelectedNodeParam('webhookUrl', e.target.value)
                              }
                              onBlur={() => persistGraph(nodes, edges)}
                              placeholder="https://example.com/webhook"
                              className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[11.5px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                            />
                          </div>
                        )}

                        <div>
                          <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                            Precision
                          </label>
                          <select
                            value={selectedNode.data.params.precision || 'FP16'}
                            onChange={(e) => {
                              updateSelectedNodeParam('precision', e.target.value, true);
                            }}
                            className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                          >
                            <option value="FP16">FP16</option>
                            <option value="INT8">INT8</option>
                            <option value="FP32">FP32</option>
                          </select>
                        </div>

                        <div>
                          <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                            Batch Size
                          </label>
                          <input
                            type="number"
                            min={1}
                            max={64}
                            value={selectedNode.data.params.batchSize ?? 1}
                            onChange={(e) =>
                              updateSelectedNodeParam('batchSize', Number(e.target.value) || 1)
                            }
                            onBlur={() => persistGraph(nodes, edges)}
                            className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono tabular-nums text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                          />
                        </div>

                        <div>
                          <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                            CUDA Stream ID
                          </label>
                          <select
                            value={selectedNode.data.params.cudaStreamId || 'Stream_0 (Async)'}
                            onChange={(e) =>
                              updateSelectedNodeParam('cudaStreamId', e.target.value, true)
                            }
                            className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[12px] text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                          >
                            <option>Stream_0 (Async)</option>
                            <option>Stream_1 (Async)</option>
                            <option>Stream_2 (Async)</option>
                          </select>
                        </div>

                        {selectedNode.data.category === 'cuda' && (
                          <button
                            type="button"
                            onClick={() => {
                              setCudaCode(
                                selectedNode.data.cudaCode ||
                                  getDefaultCudaCodeForTemplate(selectedNode.data.templateId) ||
                                  DEFAULT_CU_TEMPLATE,
                              );
                              setCudaCompileResult(null);
                              setCudaModalOpen(true);
                            }}
                            className="w-full h-8 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md flex items-center justify-center gap-1.5"
                          >
                            <Code2 className="w-3.5 h-3.5" />
                            <span>Edit &amp; Compile .cu Kernel</span>
                          </button>
                        )}

                        {(() => {
                          const selDbg = nodeDebug?.nodes?.[selectedNode.id];
                          if (!isPipelineRunning && !selDbg) return null;
                          return (
                            <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5 space-y-2">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-[11px] font-semibold text-[#0F1115] flex items-center gap-1.5">
                                  <Eye className="w-3.5 h-3.5 text-[#0078D4]" />
                                  <span>Live Node Output</span>
                                </span>
                                {selDbg ? (
                                  <span className="text-[10px] font-mono tabular-nums text-[#107C41]">
                                    {selDbg.execMs.toFixed(2)} ms
                                  </span>
                                ) : (
                                  <span className="text-[10px] font-mono text-[#5C6A79]">
                                    waiting...
                                  </span>
                                )}
                              </div>
                              {selDbg?.summary && (
                                <div className="text-[10.5px] font-mono text-[#0078D4] bg-[#EBF5FF]/60 border border-[#0078D4]/20 rounded px-2 py-1">
                                  {selDbg.summary}
                                </div>
                              )}
                              {selDbg?.jpegBase64 && (
                                <img
                                  src={`data:image/jpeg;base64,${selDbg.jpegBase64}`}
                                  alt={`${selectedNode.data.label} debug frame`}
                                  className="w-full rounded border border-[#CBD5E1] bg-[#0F1115]"
                                />
                              )}
                              {selDbg?.json && (
                                <pre className="text-[9.5px] font-mono text-[#0F1115] bg-[#F8FAFC] border border-[#E2E8F0] rounded p-2 max-h-40 overflow-auto whitespace-pre-wrap break-all">
                                  {JSON.stringify(selDbg.json, null, 2)}
                                </pre>
                              )}
                            </div>
                          );
                        })()}

                        <button
                          type="button"
                          onClick={deleteSelectedNode}
                          className="w-full h-8 bg-[#FFFFFF] hover:bg-[#FDE7E9] border border-[#CBD5E1] hover:border-[#A80000]/40 text-[#A80000] text-[12px] font-medium rounded-md flex items-center justify-center gap-1.5"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                          <span>Remove Node</span>
                        </button>
                      </>
                    )}

                    {rightTab === 'stream' && (
                      <div className="space-y-3 text-[11.5px]">
                        <div>
                          <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                            NVTX Range
                          </label>
                          <input
                            type="text"
                            value={selectedNode.data.streamStats?.nvtxRange || ''}
                            onChange={(e) => updateStreamStat('nvtxRange', e.target.value)}
                            className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md font-mono text-[#0078D4] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                          />
                        </div>
                        <div>
                          <label className="block text-[11px] font-medium text-[#5C6A79] mb-1">
                            Stream Priority
                          </label>
                          <select
                            value={selectedNode.data.streamStats?.priority || 'Normal (0)'}
                            onChange={(e) => updateStreamStat('priority', e.target.value)}
                            className="w-full h-8 px-2.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded-md text-[#0F1115] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
                          >
                            <option>High (-1)</option>
                            <option>Normal (0)</option>
                          </select>
                        </div>
                        <label className="flex items-center gap-2 text-[#0F1115]">
                          <input
                            type="checkbox"
                            checked={selectedNode.data.streamStats?.asyncMode ?? true}
                            onChange={(e) => updateStreamStat('asyncMode', e.target.checked)}
                            className="accent-[#0078D4]"
                          />
                          <span>Non-blocking Async CUDA Stream</span>
                        </label>
                        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5 font-mono text-[11px]">
                          <div className="text-[#5C6A79]">Register Pressure</div>
                          <div className="text-[#0F1115] tabular-nums mt-0.5">
                            {selectedNode.data.streamStats?.registerPressure || 'Not compiled'}
                          </div>
                        </div>
                      </div>
                    )}

                    {rightTab === 'profiling' && (
                      <div className="space-y-2.5 font-mono text-[11px]">
                        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5">
                          <div className="text-[#5C6A79]">SM Occupancy</div>
                          <div className="text-[#0F1115] tabular-nums mt-0.5">
                            {selectedNode.data.profilingStats?.smOccupancyPct !== null &&
                            selectedNode.data.profilingStats?.smOccupancyPct !== undefined
                              ? `${selectedNode.data.profilingStats.smOccupancyPct}%`
                              : 'Run Profile (Nsight) to measure'}
                          </div>
                        </div>
                        <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-2.5">
                          <div className="text-[#5C6A79]">Avg / P99 Latency</div>
                          <div className="text-[#0F1115] tabular-nums mt-0.5">
                            {selectedNode.data.profilingStats?.avgLatencyMs !== null &&
                            selectedNode.data.profilingStats?.avgLatencyMs !== undefined
                              ? `${selectedNode.data.profilingStats.avgLatencyMs} ms / ${selectedNode.data.profilingStats.p99LatencyMs} ms`
                              : 'Not measured'}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </>
              )
            )}
          </aside>
        )}
      </div>

      {/* Bottom Dock */}
      <section
        className={`shrink-0 bg-[#F8FAFC] border-t border-[#E2E8F0] flex flex-col transition-all ${
          bottomDockOpen ? 'h-[210px]' : 'h-9'
        }`}
      >
        <div className="h-9 px-3 bg-[#FFFFFF] border-b border-[#E2E8F0] flex items-center justify-between shrink-0">
          <div className="flex items-center gap-5">
            {(
              [
                ['timeline', 'Nsight GPU Timeline'],
                ['logs', 'Execution Logs'],
                ['sm', 'SM Metrics'],
                ['memory', 'Memory Analyzer'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => {
                  setDockTab(key);
                  setBottomDockOpen(true);
                }}
                className={`h-9 text-[12px] font-medium border-b-2 transition-colors ${
                  dockTab === key && bottomDockOpen
                    ? 'text-[#0078D4] border-[#0078D4]'
                    : 'text-[#5C6A79] border-transparent hover:text-[#0F1115]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setBottomDockOpen((v) => !v)}
            className="text-[#5C6A79] hover:text-[#0F1115]"
          >
            {bottomDockOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
          </button>
        </div>

        {bottomDockOpen && (
          <div className="flex-1 min-h-0 overflow-hidden">
            {dockTab === 'timeline' && (
              <div className="h-full grid grid-cols-12">
                <div className="col-span-5 border-r border-[#E2E8F0] bg-[#FFFFFF] p-3 font-mono text-[11px] leading-relaxed overflow-y-auto space-y-1 text-[#0F1115]">
                  {logs.length === 0 ? (
                    <div className="text-[#8B949E]">Waiting for worker events...</div>
                  ) : (
                    logs.slice(0, 12).map((l) => (
                      <div key={l.id} className="truncate">
                        <span className="text-[#8B949E] tabular-nums">[{l.timestampStr}]</span>{' '}
                        <span
                          className={
                            l.level === 'ERROR'
                              ? 'text-[#A80000]'
                              : l.level === 'WARN'
                                ? 'text-[#D83B01]'
                                : 'text-[#0078D4]'
                          }
                        >
                          [{l.source}]
                        </span>{' '}
                        {l.message}
                      </div>
                    ))
                  )}
                </div>

                <div className="col-span-7 p-3 overflow-y-auto">
                  {!telemetry || telemetry.streamEvents.length === 0 ? (
                    <div className="h-full flex items-center justify-center text-center text-[12px] text-[#5C6A79] font-mono">
                      No Nsight Systems trace captured yet. Click Profile (Nsight) to record real
                      CUDA &amp; NVTX kernel events.
                    </div>
                  ) : (
                    (() => {
                      const events = telemetry.streamEvents;
                      const minStart = Math.min(...events.map((e) => e.startMs));
                      const maxEnd = Math.max(...events.map((e) => e.startMs + e.durationMs));
                      const totalSpan = Math.max(0.005, maxEnd - minStart);
                      const laneRank = (l: string) => {
                        const lo = l.toLowerCase();
                        if (lo.includes('nvtx')) return 0;
                        if (lo.includes('h2d')) return 1;
                        if (lo.includes('d2h')) return 3;
                        return 2;
                      };
                      const lanes = Array.from(new Set(events.map((e) => e.lane))).sort((a, b) => {
                        const ra = laneRank(a);
                        const rb = laneRank(b);
                        return ra !== rb ? ra - rb : a.localeCompare(b, undefined, { numeric: true });
                      });
                      return (
                        <div className="space-y-1.5 text-[11px]">
                          <div className="grid grid-cols-12 items-center text-[9.5px] font-mono tabular-nums text-[#8B949E] pb-0.5">
                            <div className="col-span-4 pr-2">
                              {events.length} events • {formatDockNsightDuration(totalSpan)}
                            </div>
                            <div className="col-span-8 flex items-center justify-between">
                              <span>0.00 ms</span>
                              <span>{formatDockNsightDuration(totalSpan * 0.5)}</span>
                              <span>{formatDockNsightDuration(totalSpan)}</span>
                            </div>
                          </div>
                          {lanes.map((lane) => {
                            const laneEvents = events.filter((e) => e.lane === lane);
                            return (
                              <div key={lane} className="grid grid-cols-12 items-center">
                                <div className="col-span-4 text-[#0F1115] truncate pr-2 font-mono" title={lane}>
                                  {lane}
                                </div>
                                <div className="col-span-8 h-5 bg-[#EDF2F7] border border-[#E2E8F0] rounded relative overflow-hidden">
                                  {laneEvents.map((ev) => {
                                    const laneColor = getSwimlaneColor(ev.color, ev.lane, ev.label);
                                    const rawLeft = ((ev.startMs - minStart) / totalSpan) * 100;
                                    const leftPct = Math.max(0, Math.min(98.5, rawLeft));
                                    const rawWidth = (ev.durationMs / totalSpan) * 100;
                                    const widthPct = Math.max(1.5, Math.min(100 - leftPct, rawWidth));
                                    return (
                                      <div
                                        key={ev.id}
                                        style={{
                                          left: `${leftPct}%`,
                                          width: `${widthPct}%`,
                                          backgroundColor: laneColor,
                                        }}
                                        title={`${ev.label} (${formatDockNsightDuration(ev.durationMs)}) — ${ev.details || ev.lane}`}
                                        className="absolute top-0.5 bottom-0.5 rounded px-1.5 text-[10px] font-mono tabular-nums text-white flex items-center truncate"
                                      >
                                        {widthPct > 10 ? `${ev.label} (${formatDockNsightDuration(ev.durationMs)})` : ''}
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      );
                    })()
                  )}
                </div>
              </div>
            )}

            {dockTab === 'logs' && (
              <div className="h-full overflow-y-auto p-3 bg-[#FFFFFF] font-mono text-[11px] space-y-1">
                {logs.map((l) => (
                  <div key={l.id} className="flex gap-3 text-[#0F1115]">
                    <span className="text-[#8B949E] tabular-nums">{l.timestampStr}</span>
                    <span
                      className={
                        l.level === 'WARN'
                          ? 'text-[#D83B01]'
                          : l.level === 'ERROR'
                            ? 'text-[#A80000]'
                            : 'text-[#0078D4]'
                      }
                    >
                      [{l.level}]
                    </span>
                    <span className="text-[#5C6A79]">[{l.source}]</span>
                    <span>{l.message}</span>
                  </div>
                ))}
              </div>
            )}

            {dockTab === 'sm' && (
              <div className="h-full p-4 grid grid-cols-4 gap-3 text-[12px]">
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">GPU Utilization</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.gpuUtilization !== null && telemetry?.gpuUtilization !== undefined
                      ? `${telemetry.gpuUtilization}%`
                      : 'N/A'}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">GPU Temperature</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.gpuTempC !== null && telemetry?.gpuTempC !== undefined
                      ? `${telemetry.gpuTempC}°C`
                      : 'N/A'}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">Power Draw</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.gpuPowerW !== null && telemetry?.gpuPowerW !== undefined
                      ? `${telemetry.gpuPowerW} W`
                      : 'N/A'}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">PCIe DMA (H2D)</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.pcieH2dGbs !== null && telemetry?.pcieH2dGbs !== undefined
                      ? `${telemetry.pcieH2dGbs} GB/s`
                      : 'N/A'}
                  </div>
                </div>
              </div>
            )}

            {dockTab === 'memory' && (
              <div className="h-full p-4 grid grid-cols-3 gap-3 text-[12px]">
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">Device VRAM Used</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.vramUsedGb !== null && telemetry?.vramTotalGb !== null && telemetry
                      ? `${telemetry.vramUsedGb} / ${telemetry.vramTotalGb} GB`
                      : 'No GPU Detected'}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">Pipeline Throughput</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.fps !== null && telemetry?.fps !== undefined
                      ? `${telemetry.fps} FPS`
                      : 'Idle'}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#CBD5E1] rounded-md p-3">
                  <div className="text-[#5C6A79] text-[11px]">Frame Latency</div>
                  <div className="text-[18px] font-mono font-semibold text-[#0F1115] mt-1 tabular-nums">
                    {telemetry?.latencyMs !== null && telemetry?.latencyMs !== undefined
                      ? `${telemetry.latencyMs} ms`
                      : '—'}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Real CUDA Compiler Modal */}
      {cudaModalOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/40 z-50 flex items-center justify-center px-4"
          onClick={() => setCudaModalOpen(false)}
        >
          <div
            className="w-full max-w-3xl bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg overflow-hidden flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="h-11 px-4 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Code2 className="w-4 h-4 text-[#0078D4]" />
                <span className="text-[13px] font-semibold text-[#0F1115]">
                  CUDA Kernel Compiler (nvcc / CuPy NVRTC) — {selectedNode?.data.label}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setCudaModalOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 space-y-3">
              <textarea
                value={cudaCode}
                onChange={(e) => setCudaCode(e.target.value)}
                rows={13}
                spellCheck={false}
                className="w-full p-3 bg-[#F8FAFC] border border-[#CBD5E1] rounded-md font-mono text-[12px] text-[#0F1115] leading-relaxed focus:outline-none focus:bg-[#FFFFFF] focus:border-[#0078D4]"
              />

              {cudaCompileResult && (
                <div
                  className={`border rounded-md p-3 font-mono text-[11px] space-y-1 max-h-36 overflow-y-auto ${
                    cudaCompileResult.success
                      ? 'bg-[#E6F4EA] border-[#107C41]/40 text-[#107C41]'
                      : 'bg-[#FDE7E9] border-[#A80000]/40 text-[#A80000]'
                  }`}
                >
                  {cudaCompileResult.diagnostics.map((line, i) => (
                    <div key={i}>{line}</div>
                  ))}
                </div>
              )}
            </div>

            <div className="px-4 py-3 bg-[#F8FAFC] border-t border-[#E2E8F0] flex items-center justify-between">
              <span className="text-[11px] font-mono text-[#5C6A79]">
                Executed via internal Python worker IPC
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setCudaModalOpen(false)}
                  className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] font-medium rounded-md"
                >
                  Close
                </button>
                <button
                  type="button"
                  onClick={handleCompileCuda}
                  disabled={compilingCuda}
                  className="h-8 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md flex items-center gap-1.5"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>{compilingCuda ? 'Compiling...' : 'Compile CUDA Kernel'}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
