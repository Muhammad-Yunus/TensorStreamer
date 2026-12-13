export type NavRoute = 'workspaces' | 'canvas' | 'models' | 'telemetry';

export type WorkspaceCategory =
  | 'All'
  | 'DeepStream'
  | 'TensorRT'
  | 'Custom CUDA'
  | 'RTSP Streams'
  | 'Deployed';

export type PortDataType = 'video_stream' | 'cuda_memory' | 'tensor' | 'metadata_json';

export interface NodePortSpec {
  id: string;
  label: string;
  dataType: PortDataType;
  required?: boolean;
}

export interface UserProfile {
  id: string;
  name: string;
  email: string;
  createdAt?: string;
}

export interface WorkerCapabilities {
  hasGpu: boolean;
  nvml: boolean;
  cuda: boolean;
  nvrtc: boolean;
  tensorrt: boolean;
  trtexec: boolean;
  deepstream: boolean;
  nsight: boolean;
  onnx: boolean;
  torch?: boolean;
  details: Record<string, string>;
}

export interface WorkerInfo {
  id: string;
  pid: number | null;
  name: string;
  gpuModel: string;
  cudaVersion: string;
  driverVersion: string;
  vramTotalGb: number;
  vramUsedGb: number;
  smCount: number;
  status: 'connected' | 'no-gpu' | 'offline';
  fps: number;
  mode: 'gpu-live' | 'no-gpu' | 'offline';
  capabilities: WorkerCapabilities;
}

export interface PipelineNodeData extends Record<string, unknown> {
  templateId?: string;
  label: string;
  category: 'source' | 'cuda' | 'tensorrt' | 'deepstream' | 'sink';
  subtitle: string;
  metaLines: string[];
  inputs: NodePortSpec[];
  outputs: NodePortSpec[];
  /** Legacy single-port labels retained for backward compatibility with saved graphs */
  inputPort?: string;
  outputPort?: string;
  cudaCode?: string;
  params: {
    modelPath?: string;
    precision?: string;
    batchSize?: number;
    cudaStreamId?: string;
    memoryMb?: number | null;
    devicePtr?: string | null;
    executionTimeMs?: number | null;
    outputClasses?: string;
    confidence?: number;
    resolution?: string;
    rtspUrl?: string;
    filePath?: string;
    codec?: string;
    bitrate?: string;
    kernelBlockDim?: string;
    kernelGridDim?: string;
    sharedMemBytes?: number;
    muxWidth?: number;
    muxHeight?: number;
    batchedPushTimeoutUs?: number;
    trackerType?: string;
    osdShowLabels?: boolean;
    osdBoxThickness?: number;
    workspaceMb?: number;
    dynamicShapes?: string;
    calibrationCache?: boolean;
    brokerTopic?: string;
    webhookUrl?: string;
    rtspBindHost?: string;
    rtspPort?: number;
    rtspMountPath?: string;
    rtspProtocol?: string;
  };
  streamStats?: {
    priority: string;
    asyncMode: boolean;
    nvtxRange: string;
    registerPressure: string | null;
    sharedMemKb: number | null;
  };
  profilingStats?: {
    smOccupancyPct: number | null;
    tensorCorePct: number | null;
    dramThroughputGbs: number | null;
    avgLatencyMs: number | null;
    p99LatencyMs: number | null;
  };
}

export interface RtspEgressStatus {
  workspaceId: string;
  active: boolean;
  backend: 'gst-rtsp-server' | 'mediamtx-ffmpeg' | 'mjpeg-http' | 'unavailable' | 'idle';
  bindHost: string;
  port: number;
  mountPath: string;
  rtspUrl: string;
  publicRtspUrl?: string | null;
  httpMjpegPath?: string;
  codec: string;
  bitrate: string;
  clientCommand: string;
  message: string;
}

export interface NsightProfileProgress {
  workspaceId: string;
  stage: string;
  progress: number;
  message: string;
  done: boolean;
  error?: boolean;
}

export interface NodeDebugSnapshot {
  nodeId: string;
  label: string;
  summary: string;
  execMs: number;
  jpegBase64?: string;
  json?: Record<string, unknown>;
}

export interface WorkspaceDebugSnapshot {
  workspaceId: string;
  frameSeq: number;
  nodes: Record<string, NodeDebugSnapshot>;
}

export interface PipelineEdgeData extends Record<string, unknown> {
  dataType: PortDataType;
  sourcePortLabel?: string;
  targetPortLabel?: string;
  tensorShape: string;
  dtype: string;
  memoryLocation: string;
  bandwidthGbs?: number | null;
  zeroCopy?: boolean;
}

export interface GraphValidationIssue {
  severity: 'error' | 'warning';
  nodeId?: string;
  edgeId?: string;
  message: string;
}

export interface GraphValidationResult {
  valid: boolean;
  errors: GraphValidationIssue[];
  warnings: GraphValidationIssue[];
  executionOrder: string[];
}

export interface WorkspaceItem {
  id: string;
  ownerId?: string;
  slug: string;
  title: string;
  description: string;
  category: 'DeepStream' | 'TensorRT' | 'Custom CUDA' | 'RTSP Streams';
  status: 'Active' | 'Idle' | 'Error';
  deployed: boolean;
  tags: string[];
  miniPipeline: string[];
  latencyMs: number | null;
  fps: number | null;
  smOccupancy: number | null;
  vramGb: number | null;
  updatedAt: string;
  graph: {
    nodes: Array<{
      id: string;
      type: string;
      position: { x: number; y: number };
      data: PipelineNodeData;
    }>;
    edges: Array<{
      id: string;
      source: string;
      target: string;
      sourceHandle?: string;
      targetHandle?: string;
      data: PipelineEdgeData;
    }>;
  };
}

export interface ModelLayerNode {
  id: string;
  stage: string;
  treeLabel: string;
  name: string;
  opType: string;
  colorClass: 'slate' | 'blue' | 'emerald' | 'amber' | 'teal' | 'indigo';
  subtitle: string;
  fused?: boolean;
  kernel: string;
  stride: string;
  padding: string;
  inputShape: string;
  outputShape: string;
  weightsDesc: string;
  bias: boolean;
  groups: number;
  dilation: string;
  latencyMs: number | null;
  smOccupancy: number | null;
  tensorCoreActive?: boolean;
  netronAttrs?: string[];
  position: { x: number; y: number };
}

export interface ModelEdge {
  id: string;
  source: string;
  target: string;
  label: string;
}

export interface ModelArtifact {
  id: string;
  name: string;
  filename: string;
  filePath: string;
  storageBackend?: 'rustfs' | 'local';
  objectKey?: string | null;
  engineObjectKey?: string | null;
  sizeMb: number;
  framework: 'ONNX' | 'PyTorch' | string;
  precision: 'FP32' | 'FP16' | 'INT8';
  inputShape: string;
  fusibleLayers: number;
  totalLayers: number;
  enginePath: string | null;
  layers: ModelLayerNode[];
  edges: ModelEdge[];
}

export interface LocalModelCandidate {
  filename: string;
  filePath: string;
  sizeMb: number;
  format: 'onnx' | 'pt' | 'pth';
  modifiedAt: string;
}

export interface RustfsObjectItem {
  key: string;
  filename: string;
  prefix: string;
  sizeBytes: number;
  sizeMb: number;
  lastModified: string | null;
  etag?: string;
}

export interface NsightStreamEvent {
  id: string;
  lane: string;
  label: string;
  startMs: number;
  durationMs: number;
  color: 'blue' | 'cyan' | 'orange' | 'amber' | 'emerald';
  kind?: 'kernel' | 'memcpy' | 'nvtx';
  details?: string;
}

export interface TelemetrySnapshot {
  timestamp: number;
  hasGpu: boolean;
  gpuUtilization: number | null;
  smActive: number | null;
  smTotal: number | null;
  peakGpuUtil: number | null;
  vramUsedGb: number | null;
  vramTotalGb: number | null;
  nvmmUsedGb: number | null;
  smWarpOccupancy: number | null;
  warpsPerSm: number | null;
  peakWarpOccupancy: number | null;
  tensorCoreActivity: number | null;
  pcieH2dGbs: number | null;
  pcieD2hGbs: number | null;
  gpuTempC: number | null;
  gpuPowerW: number | null;
  nvmmPoolUsedGb: number | null;
  nvmmPoolTotalGb: number | null;
  nvmmCacheHitRate: number | null;
  fps: number | null;
  latencyMs: number | null;
  gpuUtilHistory: number[];
  warpHistory: number[];
  tensorCoreHistory: number[];
  pcieH2dHistory: number[];
  pcieD2hHistory: number[];
  tempHistory: number[];
  powerHistory: number[];
  streamEvents: NsightStreamEvent[];
}

export interface ProfilingRunItem {
  id: number;
  workspaceId: string;
  workerId: string;
  durationMs: number;
  fps: number;
  smOccupancy: number;
  tensorCoreUtil: number;
  timeline: NsightStreamEvent[];
  nsysReportPath: string | null;
  nsysObjectKey?: string | null;
  createdAt: string;
}

export interface SystemLogEntry {
  id: number;
  timestampStr: string;
  level: 'INFO' | 'WARN' | 'ERROR' | 'DEBUG';
  source: 'Express BE' | 'Python Worker' | 'TensorRT' | 'DeepStream' | 'Nsight nsys' | 'CUDA';
  message: string;
}

export interface SystemStatusInfo {
  databaseConnected: boolean;
  databaseMode: 'postgresql' | 'memory-fallback';
  databaseError: string | null;
  workerPid: number | null;
  workerConnected: boolean;
  rustfsConfigured?: boolean;
  rustfsConnected?: boolean;
  rustfsBucket?: string | null;
  rustfsEndpoint?: string | null;
  rustfsError?: string | null;
}
