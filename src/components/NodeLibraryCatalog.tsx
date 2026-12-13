import React from 'react';
import {
  Activity,
  ArrowRightLeft,
  Bell,
  Box,
  Braces,
  Camera,
  Clapperboard,
  Code2,
  Cpu,
  Crop,
  Crosshair,
  Database,
  FileVideo,
  Film,
  Filter,
  Gauge,
  GitMerge,
  Globe,
  Grid,
  HardDrive,
  HardDriveDownload,
  HardDriveUpload,
  Layers,
  Maximize2,
  Move3d,
  Network,
  Radio,
  Radar,
  ScanLine,
  Send,
  Share2,
  SlidersHorizontal,
  Sparkles,
  Tag,
  Terminal,
  Video,
  Waves,
  Workflow,
} from 'lucide-react';
import type { NodePortSpec, PipelineNodeData } from '../types/studio';

export interface LibraryTemplate {
  id: string;
  label: string;
  category: PipelineNodeData['category'];
  group:
    | 'SOURCES'
    | 'DEEPSTREAM'
    | 'CUDA KERNELS (.cu)'
    | 'TENSORRT'
    | 'SINKS & OUTPUTS';
  subtitle: string;
  inputs: NodePortSpec[];
  outputs: NodePortSpec[];
  defaultParams?: Partial<PipelineNodeData['params']>;
  icon: React.ReactNode;
}

const TEMPLATE_CANVAS_ICONS: Record<string, React.ReactNode> = {
  // SOURCES
  'lib-rtsp': <Radio className="w-5 h-5" />,
  'lib-v4l2': <Camera className="w-5 h-5" />,
  'lib-file': <FileVideo className="w-5 h-5" />,
  'lib-cuda-h2d': <HardDriveUpload className="w-5 h-5" />,
  'lib-src-shm': <Share2 className="w-5 h-5" />,
  'lib-src-appsrc': <Workflow className="w-5 h-5" />,
  'lib-src-tensor': <Box className="w-5 h-5" />,

  // DEEPSTREAM
  'lib-ds-mux': <Layers className="w-5 h-5" />,
  'lib-ds-bridge': <ArrowRightLeft className="w-5 h-5" />,
  'lib-cuda-to-nvmm': <ArrowRightLeft className="w-5 h-5" />,
  'lib-ds-nvinfer': <Cpu className="w-5 h-5" />,
  'lib-ds-sgie': <Tag className="w-5 h-5" />,
  'lib-ds-track': <Crosshair className="w-5 h-5" />,
  'lib-ds-analytics': <Radar className="w-5 h-5" />,
  'lib-ds-tiler': <Grid className="w-5 h-5" />,
  'lib-ds-osd': <Film className="w-5 h-5" />,
  'lib-ds-meta-extract': <Braces className="w-5 h-5" />,
  'lib-ds-meta-merge': <GitMerge className="w-5 h-5" />,

  // CUDA KERNELS
  'lib-cuda-cvt': <Code2 className="w-5 h-5" />,
  'lib-cuda-bilateral': <SlidersHorizontal className="w-5 h-5" />,
  'lib-cuda-canny': <ScanLine className="w-5 h-5" />,
  'lib-cuda-nvof': <Waves className="w-5 h-5" />,
  'lib-cuda-warp': <Move3d className="w-5 h-5" />,
  'lib-cuda-roi-crop': <Crop className="w-5 h-5" />,
  'lib-cuda-resize': <Maximize2 className="w-5 h-5" />,
  'lib-cuda-cast': <Gauge className="w-5 h-5" />,
  'lib-cuda-softmax': <Activity className="w-5 h-5" />,
  'lib-cuda-custom': <Terminal className="w-5 h-5" />,
  'lib-cuda-unpack': <ArrowRightLeft className="w-5 h-5" />,

  // TENSORRT
  'lib-trt-yolo': <Cpu className="w-5 h-5" />,
  'lib-trt-ensemble': <Network className="w-5 h-5" />,
  'lib-trt-quant': <Gauge className="w-5 h-5" />,
  'lib-trt-nms': <Filter className="w-5 h-5" />,
  'lib-trt-post': <Sparkles className="w-5 h-5" />,
  'lib-trt-reid': <Crosshair className="w-5 h-5" />,
  'lib-trt-depth': <Layers className="w-5 h-5" />,

  // SINKS
  'lib-ds-enc': <Clapperboard className="w-5 h-5" />,
  'lib-sink-rtsp': <Globe className="w-5 h-5" />,
  'lib-sink-json': <Send className="w-5 h-5" />,
  'lib-sink-webhook': <Bell className="w-5 h-5" />,
  'lib-sink-d2h': <HardDriveDownload className="w-5 h-5" />,
  'lib-sink-npy': <HardDrive className="w-5 h-5" />,
};

export function getNodeCanvasIcon(
  templateId?: string,
  category?: PipelineNodeData['category'],
  label = '',
): React.ReactNode {
  if (templateId && TEMPLATE_CANVAS_ICONS[templateId]) {
    return TEMPLATE_CANVAS_ICONS[templateId];
  }
  const lower = label.toLowerCase();
  if (lower.includes('rtsp') && lower.includes('sink')) return <Globe className="w-5 h-5" />;
  if (lower.includes('rtsp')) return <Radio className="w-5 h-5" />;
  if (lower.includes('v4l2') || lower.includes('camera')) return <Camera className="w-5 h-5" />;
  if (lower.includes('file')) return <FileVideo className="w-5 h-5" />;
  if (lower.includes('shm') || lower.includes('shared mem')) return <Share2 className="w-5 h-5" />;
  if (lower.includes('appsrc')) return <Workflow className="w-5 h-5" />;
  if (lower.includes('h2d')) return <HardDriveUpload className="w-5 h-5" />;
  if (lower.includes('d2h')) return <HardDriveDownload className="w-5 h-5" />;
  if (lower.includes('mux')) return <Layers className="w-5 h-5" />;
  if (lower.includes('tiler') || lower.includes('tile')) return <Grid className="w-5 h-5" />;
  if (lower.includes('analytics') || lower.includes('roi crossing')) return <Radar className="w-5 h-5" />;
  if (lower.includes('sgie') || lower.includes('classifier')) return <Tag className="w-5 h-5" />;
  if (lower.includes('merge')) return <GitMerge className="w-5 h-5" />;
  if (lower.includes('bridge') || lower.includes('convert') || lower.includes('unpack')) {
    return <ArrowRightLeft className="w-5 h-5" />;
  }
  if (lower.includes('track') || lower.includes('reid')) return <Crosshair className="w-5 h-5" />;
  if (lower.includes('osd')) return <Film className="w-5 h-5" />;
  if (lower.includes('json') || lower.includes('meta')) return <Braces className="w-5 h-5" />;
  if (lower.includes('bilateral')) return <SlidersHorizontal className="w-5 h-5" />;
  if (lower.includes('canny') || lower.includes('sobel')) return <ScanLine className="w-5 h-5" />;
  if (lower.includes('warp') || lower.includes('dewarp')) return <Move3d className="w-5 h-5" />;
  if (lower.includes('crop')) return <Crop className="w-5 h-5" />;
  if (lower.includes('flow') || lower.includes('nvof')) return <Waves className="w-5 h-5" />;
  if (lower.includes('resize')) return <Maximize2 className="w-5 h-5" />;
  if (lower.includes('quant') || lower.includes('int8') || lower.includes('cast')) {
    return <Gauge className="w-5 h-5" />;
  }
  if (lower.includes('nms')) return <Filter className="w-5 h-5" />;
  if (lower.includes('ensemble')) return <Network className="w-5 h-5" />;
  if (lower.includes('enc')) return <Clapperboard className="w-5 h-5" />;
  if (lower.includes('webhook') || lower.includes('alert')) return <Bell className="w-5 h-5" />;
  if (lower.includes('npy') || lower.includes('checkpoint')) return <HardDrive className="w-5 h-5" />;
  if (lower.includes('kafka') || lower.includes('sink')) return <Send className="w-5 h-5" />;
  if (lower.includes('custom') || lower.includes('.cu')) return <Terminal className="w-5 h-5" />;

  switch (category) {
    case 'source':
      return <Video className="w-5 h-5" />;
    case 'deepstream':
      return <Layers className="w-5 h-5" />;
    case 'cuda':
      return <Code2 className="w-5 h-5" />;
    case 'tensorrt':
      return <Cpu className="w-5 h-5" />;
    case 'sink':
      return <Database className="w-5 h-5" />;
    default:
      return <Activity className="w-5 h-5" />;
  }
}

export const LIBRARY_ITEMS: LibraryTemplate[] = [
  // ==================== SOURCES (7) ====================
  {
    id: 'lib-rtsp',
    label: 'RTSP Stream Source',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'rtspsrc + nvv4l2decoder',
    inputs: [],
    outputs: [{ id: 'stream-out', label: 'NVMM Video Stream', dataType: 'video_stream' }],
    defaultParams: {
      rtspUrl: 'rtsp://127.0.0.1:8554/stream0',
      resolution: '1920x1080',
      codec: 'H.264',
    },
    icon: <Radio className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-v4l2',
    label: 'V4L2 Camera Source',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'v4l2src MIPI CSI / USB3',
    inputs: [],
    outputs: [{ id: 'stream-out', label: 'NVMM Video Stream', dataType: 'video_stream' }],
    defaultParams: { resolution: '1920x1080', codec: 'RAW' },
    icon: <Camera className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-file',
    label: 'Video File Reader',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'filesrc + qtdemux + NVDEC',
    inputs: [],
    outputs: [{ id: 'stream-out', label: 'NVMM Video Stream', dataType: 'video_stream' }],
    defaultParams: { filePath: 'data/sample.mp4', resolution: '1920x1080', codec: 'H.265' },
    icon: <FileVideo className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-src-appsrc',
    label: 'GStreamer AppSrc Frame Ingest',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'appsrc -> nvvideoconvert NVMM',
    inputs: [],
    outputs: [{ id: 'stream-out', label: 'NVMM Video Stream', dataType: 'video_stream' }],
    defaultParams: { resolution: '1280x720', batchSize: 1 },
    icon: <Workflow className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-h2d',
    label: 'CUDA H2D Buffer Upload',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'cudaMemcpyAsync (Host -> Device)',
    inputs: [],
    outputs: [{ id: 'mem-out', label: 'CUDA Memory Block', dataType: 'cuda_memory' }],
    defaultParams: { batchSize: 1, precision: 'FP16', resolution: '640x640' },
    icon: <HardDriveUpload className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-src-shm',
    label: 'CUDA IPC Shared Memory Source',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'cudaIpcOpenMemHandle Zero-Copy',
    inputs: [],
    outputs: [{ id: 'mem-out', label: 'IPC CUDA Device Ptr', dataType: 'cuda_memory' }],
    defaultParams: { resolution: '1920x1080', precision: 'FP16' },
    icon: <Share2 className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-src-tensor',
    label: 'Tensor Calibration Batch Source',
    category: 'source',
    group: 'SOURCES',
    subtitle: 'Pre-packed NCHW Tensor Loader',
    inputs: [],
    outputs: [{ id: 'tensor-out', label: 'NCHW Input Tensor', dataType: 'tensor' }],
    defaultParams: { batchSize: 4, precision: 'FP32', resolution: '640x640' },
    icon: <Box className="w-3.5 h-3.5" />,
  },

  // ==================== DEEPSTREAM (11) ====================
  {
    id: 'lib-ds-mux',
    label: 'NvStreamMux',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'NVMM Batch Frame Muxer',
    inputs: [{ id: 'stream-in', label: 'NVMM Stream In', dataType: 'video_stream', required: true }],
    outputs: [{ id: 'stream-out', label: 'Batched NVMM Stream', dataType: 'video_stream' }],
    defaultParams: { batchSize: 4, muxWidth: 1920, muxHeight: 1080, batchedPushTimeoutUs: 40000 },
    icon: <Layers className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-bridge',
    label: 'NvDsVideoConvert (NVMM <-> CUDA)',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'nvvideoconvert Zero-Copy Surface',
    inputs: [{ id: 'stream-in', label: 'NVMM Stream In', dataType: 'video_stream', required: true }],
    outputs: [
      { id: 'stream-out', label: 'NVMM Stream Out', dataType: 'video_stream' },
      { id: 'mem-out', label: 'CUDA Device Ptr', dataType: 'cuda_memory' },
    ],
    defaultParams: { resolution: '640x640', precision: 'FP16' },
    icon: <ArrowRightLeft className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-to-nvmm',
    label: 'CUDA-to-NVMM Surface Bridge',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'NvBufSurface EGLImage Import',
    inputs: [{ id: 'mem-in', label: 'CUDA Device Mem', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'stream-out', label: 'NVMM Video Stream', dataType: 'video_stream' }],
    defaultParams: { resolution: '1920x1080', precision: 'FP16' },
    icon: <ArrowRightLeft className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-nvinfer',
    label: 'DeepStream nvinfer (PGIE)',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Gst-nvinfer Primary Detector',
    inputs: [{ id: 'stream-in', label: 'Batched NVMM Stream', dataType: 'video_stream', required: true }],
    outputs: [
      { id: 'stream-out', label: 'NVMM Stream + Meta', dataType: 'video_stream' },
      { id: 'json-out', label: 'NvDsMeta Detections JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { modelPath: '', precision: 'FP16', batchSize: 4, confidence: 0.45 },
    icon: <Cpu className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-sgie',
    label: 'DeepStream Classifier (SGIE)',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Secondary Attribute / LPR Net',
    inputs: [
      { id: 'stream-in', label: 'NVMM Stream', dataType: 'video_stream', required: true },
      { id: 'json-in', label: 'Primary BBoxes', dataType: 'metadata_json', required: false },
    ],
    outputs: [
      { id: 'stream-out', label: 'Classified NVMM Stream', dataType: 'video_stream' },
      { id: 'json-out', label: 'Attributes JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { precision: 'FP16', batchSize: 8, confidence: 0.6 },
    icon: <Tag className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-track',
    label: 'NvTracker (ByteTrack / NvDCF)',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Multi-Object GPU Tracker',
    inputs: [
      { id: 'stream-in', label: 'NVMM Stream', dataType: 'video_stream', required: true },
      { id: 'json-in', label: 'Detections Meta', dataType: 'metadata_json', required: false },
    ],
    outputs: [
      { id: 'stream-out', label: 'Tracked NVMM Stream', dataType: 'video_stream' },
      { id: 'json-out', label: 'Track IDs JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { trackerType: 'ByteTrack', batchSize: 4 },
    icon: <Crosshair className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-analytics',
    label: 'NvDsAnalytics (ROI & Line Crossing)',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Zone Occupancy & Direction Count',
    inputs: [
      { id: 'stream-in', label: 'Tracked NVMM Stream', dataType: 'video_stream', required: true },
      { id: 'json-in', label: 'Tracked Objects Meta', dataType: 'metadata_json', required: false },
    ],
    outputs: [
      { id: 'stream-out', label: 'Analytics NVMM Stream', dataType: 'video_stream' },
      { id: 'json-out', label: 'Zone Counters JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { batchSize: 4 },
    icon: <Radar className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-tiler',
    label: 'NvMultiStreamTiler',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'nvmultistreamtiler 2D Grid Mosaic',
    inputs: [{ id: 'stream-in', label: 'Batched NVMM Stream', dataType: 'video_stream', required: true }],
    outputs: [{ id: 'stream-out', label: 'Tiled Composite Stream', dataType: 'video_stream' }],
    defaultParams: { muxWidth: 1920, muxHeight: 1080 },
    icon: <Grid className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-osd',
    label: 'NvOSD Overlay',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'nvdsosd CUDA Box & Label Draw',
    inputs: [
      { id: 'stream-in', label: 'NVMM Stream', dataType: 'video_stream', required: true },
      { id: 'json-in', label: 'Overlay Metadata', dataType: 'metadata_json', required: false },
    ],
    outputs: [{ id: 'stream-out', label: 'Annotated NVMM Stream', dataType: 'video_stream' }],
    defaultParams: { osdShowLabels: true, osdBoxThickness: 2 },
    icon: <Film className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-meta-extract',
    label: 'NvDsMeta JSON Extractor',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Probe NvDsBatchMeta -> JSON',
    inputs: [
      { id: 'stream-in', label: 'Annotated NVMM Stream', dataType: 'video_stream', required: true },
    ],
    outputs: [{ id: 'json-out', label: 'Serialized JSON Events', dataType: 'metadata_json' }],
    icon: <Braces className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-ds-meta-merge',
    label: 'Metadata JSON Aggregator',
    category: 'deepstream',
    group: 'DEEPSTREAM',
    subtitle: 'Multi-Branch Event Join & Sync',
    inputs: [
      { id: 'json-in-a', label: 'Primary Events JSON', dataType: 'metadata_json', required: true },
      { id: 'json-in-b', label: 'Secondary Events JSON', dataType: 'metadata_json', required: false },
    ],
    outputs: [{ id: 'json-out', label: 'Merged Payload JSON', dataType: 'metadata_json' }],
    icon: <GitMerge className="w-3.5 h-3.5" />,
  },

  // ==================== CUDA KERNELS (.cu) (11) ====================
  {
    id: 'lib-cuda-cvt',
    label: 'CUDA Color Convert (NV12 -> RGB)',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Warp-Vectorized YUV->RGB Kernel',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'mem-out', label: 'RGB CUDA Mem Out', dataType: 'cuda_memory' }],
    defaultParams: { kernelBlockDim: '16x16x1', sharedMemBytes: 0, precision: 'FP16' },
    icon: <Code2 className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-bilateral',
    label: 'CUDA Bilateral Spatial Filter',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Shared-Memory Denoise Kernel',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'mem-out', label: 'Filtered CUDA Mem', dataType: 'cuda_memory' }],
    defaultParams: { kernelBlockDim: '16x16x1', sharedMemBytes: 4096, precision: 'FP16' },
    icon: <SlidersHorizontal className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-canny',
    label: 'CUDA Canny Edge & Sobel',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'NPP / Custom Gradient Kernel',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'mem-out', label: 'Edge Map CUDA Mem', dataType: 'cuda_memory' }],
    defaultParams: { kernelBlockDim: '16x16x1', sharedMemBytes: 2048, precision: 'FP16' },
    icon: <ScanLine className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-warp',
    label: 'CUDA Perspective Warp / Dewarp',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Homography & Fisheye Rectify',
    inputs: [{ id: 'mem-in', label: 'CUDA Frame In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'mem-out', label: 'Warped CUDA Mem', dataType: 'cuda_memory' }],
    defaultParams: { kernelBlockDim: '16x16x1', resolution: '1920x1080', precision: 'FP16' },
    icon: <Move3d className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-nvof',
    label: 'CUDA Optical Flow (NVOF)',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Hardware Motion Vector Engine',
    inputs: [{ id: 'mem-in', label: 'CUDA Frame Buffer', dataType: 'cuda_memory', required: true }],
    outputs: [
      { id: 'mem-out', label: 'Flow Field CUDA Mem', dataType: 'cuda_memory' },
      { id: 'json-out', label: 'Motion Vectors JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { kernelBlockDim: '32x8x1', precision: 'FP16' },
    icon: <Waves className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-roi-crop',
    label: 'CUDA ROI Crop & Batch Split',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Batched BBox Sub-Tensor Extractor',
    inputs: [
      { id: 'mem-in', label: 'CUDA Frame Mem', dataType: 'cuda_memory', required: true },
      { id: 'json-in', label: 'ROI Boxes JSON', dataType: 'metadata_json', required: false },
    ],
    outputs: [
      { id: 'mem-out', label: 'Cropped CUDA Mem', dataType: 'cuda_memory' },
      { id: 'tensor-out', label: 'Batched Crop Tensor', dataType: 'tensor' },
    ],
    defaultParams: { kernelBlockDim: '256x1x1', batchSize: 8, resolution: '128x256' },
    icon: <Crop className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-resize',
    label: 'CUDA Resize & Tensor Pack',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Bilinear NCHW FP16/INT8 Pack',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'tensor-out', label: 'NCHW Tensor Out', dataType: 'tensor' }],
    defaultParams: {
      resolution: '640x640',
      batchSize: 1,
      precision: 'FP16',
      kernelBlockDim: '256x1x1',
    },
    icon: <Maximize2 className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-cast',
    label: 'CUDA Tensor Precision Cast',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'FP32 <-> FP16 / BF16 Vector Kernel',
    inputs: [{ id: 'tensor-in', label: 'Input Tensor', dataType: 'tensor', required: true }],
    outputs: [{ id: 'tensor-out', label: 'Cast Tensor Out', dataType: 'tensor' }],
    defaultParams: { kernelBlockDim: '256x1x1', precision: 'FP16' },
    icon: <Gauge className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-softmax',
    label: 'CUDA Warp Softmax & Argmax',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Warp-Shuffle Class Probability',
    inputs: [{ id: 'tensor-in', label: 'Logits Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'tensor-out', label: 'Probs Tensor Out', dataType: 'tensor' },
      { id: 'json-out', label: 'Top-K Scores JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { kernelBlockDim: '256x1x1', precision: 'FP16' },
    icon: <Activity className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-custom',
    label: 'Custom CUDA Kernel (.cu)',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'NVRTC / nvcc Inline Kernel',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [{ id: 'mem-out', label: 'CUDA Mem Out', dataType: 'cuda_memory' }],
    defaultParams: { kernelBlockDim: '256x1x1', sharedMemBytes: 0, precision: 'FP16' },
    icon: <Terminal className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-cuda-unpack',
    label: 'CUDA Tensor Unpack / D2H',
    category: 'cuda',
    group: 'CUDA KERNELS (.cu)',
    subtitle: 'Tensor -> Device Mem / JSON Stats',
    inputs: [{ id: 'tensor-in', label: 'Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'mem-out', label: 'CUDA Mem Out', dataType: 'cuda_memory' },
      { id: 'json-out', label: 'Tensor Stats JSON', dataType: 'metadata_json' },
    ],
    icon: <ArrowRightLeft className="w-3.5 h-3.5" />,
  },

  // ==================== TENSORRT (7) ====================
  {
    id: 'lib-trt-yolo',
    label: 'TensorRT Inference (execute_async_v3)',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'ICudaEngine Tensor Execution',
    inputs: [{ id: 'tensor-in', label: 'NCHW Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'tensor-out', label: 'Raw Output Tensor', dataType: 'tensor' },
      { id: 'json-out', label: 'Inference Metadata JSON', dataType: 'metadata_json' },
    ],
    defaultParams: {
      modelPath: '',
      precision: 'FP16',
      batchSize: 1,
      workspaceMb: 2048,
      dynamicShapes: 'min=(1,3,640,640), opt=(1,3,640,640), max=(4,3,640,640)',
      confidence: 0.4,
    },
    icon: <Cpu className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-ensemble',
    label: 'TensorRT Multi-Stream Ensemble',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'Dual-Context Async Engine Graph',
    inputs: [{ id: 'tensor-in', label: 'Batched Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'tensor-out', label: 'Fused Output Tensor', dataType: 'tensor' },
      { id: 'json-out', label: 'Ensemble Metrics JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { precision: 'FP16', batchSize: 4, workspaceMb: 4096 },
    icon: <Network className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-quant',
    label: 'TensorRT FP16/INT8 Calibrator',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'IInt8EntropyCalibrator2',
    inputs: [{ id: 'tensor-in', label: 'FP32 Tensor In', dataType: 'tensor', required: true }],
    outputs: [{ id: 'tensor-out', label: 'Calibrated Tensor Out', dataType: 'tensor' }],
    defaultParams: { precision: 'INT8', calibrationCache: true, workspaceMb: 2048 },
    icon: <Gauge className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-nms',
    label: 'CUDA Batched NMS (EfficientNMS)',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'TensorRT Plugin -> Detections JSON',
    inputs: [{ id: 'tensor-in', label: 'Raw Logits Tensor', dataType: 'tensor', required: true }],
    outputs: [{ id: 'json-out', label: 'Filtered Boxes JSON', dataType: 'metadata_json' }],
    defaultParams: { confidence: 0.45, outputClasses: '80 (COCO)' },
    icon: <Filter className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-post',
    label: 'TensorRT Pose / Seg Decoder',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'Mask & Keypoint Decoder',
    inputs: [{ id: 'tensor-in', label: 'Output Tensor In', dataType: 'tensor', required: true }],
    outputs: [{ id: 'json-out', label: 'Keypoints / Masks JSON', dataType: 'metadata_json' }],
    defaultParams: { confidence: 0.5 },
    icon: <Sparkles className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-reid',
    label: 'TensorRT Feature Embedding (ReID)',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'L2-Normalized 512-D Descriptor',
    inputs: [{ id: 'tensor-in', label: 'Crop Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'tensor-out', label: 'Embedding Tensor', dataType: 'tensor' },
      { id: 'json-out', label: 'Feature Vectors JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { precision: 'FP16', batchSize: 8 },
    icon: <Crosshair className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-trt-depth',
    label: 'TensorRT Depth / Disparity Postproc',
    category: 'tensorrt',
    group: 'TENSORRT',
    subtitle: 'Metric Depth Colormap Kernel',
    inputs: [{ id: 'tensor-in', label: 'Depth Tensor In', dataType: 'tensor', required: true }],
    outputs: [
      { id: 'mem-out', label: 'Depth Map CUDA Mem', dataType: 'cuda_memory' },
      { id: 'json-out', label: 'Range Histogram JSON', dataType: 'metadata_json' },
    ],
    defaultParams: { precision: 'FP16', batchSize: 1 },
    icon: <Layers className="w-3.5 h-3.5" />,
  },

  // ==================== SINKS & OUTPUTS (6) ====================
  {
    id: 'lib-ds-enc',
    label: 'NvENC Video Sink',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'nvv4l2h264enc -> MP4 / MKV',
    inputs: [{ id: 'stream-in', label: 'NVMM Video Stream', dataType: 'video_stream', required: true }],
    outputs: [],
    defaultParams: { codec: 'H.264', bitrate: '8 Mbps' },
    icon: <Clapperboard className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-sink-rtsp',
    label: 'RTSP / WebRTC Egress Sink',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'GstRtspServer Low-Latency Stream',
    inputs: [{ id: 'stream-in', label: 'NVMM Video Stream', dataType: 'video_stream', required: true }],
    outputs: [],
    defaultParams: {
      codec: 'H.264',
      bitrate: '6 Mbps',
      rtspBindHost: '0.0.0.0',
      rtspPort: 8554,
      rtspMountPath: '/tensorstreamer/live',
      rtspProtocol: 'RTSP (TCP/UDP)',
    },
    icon: <Globe className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-sink-json',
    label: 'JSON Telemetry / Kafka Sink',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'nvmsgconv + JSON Event Stream',
    inputs: [{ id: 'json-in', label: 'Structured JSON In', dataType: 'metadata_json', required: true }],
    outputs: [],
    defaultParams: { brokerTopic: 'tensorstreamer.detections' },
    icon: <Send className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-sink-webhook',
    label: 'REST Webhook / Alert Dispatcher',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'Async HTTP Event Trigger',
    inputs: [{ id: 'json-in', label: 'Alert Payload JSON', dataType: 'metadata_json', required: true }],
    outputs: [],
    defaultParams: { brokerTopic: 'alerts.webhook.v1', webhookUrl: '' },
    icon: <Bell className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-sink-d2h',
    label: 'CUDA D2H Host Memory Sink',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'cudaMemcpyAsync (Device -> Host)',
    inputs: [{ id: 'mem-in', label: 'CUDA Mem In', dataType: 'cuda_memory', required: true }],
    outputs: [],
    icon: <HardDriveDownload className="w-3.5 h-3.5" />,
  },
  {
    id: 'lib-sink-npy',
    label: 'Tensor Checkpoint (.npy) Sink',
    category: 'sink',
    group: 'SINKS & OUTPUTS',
    subtitle: 'D2H Tensor Archive Writer',
    inputs: [{ id: 'tensor-in', label: 'Tensor In', dataType: 'tensor', required: true }],
    outputs: [],
    icon: <HardDrive className="w-3.5 h-3.5" />,
  },
];
