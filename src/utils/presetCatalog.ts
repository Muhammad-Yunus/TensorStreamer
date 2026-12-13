import { LIBRARY_ITEMS, type LibraryTemplate } from '../components/NodeLibraryCatalog';
import type { PipelineNodeData, WorkspaceItem } from '../types/studio';
import { buildEdgeDataForPorts } from './graphValidation';

export type PresetComplexity = 'Simple' | 'Intermediate' | 'Advanced';

export interface ProjectPreset {
  id: string;
  order: number;
  title: string;
  description: string;
  complexity: PresetComplexity;
  category: WorkspaceItem['category'];
  tags: string[];
  buildGraph: () => WorkspaceItem['graph'];
}

const TEMPLATE_MAP = new Map<string, LibraryTemplate>(LIBRARY_ITEMS.map((t) => [t.id, t]));

function createNodeFromTemplate(
  id: string,
  templateId: string,
  position: { x: number; y: number },
  overrides?: {
    label?: string;
    cudaStreamId?: string;
    params?: Partial<PipelineNodeData['params']>;
  },
): WorkspaceItem['graph']['nodes'][number] {
  const tpl = TEMPLATE_MAP.get(templateId);
  if (!tpl) {
    throw new Error(`Unknown node template: ${templateId}`);
  }
  const streamId = overrides?.cudaStreamId || 'Stream_0 (Async)';
  return {
    id,
    type: 'pipelineNode',
    position,
    data: {
      templateId: tpl.id,
      label: overrides?.label || tpl.label,
      category: tpl.category,
      subtitle: tpl.subtitle,
      metaLines: [streamId],
      inputs: tpl.inputs,
      outputs: tpl.outputs,
      params: {
        precision: 'FP16',
        batchSize: 1,
        cudaStreamId: streamId,
        memoryMb: null,
        devicePtr: null,
        executionTimeMs: null,
        ...tpl.defaultParams,
        ...overrides?.params,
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
}

function connectNodes(
  nodes: WorkspaceItem['graph']['nodes'],
  links: Array<{
    source: string;
    sourceHandle: string;
    target: string;
    targetHandle: string;
  }>,
): WorkspaceItem['graph']['edges'] {
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  return links.map((link, idx) => {
    const src = nodeMap.get(link.source)!;
    const dst = nodeMap.get(link.target)!;
    const srcPort = src.data.outputs.find((p) => p.id === link.sourceHandle)!;
    const dstPort = dst.data.inputs.find((p) => p.id === link.targetHandle)!;
    return {
      id: `edge-${idx + 1}-${link.source}-${link.target}`,
      source: link.source,
      sourceHandle: link.sourceHandle,
      target: link.target,
      targetHandle: link.targetHandle,
      data: buildEdgeDataForPorts(srcPort, dstPort, src.data),
    };
  });
}

export const PROJECT_PRESETS: ProjectPreset[] = [
  // 1. SIMPLE
  {
    id: 'preset-01-video-passthrough',
    order: 1,
    title: '01 · Video Transcode & NvOSD Passthrough',
    description:
      'Starter DeepStream pipeline reading an MP4 file through NVDEC, muxing into NVMM surfaces, rendering OSD labels, and encoding to H.264.',
    complexity: 'Simple',
    category: 'DeepStream',
    tags: ['Starter', 'DeepStream', 'NVDEC', 'NvENC'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-file', { x: 40, y: 120 }),
        createNodeFromTemplate('n2', 'lib-ds-mux', { x: 380, y: 120 }),
        createNodeFromTemplate('n3', 'lib-ds-osd', { x: 720, y: 120 }),
        createNodeFromTemplate('n4', 'lib-ds-enc', { x: 1060, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'stream-out', target: 'n3', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'stream-out', target: 'n4', targetHandle: 'stream-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 2. SIMPLE
  {
    id: 'preset-02-rtsp-json-probe',
    order: 2,
    title: '02 · Live RTSP Stream to JSON Detections',
    description:
      'Minimal edge inference pipeline connecting an RTSP camera feed to DeepStream nvinfer and exporting bounding-box metadata to a JSON/Kafka topic.',
    complexity: 'Simple',
    category: 'RTSP Streams',
    tags: ['Starter', 'RTSP', 'nvinfer', 'JSON'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-rtsp', { x: 40, y: 120 }),
        createNodeFromTemplate('n2', 'lib-ds-mux', { x: 380, y: 120 }),
        createNodeFromTemplate('n3', 'lib-ds-nvinfer', { x: 720, y: 120 }),
        createNodeFromTemplate('n4', 'lib-sink-json', { x: 1080, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'stream-out', target: 'n3', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'json-out', target: 'n4', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 3. SIMPLE
  {
    id: 'preset-03-cuda-filter-chain',
    order: 3,
    title: '03 · CUDA Color Convert & Bilateral Filter',
    description:
      'Pure CUDA memory pipeline demonstrating async H2D upload, NV12-to-RGB color conversion, shared-memory bilateral denoising, and D2H download.',
    complexity: 'Simple',
    category: 'Custom CUDA',
    tags: ['Starter', 'CUDA', 'Shared Memory', 'H2D/D2H'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-cuda-h2d', { x: 40, y: 120 }),
        createNodeFromTemplate('n2', 'lib-cuda-cvt', { x: 380, y: 120 }),
        createNodeFromTemplate('n3', 'lib-cuda-bilateral', { x: 720, y: 120 }),
        createNodeFromTemplate('n4', 'lib-sink-d2h', { x: 1060, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'mem-out', target: 'n2', targetHandle: 'mem-in' },
        { source: 'n2', sourceHandle: 'mem-out', target: 'n3', targetHandle: 'mem-in' },
        { source: 'n3', sourceHandle: 'mem-out', target: 'n4', targetHandle: 'mem-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 4. INTERMEDIATE
  {
    id: 'preset-04-trt-fp16-yolo',
    order: 4,
    title: '04 · TensorRT FP16 Object Detection + NMS',
    description:
      'Standard high-throughput TensorRT FP16 vision graph: H2D upload, bilinear NCHW tensor packing, execute_async_v3 engine, EfficientNMS, and JSON sink.',
    complexity: 'Intermediate',
    category: 'TensorRT',
    tags: ['TensorRT', 'FP16', 'EfficientNMS', 'NCHW'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-cuda-h2d', { x: 40, y: 120 }),
        createNodeFromTemplate('n2', 'lib-cuda-resize', { x: 370, y: 120 }),
        createNodeFromTemplate(
          'n3',
          'lib-trt-yolo',
          { x: 700, y: 120 },
          {
            cudaStreamId: 'Stream_1 (Async)',
            params: { modelPath: 'data/models/yolov8n.fp16.engine', precision: 'FP16' },
          },
        ),
        createNodeFromTemplate(
          'n4',
          'lib-trt-nms',
          { x: 1050, y: 120 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),
        createNodeFromTemplate('n5', 'lib-sink-json', { x: 1390, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'mem-out', target: 'n2', targetHandle: 'mem-in' },
        { source: 'n2', sourceHandle: 'tensor-out', target: 'n3', targetHandle: 'tensor-in' },
        { source: 'n3', sourceHandle: 'tensor-out', target: 'n4', targetHandle: 'tensor-in' },
        { source: 'n4', sourceHandle: 'json-out', target: 'n5', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 5. INTERMEDIATE
  {
    id: 'preset-05-zero-copy-cuda-bridge',
    order: 5,
    title: '05 · Zero-Copy V4L2 + Custom CUDA Kernel Bridge',
    description:
      'Captures MIPI/USB camera frames into NVMM, bridges to a custom inline .cu kernel via zero-copy pointers, and converts back to NVMM for OSD & NvENC.',
    complexity: 'Intermediate',
    category: 'Custom CUDA',
    tags: ['Zero-Copy', 'NVRTC .cu', 'NVMM Bridge', 'V4L2'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-v4l2', { x: 40, y: 120 }),
        createNodeFromTemplate('n2', 'lib-ds-bridge', { x: 370, y: 120 }),
        createNodeFromTemplate('n3', 'lib-cuda-custom', { x: 710, y: 120 }),
        createNodeFromTemplate('n4', 'lib-cuda-to-nvmm', { x: 1040, y: 120 }),
        createNodeFromTemplate('n5', 'lib-ds-osd', { x: 1370, y: 120 }),
        createNodeFromTemplate('n6', 'lib-ds-enc', { x: 1700, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'mem-out', target: 'n3', targetHandle: 'mem-in' },
        { source: 'n3', sourceHandle: 'mem-out', target: 'n4', targetHandle: 'mem-in' },
        { source: 'n4', sourceHandle: 'stream-out', target: 'n5', targetHandle: 'stream-in' },
        { source: 'n5', sourceHandle: 'stream-out', target: 'n6', targetHandle: 'stream-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 6. INTERMEDIATE
  {
    id: 'preset-06-int8-quant-pipeline',
    order: 6,
    title: '06 · INT8 Entropy Calibration & Quantized Inference',
    description:
      'Runs FP32 calibration batches through IInt8EntropyCalibrator2, casts to TensorRT INT8 execution, computes warp softmax scores, and archives output tensors.',
    complexity: 'Intermediate',
    category: 'TensorRT',
    tags: ['INT8', 'Calibrator', 'TensorRT', 'Warp Softmax'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-src-tensor', { x: 40, y: 140 }),
        createNodeFromTemplate('n2', 'lib-trt-quant', { x: 370, y: 140 }),
        createNodeFromTemplate(
          'n3',
          'lib-trt-yolo',
          { x: 710, y: 140 },
          {
            cudaStreamId: 'Stream_1 (Async)',
            params: { modelPath: 'data/models/classifier.int8.engine', precision: 'INT8', batchSize: 4 },
          },
        ),
        createNodeFromTemplate('n4', 'lib-cuda-softmax', { x: 1060, y: 140 }),
        createNodeFromTemplate('n5', 'lib-sink-npy', { x: 1410, y: 60 }),
        createNodeFromTemplate('n6', 'lib-sink-json', { x: 1410, y: 230 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'tensor-out', target: 'n2', targetHandle: 'tensor-in' },
        { source: 'n2', sourceHandle: 'tensor-out', target: 'n3', targetHandle: 'tensor-in' },
        { source: 'n3', sourceHandle: 'tensor-out', target: 'n4', targetHandle: 'tensor-in' },
        { source: 'n4', sourceHandle: 'tensor-out', target: 'n5', targetHandle: 'tensor-in' },
        { source: 'n4', sourceHandle: 'json-out', target: 'n6', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 7. INTERMEDIATE
  {
    id: 'preset-07-smart-city-roi-tracking',
    order: 7,
    title: '07 · Smart City Tracking & ROI Line-Crossing',
    description:
      'Full DeepStream analytics pipeline with PGIE object detection, ByteTrack multi-object tracking, ROI zone line-crossing analytics, OSD video, and webhook alerts.',
    complexity: 'Intermediate',
    category: 'DeepStream',
    tags: ['DeepStream', 'ByteTrack', 'NvDsAnalytics', 'Webhook'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-rtsp', { x: 40, y: 160 }),
        createNodeFromTemplate('n2', 'lib-ds-mux', { x: 360, y: 160 }),
        createNodeFromTemplate('n3', 'lib-ds-nvinfer', { x: 680, y: 160 }),
        createNodeFromTemplate('n4', 'lib-ds-track', { x: 1010, y: 160 }),
        createNodeFromTemplate(
          'n5',
          'lib-ds-analytics',
          { x: 1340, y: 160 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate('n6', 'lib-ds-osd', { x: 1680, y: 70 }),
        createNodeFromTemplate('n7', 'lib-ds-enc', { x: 2010, y: 70 }),
        createNodeFromTemplate('n8', 'lib-sink-webhook', { x: 1680, y: 260 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'stream-out', target: 'n3', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'stream-out', target: 'n4', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'json-out', target: 'n4', targetHandle: 'json-in' },
        { source: 'n4', sourceHandle: 'stream-out', target: 'n5', targetHandle: 'stream-in' },
        { source: 'n4', sourceHandle: 'json-out', target: 'n5', targetHandle: 'json-in' },
        { source: 'n5', sourceHandle: 'stream-out', target: 'n6', targetHandle: 'stream-in' },
        { source: 'n5', sourceHandle: 'json-out', target: 'n6', targetHandle: 'json-in' },
        { source: 'n6', sourceHandle: 'stream-out', target: 'n7', targetHandle: 'stream-in' },
        { source: 'n5', sourceHandle: 'json-out', target: 'n8', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 8. ADVANCED
  {
    id: 'preset-08-nvof-canny-motion',
    order: 8,
    title: '08 · Optical Flow (NVOF) + Canny Dual-Branch CUDA',
    description:
      'Concurrent CUDA stream pipeline ingesting via AppSrc, splitting zero-copy CUDA pointers into hardware NVOF motion estimation and Canny edge gradients.',
    complexity: 'Advanced',
    category: 'Custom CUDA',
    tags: ['NVOF', 'Canny Edge', 'Dual-Stream', 'Motion Vectors'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-src-appsrc', { x: 40, y: 170 }),
        createNodeFromTemplate('n2', 'lib-ds-bridge', { x: 370, y: 170 }),
        createNodeFromTemplate(
          'n3',
          'lib-cuda-nvof',
          { x: 720, y: 60 },
          { cudaStreamId: 'Stream_0 (Async)' },
        ),
        createNodeFromTemplate(
          'n4',
          'lib-cuda-canny',
          { x: 720, y: 280 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),
        createNodeFromTemplate('n5', 'lib-sink-json', { x: 1080, y: 40 }),
        createNodeFromTemplate('n6', 'lib-cuda-to-nvmm', { x: 1080, y: 260 }),
        createNodeFromTemplate('n7', 'lib-ds-enc', { x: 1410, y: 260 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'mem-out', target: 'n3', targetHandle: 'mem-in' },
        { source: 'n2', sourceHandle: 'mem-out', target: 'n4', targetHandle: 'mem-in' },
        { source: 'n3', sourceHandle: 'json-out', target: 'n5', targetHandle: 'json-in' },
        { source: 'n4', sourceHandle: 'mem-out', target: 'n6', targetHandle: 'mem-in' },
        { source: 'n6', sourceHandle: 'stream-out', target: 'n7', targetHandle: 'stream-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 9. ADVANCED
  {
    id: 'preset-09-cascaded-pgie-sgie-reid',
    order: 9,
    title: '09 · Cascaded PGIE + SGIE + TensorRT ReID Pipeline',
    description:
      'Multi-stage production graph combining PGIE detection, ByteTrack, SGIE attribute classification, CUDA ROI sub-tensor cropping, ReID feature embeddings, and WebRTC output.',
    complexity: 'Advanced',
    category: 'DeepStream',
    tags: ['PGIE + SGIE', 'ReID', 'ROI Crop', 'WebRTC'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-rtsp', { x: 40, y: 180 }),
        createNodeFromTemplate('n2', 'lib-ds-mux', { x: 350, y: 180 }),
        createNodeFromTemplate('n3', 'lib-ds-nvinfer', { x: 660, y: 180 }),
        createNodeFromTemplate('n4', 'lib-ds-track', { x: 980, y: 180 }),
        createNodeFromTemplate(
          'n5',
          'lib-ds-sgie',
          { x: 1310, y: 60 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate('n6', 'lib-ds-tiler', { x: 1640, y: 60 }),
        createNodeFromTemplate('n7', 'lib-sink-rtsp', { x: 1960, y: 60 }),
        createNodeFromTemplate('n8', 'lib-ds-bridge', { x: 1310, y: 290 }),
        createNodeFromTemplate(
          'n9',
          'lib-cuda-roi-crop',
          { x: 1640, y: 290 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),
        createNodeFromTemplate(
          'n10',
          'lib-trt-reid',
          { x: 1970, y: 290 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),
        createNodeFromTemplate('n11', 'lib-ds-meta-merge', { x: 2300, y: 180 }),
        createNodeFromTemplate('n12', 'lib-sink-json', { x: 2630, y: 180 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },
        { source: 'n2', sourceHandle: 'stream-out', target: 'n3', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'stream-out', target: 'n4', targetHandle: 'stream-in' },
        { source: 'n3', sourceHandle: 'json-out', target: 'n4', targetHandle: 'json-in' },
        { source: 'n4', sourceHandle: 'stream-out', target: 'n5', targetHandle: 'stream-in' },
        { source: 'n4', sourceHandle: 'json-out', target: 'n5', targetHandle: 'json-in' },
        { source: 'n5', sourceHandle: 'stream-out', target: 'n6', targetHandle: 'stream-in' },
        { source: 'n6', sourceHandle: 'stream-out', target: 'n7', targetHandle: 'stream-in' },
        { source: 'n4', sourceHandle: 'stream-out', target: 'n8', targetHandle: 'stream-in' },
        { source: 'n8', sourceHandle: 'mem-out', target: 'n9', targetHandle: 'mem-in' },
        { source: 'n4', sourceHandle: 'json-out', target: 'n9', targetHandle: 'json-in' },
        { source: 'n9', sourceHandle: 'tensor-out', target: 'n10', targetHandle: 'tensor-in' },
        { source: 'n5', sourceHandle: 'json-out', target: 'n11', targetHandle: 'json-in-a' },
        { source: 'n10', sourceHandle: 'json-out', target: 'n11', targetHandle: 'json-in-b' },
        { source: 'n11', sourceHandle: 'json-out', target: 'n12', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },

  // 10. ADVANCED
  {
    id: 'preset-10-autonomous-perception-ensemble',
    order: 10,
    title: '10 · Autonomous Perception Multi-Stream Ensemble',
    description:
      'Flagship multi-branch GPU perception suite running parallel homography dewarp + TensorRT pose/segmentation ensemble alongside INT8 metric depth post-processing and fused telemetry.',
    complexity: 'Advanced',
    category: 'TensorRT',
    tags: ['Ensemble', 'Segmentation', 'Metric Depth', 'Multi-Stream'],
    buildGraph: () => {
      const nodes = [
        createNodeFromTemplate('n1', 'lib-v4l2', { x: 40, y: 200 }),
        createNodeFromTemplate('n2', 'lib-ds-bridge', { x: 360, y: 200 }),

        // Branch A: Warp -> Resize -> Ensemble -> Pose/Seg -> Meta Merge
        createNodeFromTemplate(
          'n3',
          'lib-cuda-warp',
          { x: 700, y: 60 },
          { cudaStreamId: 'Stream_0 (Async)' },
        ),
        createNodeFromTemplate(
          'n4',
          'lib-cuda-resize',
          { x: 1030, y: 60 },
          { cudaStreamId: 'Stream_0 (Async)' },
        ),
        createNodeFromTemplate(
          'n5',
          'lib-trt-ensemble',
          { x: 1360, y: 60 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),
        createNodeFromTemplate(
          'n6',
          'lib-trt-post',
          { x: 1700, y: 60 },
          { cudaStreamId: 'Stream_1 (Async)' },
        ),

        // Branch B: Bilateral -> Resize -> FP16 Cast -> TRT Inference -> Depth -> NVMM -> OSD -> NvENC
        createNodeFromTemplate(
          'n7',
          'lib-cuda-bilateral',
          { x: 700, y: 320 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate(
          'n8',
          'lib-cuda-resize',
          { x: 1030, y: 320 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate(
          'n9',
          'lib-cuda-cast',
          { x: 1360, y: 320 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate(
          'n10',
          'lib-trt-yolo',
          { x: 1700, y: 320 },
          {
            cudaStreamId: 'Stream_2 (Async)',
            params: { modelPath: 'data/models/depth_anything_v2.fp16.engine', precision: 'FP16' },
          },
        ),
        createNodeFromTemplate(
          'n11',
          'lib-trt-depth',
          { x: 2040, y: 320 },
          { cudaStreamId: 'Stream_2 (Async)' },
        ),
        createNodeFromTemplate('n12', 'lib-cuda-to-nvmm', { x: 2380, y: 320 }),
        createNodeFromTemplate('n13', 'lib-ds-osd', { x: 2710, y: 320 }),
        createNodeFromTemplate('n14', 'lib-ds-enc', { x: 3040, y: 320 }),

        // Fused JSON Alert Sink
        createNodeFromTemplate('n15', 'lib-ds-meta-merge', { x: 2380, y: 120 }),
        createNodeFromTemplate('n16', 'lib-sink-json', { x: 2710, y: 120 }),
      ];
      const edges = connectNodes(nodes, [
        { source: 'n1', sourceHandle: 'stream-out', target: 'n2', targetHandle: 'stream-in' },

        // Branch A
        { source: 'n2', sourceHandle: 'mem-out', target: 'n3', targetHandle: 'mem-in' },
        { source: 'n3', sourceHandle: 'mem-out', target: 'n4', targetHandle: 'mem-in' },
        { source: 'n4', sourceHandle: 'tensor-out', target: 'n5', targetHandle: 'tensor-in' },
        { source: 'n5', sourceHandle: 'tensor-out', target: 'n6', targetHandle: 'tensor-in' },

        // Branch B
        { source: 'n2', sourceHandle: 'mem-out', target: 'n7', targetHandle: 'mem-in' },
        { source: 'n7', sourceHandle: 'mem-out', target: 'n8', targetHandle: 'mem-in' },
        { source: 'n8', sourceHandle: 'tensor-out', target: 'n9', targetHandle: 'tensor-in' },
        { source: 'n9', sourceHandle: 'tensor-out', target: 'n10', targetHandle: 'tensor-in' },
        { source: 'n10', sourceHandle: 'tensor-out', target: 'n11', targetHandle: 'tensor-in' },
        { source: 'n11', sourceHandle: 'mem-out', target: 'n12', targetHandle: 'mem-in' },
        { source: 'n12', sourceHandle: 'stream-out', target: 'n13', targetHandle: 'stream-in' },
        { source: 'n13', sourceHandle: 'stream-out', target: 'n14', targetHandle: 'stream-in' },

        // Merge metadata from both branches
        { source: 'n6', sourceHandle: 'json-out', target: 'n15', targetHandle: 'json-in-a' },
        { source: 'n11', sourceHandle: 'json-out', target: 'n15', targetHandle: 'json-in-b' },
        { source: 'n15', sourceHandle: 'json-out', target: 'n16', targetHandle: 'json-in' },
      ]);
      return { nodes, edges };
    },
  },
];
