import type {
  GraphValidationIssue,
  GraphValidationResult,
  NodePortSpec,
  PipelineEdgeData,
  PipelineNodeData,
  PortDataType,
  WorkspaceItem,
} from '../types/studio.ts';

export const PORT_TYPE_META: Record<
  PortDataType,
  {
    label: string;
    shortLabel: string;
    color: string;
    defaultShape: string;
    defaultDtype: string;
    memoryLocation: string;
    isStream: boolean;
  }
> = {
  video_stream: {
    label: 'NVMM Video Stream',
    shortLabel: 'STREAM',
    color: '#0284C7',
    defaultShape: '[1920x1080 | NV12]',
    defaultDtype: 'NVMM',
    memoryLocation: 'NVMM Surface Buffer (Zero-Copy)',
    isStream: true,
  },
  cuda_memory: {
    label: 'CUDA Device Memory Block',
    shortLabel: 'CUDA MEM',
    color: '#0078D4',
    defaultShape: '[640x640x3 | uint8*]',
    defaultDtype: 'CUDA Ptr',
    memoryLocation: 'CUDA Global Device Memory',
    isStream: false,
  },
  tensor: {
    label: 'Tensor Buffer (NCHW)',
    shortLabel: 'TENSOR',
    color: '#6D28D9',
    defaultShape: '[1, 3, 640, 640]',
    defaultDtype: 'FP16',
    memoryLocation: 'CUDA Device Tensor (Async)',
    isStream: false,
  },
  metadata_json: {
    label: 'Structured JSON / Metadata',
    shortLabel: 'JSON',
    color: '#B45309',
    defaultShape: '{detections[], frame_id}',
    defaultDtype: 'JSON',
    memoryLocation: 'Host Pinned / NvDsMeta',
    isStream: false,
  },
};

export function getNodeInputs(data: PipelineNodeData): NodePortSpec[] {
  if (Array.isArray(data.inputs) && data.inputs.length > 0) return data.inputs;
  if (data.inputPort) {
    const dt: PortDataType =
      data.category === 'deepstream'
        ? 'video_stream'
        : data.category === 'tensorrt'
          ? 'tensor'
          : 'cuda_memory';
    return [{ id: 'in-0', label: data.inputPort, dataType: dt, required: true }];
  }
  return [];
}

export function getNodeOutputs(data: PipelineNodeData): NodePortSpec[] {
  if (Array.isArray(data.outputs) && data.outputs.length > 0) return data.outputs;
  if (data.outputPort) {
    const dt: PortDataType =
      data.category === 'deepstream' || data.category === 'source'
        ? 'video_stream'
        : data.category === 'tensorrt'
          ? 'metadata_json'
          : 'cuda_memory';
    return [{ id: 'out-0', label: data.outputPort, dataType: dt }];
  }
  return [];
}

export function isPortConnectionCompatible(
  sourcePort: NodePortSpec | undefined,
  targetPort: NodePortSpec | undefined,
): { ok: boolean; reason?: string } {
  if (!sourcePort || !targetPort) {
    return { ok: false, reason: 'Missing source or target port definition.' };
  }
  if (sourcePort.dataType !== targetPort.dataType) {
    const srcName = PORT_TYPE_META[sourcePort.dataType].label;
    const dstName = PORT_TYPE_META[targetPort.dataType].label;
    return {
      ok: false,
      reason: `Type mismatch: cannot connect ${srcName} (${sourcePort.label}) to ${dstName} (${targetPort.label}). Use a bridge/converter node.`,
    };
  }
  return { ok: true };
}

export function buildEdgeDataForPorts(
  sourcePort: NodePortSpec,
  targetPort: NodePortSpec,
  sourceNodeData?: PipelineNodeData,
): PipelineEdgeData {
  const meta = PORT_TYPE_META[sourcePort.dataType];
  const batch = sourceNodeData?.params?.batchSize ?? 1;
  const prec = sourceNodeData?.params?.precision || meta.defaultDtype;
  let tensorShape = meta.defaultShape;
  if (sourcePort.dataType === 'tensor') {
    tensorShape = `[${batch}, 3, 640, 640]`;
  } else if (sourcePort.dataType === 'video_stream' && sourceNodeData?.params?.resolution) {
    tensorShape = `[${sourceNodeData.params.resolution} | NV12]`;
  }
  return {
    dataType: sourcePort.dataType,
    sourcePortLabel: sourcePort.label,
    targetPortLabel: targetPort.label,
    tensorShape,
    dtype: sourcePort.dataType === 'metadata_json' ? 'JSON' : prec,
    memoryLocation: meta.memoryLocation,
    bandwidthGbs: null,
    zeroCopy: sourcePort.dataType !== 'metadata_json',
  };
}

export function validatePipelineGraph(graph: WorkspaceItem['graph']): GraphValidationResult {
  const errors: GraphValidationIssue[] = [];
  const warnings: GraphValidationIssue[] = [];

  if (!graph || graph.nodes.length === 0) {
    errors.push({
      severity: 'error',
      message: 'Pipeline graph has no nodes. Add a Source, Compute, and Sink node.',
    });
    return { valid: false, errors, warnings, executionOrder: [] };
  }

  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
  const adj = new Map<string, string[]>();
  const inDegree = new Map<string, number>();

  for (const n of graph.nodes) {
    adj.set(n.id, []);
    inDegree.set(n.id, 0);
  }

  // 1. Validate every edge's source/target nodes & port data type compatibility
  const connectedInputs = new Set<string>();
  const connectedOutputs = new Set<string>();

  for (const edge of graph.edges) {
    const src = nodeMap.get(edge.source);
    const dst = nodeMap.get(edge.target);
    if (!src || !dst) {
      errors.push({
        severity: 'error',
        edgeId: edge.id,
        message: `Edge ${edge.id} references a non-existent node.`,
      });
      continue;
    }
    if (edge.source === edge.target) {
      errors.push({
        severity: 'error',
        edgeId: edge.id,
        nodeId: edge.source,
        message: `Self-loop detected on node "${src.data.label}".`,
      });
      continue;
    }

    const srcOutputs = getNodeOutputs(src.data);
    const dstInputs = getNodeInputs(dst.data);
    const srcPort =
      (edge.sourceHandle ? srcOutputs.find((p) => p.id === edge.sourceHandle) : srcOutputs[0]) ||
      srcOutputs[0];
    const dstPort =
      (edge.targetHandle ? dstInputs.find((p) => p.id === edge.targetHandle) : dstInputs[0]) ||
      dstInputs[0];

    const compat = isPortConnectionCompatible(srcPort, dstPort);
    if (!compat.ok) {
      errors.push({
        severity: 'error',
        edgeId: edge.id,
        message: `${src.data.label} -> ${dst.data.label}: ${compat.reason}`,
      });
    } else if (srcPort && dstPort) {
      connectedOutputs.add(`${src.id}:${srcPort.id}`);
      connectedInputs.add(`${dst.id}:${dstPort.id}`);
    }

    adj.get(edge.source)?.push(edge.target);
    inDegree.set(edge.target, (inDegree.get(edge.target) ?? 0) + 1);
  }

  // 2. Topological Sort (Kahn's algorithm) to detect cycles and determine execution order
  const queue: string[] = [];
  for (const [id, deg] of inDegree.entries()) {
    if (deg === 0) queue.push(id);
  }
  const executionOrder: string[] = [];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    executionOrder.push(cur);
    for (const nxt of adj.get(cur) || []) {
      const nextDeg = (inDegree.get(nxt) ?? 0) - 1;
      inDegree.set(nxt, nextDeg);
      if (nextDeg === 0) queue.push(nxt);
    }
  }
  if (executionOrder.length < graph.nodes.length) {
    errors.push({
      severity: 'error',
      message: 'Cycle detected in execution graph. Execution graphs must be acyclic (DAG).',
    });
  }

  // 3. Validate source presence and required input ports
  const hasSource = graph.nodes.some((n) => n.data.category === 'source');
  if (!hasSource) {
    warnings.push({
      severity: 'warning',
      message: 'No Source node (RTSP / V4L2 / File / H2D) found at graph entry.',
    });
  }

  for (const n of graph.nodes) {
    const inputs = getNodeInputs(n.data);
    for (const inp of inputs) {
      if (inp.required !== false && !connectedInputs.has(`${n.id}:${inp.id}`)) {
        errors.push({
          severity: 'error',
          nodeId: n.id,
          message: `Node "${n.data.label}" is missing required input "${inp.label}" (${PORT_TYPE_META[inp.dataType].shortLabel}).`,
        });
      }
    }

    // Node-specific parameter sanity checks
    if (n.data.category === 'tensorrt' && n.data.templateId === 'lib-trt-yolo') {
      const mp = String(n.data.params?.modelPath || '').trim();
      if (!mp) {
        warnings.push({
          severity: 'warning',
          nodeId: n.id,
          message: `"${n.data.label}" has no .engine or .onnx model path configured.`,
        });
      }
    }
    if (n.data.category === 'source' && n.data.templateId === 'lib-rtsp') {
      const url = String(n.data.params?.rtspUrl || '').trim();
      if (!url) {
        warnings.push({
          severity: 'warning',
          nodeId: n.id,
          message: `"${n.data.label}" has no RTSP URL set in node properties.`,
        });
      }
    }
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    executionOrder,
  };
}
