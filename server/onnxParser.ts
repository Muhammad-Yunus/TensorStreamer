import type { ModelEdge, ModelLayerNode } from '../src/types/studio.ts';

interface ParsedAttr {
  name: string;
  ints: number[];
  i?: number;
  f?: number;
  s?: string;
}

interface ParsedOnnxNode {
  name: string;
  opType: string;
  inputs: string[];
  outputs: string[];
  attrs: Record<string, ParsedAttr>;
}

interface ParsedValueInfo {
  name: string;
  dims: string[];
}

interface ParsedInitializer {
  name: string;
  dims: number[];
  dataType: number;
}

class ProtoReader {
  private buf: Buffer;
  private pos = 0;

  constructor(buf: Buffer) {
    this.buf = buf;
  }

  hasMore(): boolean {
    return this.pos < this.buf.length;
  }

  readVarint(): number {
    let result = 0n;
    let shift = 0n;
    while (this.pos < this.buf.length) {
      const b = BigInt(this.buf[this.pos++]!);
      result |= (b & 0x7fn) << shift;
      if ((b & 0x80n) === 0n) break;
      shift += 7n;
    }
    return Number(result);
  }

  readSignedVarint(): number {
    let result = 0n;
    let shift = 0n;
    while (this.pos < this.buf.length) {
      const b = BigInt(this.buf[this.pos++]!);
      result |= (b & 0x7fn) << shift;
      if ((b & 0x80n) === 0n) break;
      shift += 7n;
    }
    // Interpret 64-bit two's complement
    if (result > 0x7fffffffffffffffn) {
      result -= 0x10000000000000000n;
    }
    return Number(result);
  }

  readTag(): { field: number; wire: number } {
    const key = this.readVarint();
    return { field: key >>> 3, wire: key & 0x7 };
  }

  readBytes(): Buffer {
    const len = this.readVarint();
    const slice = this.buf.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  readString(): string {
    return this.readBytes().toString('utf8');
  }

  readFloat(): number {
    const v = this.buf.readFloatLE(this.pos);
    this.pos += 4;
    return v;
  }

  skip(wire: number): void {
    if (wire === 0) {
      this.readVarint();
    } else if (wire === 1) {
      this.pos += 8;
    } else if (wire === 2) {
      const len = this.readVarint();
      this.pos += len;
    } else if (wire === 5) {
      this.pos += 4;
    } else {
      throw new Error(`Unsupported protobuf wire type: ${wire}`);
    }
  }
}

function parseTensorShapeDim(buf: Buffer): string {
  const r = new ProtoReader(buf);
  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 0) return String(r.readSignedVarint());
    if (field === 2 && wire === 2) return r.readString();
    r.skip(wire);
  }
  return '?';
}

function parseValueInfo(buf: Buffer): ParsedValueInfo {
  const r = new ProtoReader(buf);
  let name = '';
  const dims: string[] = [];
  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) {
      name = r.readString();
    } else if (field === 2 && wire === 2) {
      const typeReader = new ProtoReader(r.readBytes());
      while (typeReader.hasMore()) {
        const t = typeReader.readTag();
        if (t.field === 1 && t.wire === 2) {
          const tensorReader = new ProtoReader(typeReader.readBytes());
          while (tensorReader.hasMore()) {
            const tt = tensorReader.readTag();
            if (tt.field === 2 && tt.wire === 2) {
              const shapeReader = new ProtoReader(tensorReader.readBytes());
              while (shapeReader.hasMore()) {
                const st = shapeReader.readTag();
                if (st.field === 1 && st.wire === 2) {
                  dims.push(parseTensorShapeDim(shapeReader.readBytes()));
                } else {
                  shapeReader.skip(st.wire);
                }
              }
            } else {
              tensorReader.skip(tt.wire);
            }
          }
        } else {
          typeReader.skip(t.wire);
        }
      }
    } else {
      r.skip(wire);
    }
  }
  return { name, dims };
}

function parseInitializer(buf: Buffer): ParsedInitializer {
  const r = new ProtoReader(buf);
  let name = '';
  const dims: number[] = [];
  let dataType = 1;
  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1) {
      if (wire === 0) dims.push(r.readSignedVarint());
      else if (wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (sub.hasMore()) dims.push(sub.readSignedVarint());
      } else r.skip(wire);
    } else if (field === 2 && wire === 0) {
      dataType = r.readVarint();
    } else if (field === 8 && wire === 2) {
      name = r.readString();
    } else {
      r.skip(wire);
    }
  }
  return { name, dims, dataType };
}

function parseAttribute(buf: Buffer): ParsedAttr {
  const r = new ProtoReader(buf);
  const attr: ParsedAttr = { name: '', ints: [] };
  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) attr.name = r.readString();
    else if (field === 2 && wire === 5) attr.f = r.readFloat();
    else if (field === 3 && wire === 0) attr.i = r.readSignedVarint();
    else if (field === 4 && wire === 2) attr.s = r.readString();
    else if (field === 7) {
      if (wire === 0) attr.ints.push(r.readSignedVarint());
      else if (wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (sub.hasMore()) attr.ints.push(sub.readSignedVarint());
      } else r.skip(wire);
    } else {
      r.skip(wire);
    }
  }
  return attr;
}

function parseNode(buf: Buffer): ParsedOnnxNode {
  const r = new ProtoReader(buf);
  const node: ParsedOnnxNode = {
    name: '',
    opType: 'Unknown',
    inputs: [],
    outputs: [],
    attrs: {},
  };
  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) node.inputs.push(r.readString());
    else if (field === 2 && wire === 2) node.outputs.push(r.readString());
    else if (field === 3 && wire === 2) node.name = r.readString();
    else if (field === 4 && wire === 2) node.opType = r.readString();
    else if (field === 5 && wire === 2) {
      const a = parseAttribute(r.readBytes());
      if (a.name) node.attrs[a.name] = a;
    } else {
      r.skip(wire);
    }
  }
  return node;
}

function colorForOp(op: string): ModelLayerNode['colorClass'] {
  if (op.includes('Conv') || op.includes('BatchNorm')) return 'blue';
  if (
    op.includes('Relu') ||
    op.includes('Silu') ||
    op.includes('Sigmoid') ||
    op.includes('Clip') ||
    op.includes('Transpose') ||
    op.includes('Gather') ||
    op.includes('Unsqueeze')
  ) {
    return 'emerald';
  }
  if (
    op.includes('Concat') ||
    op.includes('Reshape') ||
    op.includes('Split') ||
    op.includes('Slice') ||
    op.includes('Pool')
  ) {
    return 'amber';
  }
  if (op.includes('Resize') || op.includes('Upsample')) return 'teal';
  if (
    op.includes('MatMul') ||
    op.includes('Gemm') ||
    op.includes('Add') ||
    op.includes('Mul') ||
    op.includes('Div') ||
    op.includes('Pow')
  ) {
    return 'indigo';
  }
  return 'slate';
}

function bytesPerElem(dtype: number): number {
  if (dtype === 1 || dtype === 6 || dtype === 12) return 4;
  if (dtype === 10 || dtype === 16) return 2;
  if (dtype === 2 || dtype === 3) return 1;
  if (dtype === 7 || dtype === 11) return 8;
  return 4;
}

function extractStageFromName(displayName: string, idx: number, stageSize: number): string {
  const segMatch = displayName.match(/(model\.\d+|stage[_-]?\d+|layer\d+|backbone)/i);
  if (segMatch?.[1]) {
    return segMatch[1];
  }
  const stageNum = Math.min(4, Math.floor(idx / stageSize) + 1);
  return `Stage ${stageNum}`;
}

export function parseOnnxBinary(buf: Buffer, filename: string): {
  inputShape: string;
  totalLayers: number;
  fusibleLayers: number;
  layers: ModelLayerNode[];
  edges: ModelEdge[];
} {
  const modelReader = new ProtoReader(buf);
  const nodes: ParsedOnnxNode[] = [];
  const graphInputs: ParsedValueInfo[] = [];
  const graphOutputs: ParsedValueInfo[] = [];
  const valueInfos = new Map<string, ParsedValueInfo>();
  const initializers = new Map<string, ParsedInitializer>();

  while (modelReader.hasMore()) {
    const { field, wire } = modelReader.readTag();
    if (field === 7 && wire === 2) {
      // GraphProto
      const graphReader = new ProtoReader(modelReader.readBytes());
      while (graphReader.hasMore()) {
        const gf = graphReader.readTag();
        if (gf.field === 1 && gf.wire === 2) {
          nodes.push(parseNode(graphReader.readBytes()));
        } else if (gf.field === 5 && gf.wire === 2) {
          const init = parseInitializer(graphReader.readBytes());
          if (init.name) initializers.set(init.name, init);
        } else if (gf.field === 11 && gf.wire === 2) {
          const vi = parseValueInfo(graphReader.readBytes());
          if (vi.name) {
            graphInputs.push(vi);
            valueInfos.set(vi.name, vi);
          }
        } else if (gf.field === 12 && gf.wire === 2) {
          const vi = parseValueInfo(graphReader.readBytes());
          if (vi.name) {
            graphOutputs.push(vi);
            valueInfos.set(vi.name, vi);
          }
        } else if (gf.field === 13 && gf.wire === 2) {
          const vi = parseValueInfo(graphReader.readBytes());
          if (vi.name) valueInfos.set(vi.name, vi);
        } else {
          graphReader.skip(gf.wire);
        }
      }
    } else {
      modelReader.skip(wire);
    }
  }

  if (nodes.length === 0) {
    throw new Error(`No computation graph nodes found in ${filename}. Ensure file is a valid ONNX protobuf.`);
  }

  const realGraphInputs = graphInputs.filter((gi) => !initializers.has(gi.name));
  const primaryInput = realGraphInputs[0] || graphInputs[0];
  const inputShapeStr =
    primaryInput && primaryInput.dims.length > 0 ? primaryInput.dims.join(', ') : 'dynamic';

  // Render full ONNX graph up to 450 operators (e.g. YOLO11n-seg 355 ops) with Dagre layout
  const totalLayers = nodes.length;
  const maxVisible = Math.min(totalLayers, 450);
  const visibleNodes = nodes.slice(0, maxVisible);

  // Count real Conv+Activation/BatchNorm fusible patterns across entire graph
  let fusibleLayers = 0;
  for (let i = 0; i < nodes.length - 1; i++) {
    const cur = nodes[i]!.opType;
    const nxt = nodes[i + 1]!.opType;
    if (
      (cur === 'Conv' || cur === 'Gemm' || cur === 'MatMul') &&
      (nxt === 'Sigmoid' || nxt === 'Relu' || nxt === 'Silu' || nxt === 'BatchNormalization' || nxt === 'Clip')
    ) {
      fusibleLayers++;
    }
  }

  const layers: ModelLayerNode[] = [];
  const outputProducer = new Map<string, string>();

  // Input nodes
  const inputNodes = realGraphInputs.length > 0 ? realGraphInputs : primaryInput ? [primaryInput] : [];
  inputNodes.forEach((gi, giIdx) => {
    const giShape = gi.dims.length > 0 ? gi.dims.join(', ') : 'dynamic';
    const inputId = `onnx-input-${giIdx}`;
    layers.push({
      id: inputId,
      stage: 'Inputs',
      treeLabel: `${gi.name || 'input'} (${giShape})`,
      name: gi.name || 'Input',
      opType: gi.name || 'Input',
      colorClass: 'slate',
      subtitle: giShape,
      kernel: 'N/A',
      stride: 'N/A',
      padding: 'N/A',
      inputShape: `(${giShape})`,
      outputShape: `(${giShape})`,
      weightsDesc: '0 MB (Input Tensor)',
      bias: false,
      groups: 1,
      dilation: '[1, 1]',
      latencyMs: null,
      smOccupancy: null,
      netronAttrs: giShape !== 'dynamic' ? [`shape ⟨${gi.dims.join('×')}⟩`] : [],
      position: { x: 160 + giIdx * 180, y: 20 },
    });
    if (gi.name) {
      outputProducer.set(gi.name, inputId);
    }
  });

  const stageSize = Math.max(1, Math.ceil(visibleNodes.length / 4));

  visibleNodes.forEach((n, idx) => {
    const id = `onnx-node-${idx}`;
    const displayName = n.name || `${n.opType}_${idx}`;
    const stageName = extractStageFromName(displayName, idx, stageSize);

    const kernelAttr = n.attrs['kernel_shape']?.ints;
    const strideAttr = n.attrs['strides']?.ints;
    const padAttr = n.attrs['pads']?.ints;
    const groupAttr = n.attrs['group']?.i;
    const dilAttr = n.attrs['dilations']?.ints;

    let weightBytes = 0;
    let weightShape = '';
    let hasBias = false;
    const netronAttrs: string[] = [];

    for (const inp of n.inputs) {
      const init = initializers.get(inp);
      if (init) {
        const elems = init.dims.reduce((a, b) => a * Math.max(1, b), 1);
        weightBytes += elems * bytesPerElem(init.dataType);
        const dimsFormatted = init.dims.length > 0 ? init.dims.join('×') : 'scalar';
        if (init.dims.length >= 2) {
          if (!weightShape) weightShape = `[${init.dims.join(', ')}]`;
          if (n.opType === 'Conv' || n.opType === 'Gemm' || n.opType === 'MatMul') {
            netronAttrs.push(`W ⟨${dimsFormatted}⟩`);
          } else {
            netronAttrs.push(`B ⟨${dimsFormatted}⟩`);
          }
        } else if (init.dims.length === 1) {
          hasBias = true;
          if (n.opType === 'Conv' || n.opType === 'Gemm') {
            netronAttrs.push(`B ⟨${dimsFormatted}⟩`);
          } else if (n.opType === 'Reshape') {
            netronAttrs.push(`shape ⟨${dimsFormatted}⟩`);
          } else {
            netronAttrs.push(`const ⟨${dimsFormatted}⟩`);
          }
        } else if (n.opType !== 'Conv') {
          netronAttrs.push('scalar const');
        }
      }
    }

    if (n.opType === 'Gather' && n.attrs['axis']?.i !== undefined) {
      netronAttrs.push(`axis = ${n.attrs['axis'].i}`);
    }
    if (n.opType === 'Concat' && n.attrs['axis']?.i !== undefined && netronAttrs.length > 0) {
      netronAttrs.push(`axis = ${n.attrs['axis'].i}`);
    }

    const firstIn = n.inputs.find((inp) => !initializers.has(inp)) || n.inputs[0] || '';
    const firstOut = n.outputs[0] || '';
    const inVi = valueInfos.get(firstIn);
    const outVi = valueInfos.get(firstOut);
    const inShape = inVi?.dims.length ? `(${inVi.dims.join(', ')})` : '(dynamic)';
    const outShape = outVi?.dims.length ? `(${outVi.dims.join(', ')})` : '(dynamic)';

    const kernelStr = kernelAttr?.length ? `[${kernelAttr.join(', ')}]` : 'N/A';
    const strideStr = strideAttr?.length ? `[${strideAttr.join(', ')}]` : '[1, 1]';
    const padStr = padAttr?.length ? `[${padAttr.slice(0, 2).join(', ')}]` : '[0, 0]';

    layers.push({
      id,
      stage: stageName,
      treeLabel: `${displayName} (${n.opType})`,
      name: displayName,
      opType: n.opType,
      colorClass: colorForOp(n.opType),
      subtitle: kernelAttr?.length
        ? `${n.opType} | k=${kernelStr} s=${strideStr}`
        : `${n.opType} | ${outShape}`,
      kernel: kernelStr,
      stride: strideStr,
      padding: padStr,
      inputShape: inShape,
      outputShape: outShape,
      weightsDesc:
        weightBytes > 0
          ? `${weightShape || '[const]'} (${(weightBytes / (1024 * 1024)).toFixed(3)} MB)`
          : '0 MB (Activation / View)',
      bias: hasBias,
      groups: groupAttr ?? 1,
      dilation: dilAttr?.length ? `[${dilAttr.join(', ')}]` : '[1, 1]',
      latencyMs: null,
      smOccupancy: null,
      tensorCoreActive: n.opType === 'Conv' || n.opType === 'MatMul' || n.opType === 'Gemm',
      netronAttrs: netronAttrs.slice(0, 3),
      position: { x: 160, y: 120 + idx * 80 },
    });

    for (const outName of n.outputs) {
      if (outName) outputProducer.set(outName, id);
    }
  });

  const edges: ModelEdge[] = [];
  const seenEdge = new Set<string>();
  visibleNodes.forEach((n, idx) => {
    const targetId = `onnx-node-${idx}`;
    for (const inp of n.inputs) {
      if (!inp || initializers.has(inp)) continue;
      const srcId = outputProducer.get(inp);
      if (srcId && srcId !== targetId) {
        const key = `${srcId}->${targetId}`;
        if (!seenEdge.has(key)) {
          seenEdge.add(key);
          const vi = valueInfos.get(inp);
          edges.push({
            id: `oe-${edges.length}`,
            source: srcId,
            target: targetId,
            label: vi?.dims.length ? `${vi.dims.join('×')}` : '',
          });
        }
      }
    }
  });

  // Add Netron Output sink nodes when all producers are visible
  graphOutputs.forEach((go, goIdx) => {
    const srcId = outputProducer.get(go.name);
    if (!srcId) return;
    const outId = `onnx-output-${goIdx}`;
    const goShape = go.dims.length > 0 ? go.dims.join('×') : '';
    layers.push({
      id: outId,
      stage: 'Outputs',
      treeLabel: `${go.name || `output${goIdx}`} (${goShape || 'tensor'})`,
      name: go.name || `output${goIdx}`,
      opType: go.name || `output${goIdx}`,
      colorClass: 'slate',
      subtitle: goShape || 'Graph Output',
      kernel: 'N/A',
      stride: 'N/A',
      padding: 'N/A',
      inputShape: goShape ? `(${go.dims.join(', ')})` : '(dynamic)',
      outputShape: goShape ? `(${go.dims.join(', ')})` : '(dynamic)',
      weightsDesc: '0 MB (Output Tensor)',
      bias: false,
      groups: 1,
      dilation: '[1, 1]',
      latencyMs: null,
      smOccupancy: null,
      netronAttrs: [],
      position: { x: 160 + goIdx * 180, y: 120 + visibleNodes.length * 80 },
    });
    edges.push({
      id: `oe-${edges.length}`,
      source: srcId,
      target: outId,
      label: goShape,
    });
  });

  return {
    inputShape: inputShapeStr,
    totalLayers,
    fusibleLayers,
    layers,
    edges,
  };
}
