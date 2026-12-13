import dagre from '@dagrejs/dagre';
import type { ModelEdge, ModelLayerNode } from '../types/studio';

export interface NetronNodeDimensions {
  width: number;
  height: number;
}

export interface NetronLayoutResult {
  positions: Map<string, { x: number; y: number }>;
  dimensions: Map<string, NetronNodeDimensions>;
}

/**
 * Formats "(1, 3, 640, 640)" or "[1, 3, 640, 640]" into Netron-style "1×3×640×640".
 */
export function formatTensorDims(raw?: string): string {
  if (!raw) return '';
  const cleaned = raw.trim().replace(/^[\[(]|[\])]$/g, '');
  if (!cleaned || cleaned === 'dynamic' || cleaned === 'checkpoint') return '';
  return cleaned
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .join('×');
}

/**
 * Extracts compact Netron attribute lines (e.g., W <96×192×1×1>, B <96>)
 * while keeping pure ops (Sigmoid, Relu, Concat, Split, Transpose) single-block compact.
 */
export function getNetronAttrLines(layer: ModelLayerNode, showCompact: boolean): string[] {
  if (showCompact) return [];
  if (layer.netronAttrs && layer.netronAttrs.length > 0) {
    return layer.netronAttrs.slice(0, 4);
  }
  const lines: string[] = [];
  if (layer.weightsDesc && !layer.weightsDesc.startsWith('0 MB')) {
    const match = layer.weightsDesc.match(/\[([^\]]+)\]/);
    if (match?.[1]) {
      lines.push(`W ⟨${formatTensorDims(match[1])}⟩`);
    }
  }
  if (layer.bias) {
    lines.push('B ⟨bias⟩');
  }
  if (lines.length === 0 && layer.kernel && layer.kernel !== 'N/A' && layer.kernel !== 'Checkpoint') {
    lines.push(`kernel ${formatTensorDims(layer.kernel)}`);
  }
  return lines;
}

export function measureNetronNode(
  layer: ModelLayerNode,
  compact: boolean,
): NetronNodeDimensions {
  const attrs = getNetronAttrLines(layer, compact);
  const titleLen = Math.max(layer.opType.length, 4);
  const maxAttrLen = attrs.reduce((m, line) => Math.max(m, line.length), 0);
  const longestText = Math.max(titleLen, maxAttrLen);

  // Compact Netron pill widths: e.g. "Relu" (~76px), "Conv" + W shape (~135-190px)
  const width = Math.min(220, Math.max(78, longestText * 7.4 + 26));
  const headerHeight = 28;
  const attrHeight = attrs.length > 0 ? attrs.length * 16 + 10 : 0;
  return {
    width: Math.round(width),
    height: headerHeight + attrHeight,
  };
}

/**
 * Computes a collision-free Sugiyama hierarchical DAG layout via @dagrejs/dagre
 * replicating Netron's branching, parallel columns, and fan-in convergence.
 */
export function computeNetronDagLayout(
  layers: ModelLayerNode[],
  edges: ModelEdge[],
  compact = false,
): NetronLayoutResult {
  const g = new dagre.graphlib.Graph({ multigraph: false, compound: false });
  g.setGraph({
    rankdir: 'TB',
    align: undefined,
    nodesep: compact ? 24 : 38,
    ranksep: compact ? 28 : 44,
    edgesep: 18,
    marginx: 32,
    marginy: 32,
    ranker: 'network-simplex',
  });
  g.setDefaultEdgeLabel(() => ({}));

  const dimensions = new Map<string, NetronNodeDimensions>();
  const validIds = new Set<string>();

  for (const layer of layers) {
    const dim = measureNetronNode(layer, compact);
    dimensions.set(layer.id, dim);
    validIds.add(layer.id);
    g.setNode(layer.id, { width: dim.width, height: dim.height });
  }

  for (const edge of edges) {
    if (validIds.has(edge.source) && validIds.has(edge.target) && edge.source !== edge.target) {
      g.setEdge(edge.source, edge.target);
    }
  }

  dagre.layout(g);

  const positions = new Map<string, { x: number; y: number }>();
  for (const layer of layers) {
    const nodeWithPos = g.node(layer.id);
    const dim = dimensions.get(layer.id)!;
    if (nodeWithPos && Number.isFinite(nodeWithPos.x) && Number.isFinite(nodeWithPos.y)) {
      positions.set(layer.id, {
        x: Math.round(nodeWithPos.x - dim.width / 2),
        y: Math.round(nodeWithPos.y - dim.height / 2),
      });
    } else {
      positions.set(layer.id, { x: layer.position.x, y: layer.position.y });
    }
  }

  return { positions, dimensions };
}
