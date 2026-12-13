import zlib from 'zlib';
import type { ModelEdge, ModelLayerNode } from '../src/types/studio.ts';

interface ZipEntry {
  name: string;
  compressedSize: number;
  uncompressedSize: number;
  method: number;
  localHeaderOffset: number;
}

function parseZipEntries(buf: Buffer): ZipEntry[] {
  // Find End of Central Directory record (0x06054b50) scanning backwards
  let eocdOffset = -1;
  const minOffset = Math.max(0, buf.length - 65557);
  for (let i = buf.length - 22; i >= minOffset; i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset === -1) {
    throw new Error('File is not a standard PyTorch ZIP archive (.pt / .pth).');
  }

  const totalEntries = buf.readUInt16LE(eocdOffset + 10);
  const cdOffset = buf.readUInt32LE(eocdOffset + 16);
  const entries: ZipEntry[] = [];
  let ptr = cdOffset;

  for (let i = 0; i < totalEntries && ptr + 46 <= buf.length; i++) {
    if (buf.readUInt32LE(ptr) !== 0x02014b50) break;
    const method = buf.readUInt16LE(ptr + 10);
    const compressedSize = buf.readUInt32LE(ptr + 20);
    const uncompressedSize = buf.readUInt32LE(ptr + 24);
    const nameLen = buf.readUInt16LE(ptr + 28);
    const extraLen = buf.readUInt16LE(ptr + 30);
    const commentLen = buf.readUInt16LE(ptr + 32);
    const localHeaderOffset = buf.readUInt32LE(ptr + 42);
    const name = buf.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');
    entries.push({ name, compressedSize, uncompressedSize, method, localHeaderOffset });
    ptr += 46 + nameLen + extraLen + commentLen;
  }
  return entries;
}

function readZipEntryData(buf: Buffer, entry: ZipEntry): Buffer | null {
  const off = entry.localHeaderOffset;
  if (off + 30 > buf.length || buf.readUInt32LE(off) !== 0x04034b50) return null;
  const nameLen = buf.readUInt16LE(off + 26);
  const extraLen = buf.readUInt16LE(off + 28);
  const dataStart = off + 30 + nameLen + extraLen;
  const compressed = buf.subarray(dataStart, dataStart + entry.compressedSize);
  if (entry.method === 0) return compressed;
  if (entry.method === 8) {
    try {
      return zlib.inflateRawSync(compressed);
    } catch {
      return null;
    }
  }
  return null;
}

function extractPrintableStringsFromPickle(pkl: Buffer): string[] {
  const out: string[] = [];
  let cur = '';
  for (let i = 0; i < pkl.length; i++) {
    const ch = pkl[i]!;
    if (ch >= 32 && ch <= 126) {
      cur += String.fromCharCode(ch);
    } else {
      if (cur.length >= 3) out.push(cur);
      cur = '';
    }
  }
  if (cur.length >= 3) out.push(cur);
  return out;
}

export function parsePyTorchBinary(
  buf: Buffer,
  filename: string,
): {
  inputShape: string;
  totalLayers: number;
  fusibleLayers: number;
  layers: ModelLayerNode[];
  edges: ModelEdge[];
} {
  const entries = parseZipEntries(buf);
  const tensorBlobs = entries.filter((e) => /\/data\/\d+$/.test(e.name));
  const codeFiles = entries.filter((e) => e.name.endsWith('.py'));
  const pklEntry = entries.find((e) => e.name.endsWith('data.pkl'));

  const totalParamBytes = tensorBlobs.reduce((sum, e) => sum + e.uncompressedSize, 0);
  const extractedKeys: string[] = [];
  const moduleHints: string[] = [];

  if (pklEntry) {
    const pklData = readZipEntryData(buf, pklEntry);
    if (pklData) {
      const strs = extractPrintableStringsFromPickle(pklData);
      for (const s of strs) {
        if (
          /\.(weight|bias|running_mean|running_var)$/.test(s) ||
          /^(Conv2d|BatchNorm2d|SiLU|ReLU|Linear|MaxPool2d|Upsample|C2f|SPPF|Detect|Bottleneck)/.test(
            s,
          )
        ) {
          if (!extractedKeys.includes(s)) extractedKeys.push(s);
        }
        if (/torch\.nn\.modules\.|ultralytics\.nn\./.test(s) && !moduleHints.includes(s)) {
          moduleHints.push(s);
        }
      }
    }
  }

  // Group extracted tensor/module keys by parent layer prefix
  const layerNames: string[] = [];
  for (const key of extractedKeys) {
    const clean = key.replace(/\.(weight|bias|running_mean|running_var)$/, '');
    if (clean && !layerNames.includes(clean)) {
      layerNames.push(clean);
    }
  }

  const layers: ModelLayerNode[] = [];
  const edges: ModelEdge[] = [];

  layers.push({
    id: 'pt-archive-header',
    stage: 'Checkpoint Header',
    treeLabel: `${filename} (${tensorBlobs.length} tensors)`,
    name: filename,
    opType: codeFiles.length > 0 ? 'TorchScriptModule' : 'PyTorchCheckpoint',
    colorClass: 'slate',
    subtitle: `${tensorBlobs.length} tensor storages • ${(totalParamBytes / (1024 * 1024)).toFixed(2)} MB`,
    kernel: 'N/A',
    stride: 'N/A',
    padding: 'N/A',
    inputShape: '(dynamic)',
    outputShape: '(dynamic)',
    weightsDesc: `${(totalParamBytes / (1024 * 1024)).toFixed(2)} MB across ${tensorBlobs.length} buffers`,
    bias: extractedKeys.some((k) => k.endsWith('.bias')),
    groups: 1,
    dilation: '[1, 1]',
    latencyMs: null,
    smOccupancy: null,
    position: { x: 150, y: 20 },
  });

  const displayItems =
    layerNames.length > 0
      ? layerNames.slice(0, 60)
      : tensorBlobs.slice(0, 40).map((b) => b.name);

  let fusible = 0;
  let prevId = 'pt-archive-header';
  const stageSize = Math.max(1, Math.ceil(displayItems.length / 3));

  displayItems.forEach((itemName, idx) => {
    const id = `pt-layer-${idx}`;
    const isConv = /conv|cv\d/i.test(itemName);
    const isBn = /bn|batchnorm|norm/i.test(itemName);
    const isAct = /silu|relu|act|gelu/i.test(itemName);
    const isLin = /linear|fc|proj|head/i.test(itemName);
    if (isConv && idx + 1 < displayItems.length && /bn|silu|relu|act/i.test(displayItems[idx + 1]!)) {
      fusible++;
    }

    const opType = isConv
      ? 'Conv2d'
      : isBn
        ? 'BatchNorm2d'
        : isAct
          ? 'Activation'
          : isLin
            ? 'Linear'
            : 'TensorStorage';

    const blob = tensorBlobs[idx];
    const mbDesc = blob
      ? `${(blob.uncompressedSize / (1024 * 1024)).toFixed(3)} MB`
      : 'StateDict Module';

    layers.push({
      id,
      stage: `Stage ${Math.min(3, Math.floor(idx / stageSize) + 1)}`,
      treeLabel: `${itemName} (${opType})`,
      name: itemName,
      opType,
      colorClass: isConv || isBn ? 'blue' : isAct ? 'emerald' : isLin ? 'indigo' : 'amber',
      subtitle: `${opType} | ${mbDesc}`,
      kernel: 'Checkpoint',
      stride: '[1, 1]',
      padding: '[0, 0]',
      inputShape: '(checkpoint)',
      outputShape: '(checkpoint)',
      weightsDesc: mbDesc,
      bias: extractedKeys.includes(`${itemName}.bias`),
      groups: 1,
      dilation: '[1, 1]',
      latencyMs: null,
      smOccupancy: null,
      tensorCoreActive: isConv || isLin,
      netronAttrs: blob ? [`buf ${(blob.uncompressedSize / 1024).toFixed(0)} KB`] : [],
      position: { x: 160, y: 120 + idx * 80 },
    });

    edges.push({
      id: `pt-e-${idx}`,
      source: prevId,
      target: id,
      label: '',
    });
    prevId = id;
  });

  return {
    inputShape: 'PyTorch (.pt) — inspect with torch on GPU host for static shapes',
    totalLayers: Math.max(layerNames.length, tensorBlobs.length),
    fusibleLayers: fusible,
    layers,
    edges,
  };
}
