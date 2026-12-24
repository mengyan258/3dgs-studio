export const PREVIEW_MAGIC = "BRSP";
export const PREVIEW_PROTOCOL_VERSION = 1;
export const PREVIEW_HEADER_BYTES = 160;

export const FLAG_HAS_UP_AXIS = 1 << 0;
export const FLAG_RENDER_MODE_MIP = 1 << 1;
export const FLAG_MIN_SCALE_BAKED = 1 << 2;
export const FLAG_SH_INTERLEAVED_RGB = 1 << 3;
export const FLAG_SCALE_IS_LOG = 1 << 4;
export const FLAG_OPACITY_IS_RAW = 1 << 5;
export const FLAG_QUAT_IS_XYZW = 1 << 6;

export interface PreviewFrameHeader {
  version: number;
  flags: number;
  coordSystem: number;
  snapshotSeq: bigint;
  iter: number;
  pointCount: number;
  totalSplats: number;
  shDegree: number;
  sceneScale: number;
  upAxis: [number, number, number] | null;
  sessionId: string;
}

export interface DecodedPreviewFrame {
  header: PreviewFrameHeader;
  positions: Float32Array;
  rotationsXyzw: Float32Array;
  logScales: Float32Array;
  rawOpacities: Float32Array;
  shCoeffs: Float32Array;
  shStride: number;
}

function shCoeffsForDegree(shDegree: number): number {
  return (shDegree + 1) * (shDegree + 1);
}

function readFiniteF32Section(
  view: DataView,
  buffer: ArrayBuffer,
  offset: number,
  byteLen: number
): Float32Array {
  const count = byteLen / 4;
  const out = new Float32Array(count);
  const src = new Float32Array(buffer, offset, count);
  for (let i = 0; i < count; i++) {
    const v = src[i];
    if (!Number.isFinite(v)) {
      throw new Error(`Preview payload contains non-finite value at float index ${i}`);
    }
    out[i] = v;
  }
  void view;
  return out;
}

/**
 * Decode and strictly validate a binary v1 native preview frame.
 * Throws an Error if the frame is truncated, malformed, has non-finite values,
 * or does not match `expectedSessionId`.
 */
export function decodePreviewFrame(
  buffer: ArrayBuffer,
  expectedSessionId?: string
): DecodedPreviewFrame {
  if (buffer.byteLength < PREVIEW_HEADER_BYTES) {
    throw new Error(
      `Preview frame too short: ${buffer.byteLength} < ${PREVIEW_HEADER_BYTES}`
    );
  }

  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== PREVIEW_MAGIC) {
    throw new Error(`Invalid preview frame magic: ${magic}`);
  }

  const view = new DataView(buffer);
  const version = view.getUint16(4, true);
  if (version !== PREVIEW_PROTOCOL_VERSION) {
    throw new Error(`Unsupported preview protocol version: ${version}`);
  }

  const flags = view.getUint16(6, true);
  const headerSize = view.getUint32(8, true);
  if (headerSize !== PREVIEW_HEADER_BYTES) {
    throw new Error(`Invalid preview header size: ${headerSize}`);
  }

  const coordSystem = view.getUint32(12, true);
  const snapshotSeq = view.getBigUint64(16, true);
  const iter = view.getUint32(24, true);
  const pointCount = view.getUint32(28, true);
  const totalSplats = view.getUint32(32, true);
  const shDegree = view.getUint32(36, true);
  if (shDegree > 3) {
    throw new Error(`Invalid SH degree in preview header: ${shDegree}`);
  }

  const sceneScale = view.getFloat32(40, true);
  if (!Number.isFinite(sceneScale)) {
    throw new Error("Non-finite sceneScale in preview header");
  }

  let upAxis: [number, number, number] | null = null;
  if ((flags & FLAG_HAS_UP_AXIS) !== 0) {
    const ux = view.getFloat32(44, true);
    const uy = view.getFloat32(48, true);
    const uz = view.getFloat32(52, true);
    if (!Number.isFinite(ux) || !Number.isFinite(uy) || !Number.isFinite(uz)) {
      throw new Error("Non-finite upAxis in preview header");
    }
    upAxis = [ux, uy, uz];
  }

  const sidLen = Math.min(bytes[112], 48);
  const sessionId = new TextDecoder("utf-8", { fatal: true }).decode(
    bytes.subarray(64, 64 + sidLen)
  );
  if (expectedSessionId && sessionId !== expectedSessionId) {
    throw new Error(
      `Preview session mismatch: expected ${expectedSessionId}, got ${sessionId}`
    );
  }

  if (
    (flags & FLAG_SH_INTERLEAVED_RGB) === 0 ||
    (flags & FLAG_SCALE_IS_LOG) === 0 ||
    (flags & FLAG_OPACITY_IS_RAW) === 0 ||
    (flags & FLAG_QUAT_IS_XYZW) === 0
  ) {
    throw new Error(`Unsupported preview field layout flags: 0x${flags.toString(16)}`);
  }

  const shStride = 3 * shCoeffsForDegree(shDegree);
  const expectedByteLens = [
    pointCount * 3 * 4,
    pointCount * 4 * 4,
    pointCount * 3 * 4,
    pointCount * 4,
    pointCount * shStride * 4,
  ];

  const sections: Array<{ offset: number; byteLen: number }> = [];
  for (let i = 0; i < 5; i++) {
    const base = 120 + i * 8;
    const offset = view.getUint32(base, true);
    const byteLen = view.getUint32(base + 4, true);
    const expLen = expectedByteLens[i];
    if (byteLen !== expLen) {
      throw new Error(
        `Preview section ${i} length mismatch: got ${byteLen}, expected ${expLen}`
      );
    }
    if (offset < headerSize || offset % 4 !== 0 || offset + byteLen > buffer.byteLength) {
      throw new Error(
        `Preview section ${i} out of bounds or unaligned (${offset} + ${byteLen} > ${buffer.byteLength})`
      );
    }
    sections.push({ offset, byteLen });
  }

  const positions = readFiniteF32Section(
    view,
    buffer,
    sections[0].offset,
    sections[0].byteLen
  );
  const rotationsXyzw = readFiniteF32Section(
    view,
    buffer,
    sections[1].offset,
    sections[1].byteLen
  );
  const logScales = readFiniteF32Section(
    view,
    buffer,
    sections[2].offset,
    sections[2].byteLen
  );
  const rawOpacities = readFiniteF32Section(
    view,
    buffer,
    sections[3].offset,
    sections[3].byteLen
  );
  const shCoeffs = readFiniteF32Section(
    view,
    buffer,
    sections[4].offset,
    sections[4].byteLen
  );

  return {
    header: {
      version,
      flags,
      coordSystem,
      snapshotSeq,
      iter,
      pointCount,
      totalSplats,
      shDegree,
      sceneScale,
      upAxis,
      sessionId,
    },
    positions,
    rotationsXyzw,
    logScales,
    rawOpacities,
    shCoeffs,
    shStride,
  };
}
