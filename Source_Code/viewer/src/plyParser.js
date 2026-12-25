/**
 * Binary 3DGS .ply parser, VS-Splat confidence estimator, and filtered/pruned PLY builder.
 */

const HEADER_MARKER = [101, 110, 100, 95, 104, 101, 97, 100, 101, 114]; // "end_header"

const TYPE_INFO = {
  float:   { size: 4, read: (dv, o) => dv.getFloat32(o, true), write: (dv, o, v) => dv.setFloat32(o, v, true) },
  float32: { size: 4, read: (dv, o) => dv.getFloat32(o, true), write: (dv, o, v) => dv.setFloat32(o, v, true) },
  double:  { size: 8, read: (dv, o) => dv.getFloat64(o, true), write: (dv, o, v) => dv.setFloat64(o, v, true) },
  float64: { size: 8, read: (dv, o) => dv.getFloat64(o, true), write: (dv, o, v) => dv.setFloat64(o, v, true) },
  char:    { size: 1, read: (dv, o) => dv.getInt8(o),          write: (dv, o, v) => dv.setInt8(o, v) },
  int8:    { size: 1, read: (dv, o) => dv.getInt8(o),          write: (dv, o, v) => dv.setInt8(o, v) },
  uchar:   { size: 1, read: (dv, o) => dv.getUint8(o),         write: (dv, o, v) => dv.setUint8(o, v) },
  uint8:   { size: 1, read: (dv, o) => dv.getUint8(o),         write: (dv, o, v) => dv.setUint8(o, v) },
  short:   { size: 2, read: (dv, o) => dv.getInt16(o, true),   write: (dv, o, v) => dv.setInt16(o, v, true) },
  int16:   { size: 2, read: (dv, o) => dv.getInt16(o, true),   write: (dv, o, v) => dv.setInt16(o, v, true) },
  ushort:  { size: 2, read: (dv, o) => dv.getUint16(o, true),  write: (dv, o, v) => dv.setUint16(o, v, true) },
  uint16:  { size: 2, read: (dv, o) => dv.getUint16(o, true),  write: (dv, o, v) => dv.setUint16(o, v, true) },
  int:     { size: 4, read: (dv, o) => dv.getInt32(o, true),   write: (dv, o, v) => dv.setInt32(o, v, true) },
  int32:   { size: 4, read: (dv, o) => dv.getInt32(o, true),   write: (dv, o, v) => dv.setInt32(o, v, true) },
  uint:    { size: 4, read: (dv, o) => dv.getUint32(o, true),  write: (dv, o, v) => dv.setUint32(o, v, true) },
  uint32:  { size: 4, read: (dv, o) => dv.getUint32(o, true),  write: (dv, o, v) => dv.setUint32(o, v, true) },
};

function findHeaderEnd(bytes) {
  const limit = Math.min(bytes.length, 65536);
  for (let i = 0; i <= limit - HEADER_MARKER.length; i++) {
    let match = true;
    for (let j = 0; j < HEADER_MARKER.length; j++) {
      if (bytes[i + j] !== HEADER_MARKER[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      let end = i + HEADER_MARKER.length;
      if (bytes[end] === 13) end++;
      if (bytes[end] === 10) end++;
      return end;
    }
  }
  return -1;
}

function clampFinite(v, fallback) {
  return Number.isFinite(v) ? v : fallback;
}

/**
 * Parse a binary little-endian 3DGS .ply ArrayBuffer.
 * Returns null if the buffer is not a compatible binary 3DGS .ply (allowing fallback loaders).
 */
export function parsePlyBuffer(buffer) {
  const bytes = new Uint8Array(buffer);
  const headerEnd = findHeaderEnd(bytes);
  if (headerEnd < 0) return null;

  const headerText = new TextDecoder().decode(bytes.subarray(0, headerEnd));
  const lines = headerText.split(/\r?\n/);

  let isBinary = false;
  let vertexCount = 0;
  let inVertex = false;
  let stride = 0;
  const props = {};

  for (const line of lines) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'format') {
      isBinary = parts[1] === 'binary_little_endian';
    } else if (parts[0] === 'element') {
      inVertex = parts[1] === 'vertex';
      if (inVertex) vertexCount = parseInt(parts[2], 10);
    } else if (parts[0] === 'property' && inVertex && parts[1] !== 'list') {
      const info = TYPE_INFO[parts[1]];
      if (!info) return null;
      props[parts[2]] = { offset: stride, ...info };
      stride += info.size;
    }
  }

  if (!isBinary || !Number.isFinite(vertexCount) || vertexCount <= 0 || !props.x || !props.y || !props.z || !props.opacity) {
    return null;
  }

  if (headerEnd + vertexCount * stride > buffer.byteLength) {
    return null;
  }

  const dv = new DataView(buffer, headerEnd);
  const positions = new Float32Array(vertexCount * 3);
  const scales = new Float32Array(vertexCount * 3);
  const quats = new Float32Array(vertexCount * 4);
  const alphaConf = new Float32Array(vertexCount * 2);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const confProp = props.confidence || props.sigma || null;
  let scaleSum = 0;
  let validScaleCount = 0;

  for (let i = 0; i < vertexCount; i++) {
    const base = i * stride;
    const x = clampFinite(props.x.read(dv, base + props.x.offset), 0);
    const y = clampFinite(props.y.read(dv, base + props.y.offset), 0);
    const z = clampFinite(props.z.read(dv, base + props.z.offset), 0);

    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;

    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;

    const rawOp = clampFinite(props.opacity.read(dv, base + props.opacity.offset), -20);
    const alpha = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, rawOp))));

    const sx = props.scale_0 ? Math.exp(Math.max(-15, Math.min(10, clampFinite(props.scale_0.read(dv, base + props.scale_0.offset), -4.6)))) : 0.01;
    const sy = props.scale_1 ? Math.exp(Math.max(-15, Math.min(10, clampFinite(props.scale_1.read(dv, base + props.scale_1.offset), -4.6)))) : 0.01;
    const sz = props.scale_2 ? Math.exp(Math.max(-15, Math.min(10, clampFinite(props.scale_2.read(dv, base + props.scale_2.offset), -4.6)))) : 0.01;
    scales[i * 3] = sx;
    scales[i * 3 + 1] = sy;
    scales[i * 3 + 2] = sz;
    scaleSum += (sx + sy + sz) / 3.0;
    validScaleCount++;

    const qw = props.rot_0 ? clampFinite(props.rot_0.read(dv, base + props.rot_0.offset), 1) : 1;
    const qx = props.rot_1 ? clampFinite(props.rot_1.read(dv, base + props.rot_1.offset), 0) : 0;
    const qy = props.rot_2 ? clampFinite(props.rot_2.read(dv, base + props.rot_2.offset), 0) : 0;
    const qz = props.rot_3 ? clampFinite(props.rot_3.read(dv, base + props.rot_3.offset), 0) : 0;
    const qLen = Math.hypot(qw, qx, qy, qz) || 1;
    quats[i * 4] = qw / qLen;
    quats[i * 4 + 1] = qx / qLen;
    quats[i * 4 + 2] = qy / qLen;
    quats[i * 4 + 3] = qz / qLen;

    alphaConf[i * 2] = alpha;
    alphaConf[i * 2 + 1] = confProp
      ? Math.min(1, Math.max(0, clampFinite(confProp.read(dv, base + confProp.offset), alpha)))
      : alpha;
  }

  // Estimate VS-Splat object-membership confidence via a 48^3 voxel occupancy grid + scale compactness penalty
  if (!confProp) {
    const G = 48;
    const voxelOpacity = new Float32Array(G * G * G);
    const spanX = Math.max(maxX - minX, 1e-4);
    const spanY = Math.max(maxY - minY, 1e-4);
    const spanZ = Math.max(maxZ - minZ, 1e-4);
    const meanScale = Math.max(scaleSum / Math.max(validScaleCount, 1), 1e-5);

    for (let i = 0; i < vertexCount; i++) {
      const gx = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3] - minX) / spanX) * G)));
      const gy = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3 + 1] - minY) / spanY) * G)));
      const gz = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3 + 2] - minZ) / spanZ) * G)));
      voxelOpacity[gx * G * G + gy * G + gz] += alphaConf[i * 2];
    }

    for (let i = 0; i < vertexCount; i++) {
      const gx = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3] - minX) / spanX) * G)));
      const gy = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3 + 1] - minY) / spanY) * G)));
      const gz = Math.min(G - 1, Math.max(0, Math.floor(((positions[i * 3 + 2] - minZ) / spanZ) * G)));

      const alpha = alphaConf[i * 2];
      const voxSupport = Math.min(1.0, voxelOpacity[gx * G * G + gy * G + gz] / 2.5);
      const avgS = (scales[i * 3] + scales[i * 3 + 1] + scales[i * 3 + 2]) / 3.0;
      const floaterPenalty = Math.exp(-Math.max(0, avgS / meanScale - 2.5) * 0.45);

      const logit = 3.2 * (0.45 * alpha + 0.55 * voxSupport) * floaterPenalty - 1.1;
      alphaConf[i * 2 + 1] = 1.0 / (1.0 + Math.exp(-logit));
    }
  }

  return {
    buffer,
    headerText,
    headerEnd,
    stride,
    props,
    vertexCount,
    positions,
    scales,
    quats,
    alphaConf,
    hasExplicitConf: Boolean(confProp),
  };
}

/**
 * Build a same-size filtered .ply buffer applying VS-Splat Eq. (5) & (6) for fast SparkMesh preview:
 * o_tilde = sigma * o when sigma > minConf, else suppressed (logit -20.0).
 */
export function buildFilteredPlyBytes(parsed, minConf) {
  const cloned = parsed.buffer.slice(0);
  const dv = new DataView(cloned, parsed.headerEnd);
  const { stride, props, vertexCount, alphaConf } = parsed;

  let selected = 0;
  for (let i = 0; i < vertexCount; i++) {
    const base = i * stride;
    const alpha = alphaConf[i * 2];
    const sigma = alphaConf[i * 2 + 1];

    if (sigma > minConf) {
      selected++;
      const modAlpha = Math.min(0.9999, Math.max(1e-5, alpha * sigma));
      props.opacity.write(dv, base + props.opacity.offset, Math.log(modAlpha / (1.0 - modAlpha)));
    } else {
      props.opacity.write(dv, base + props.opacity.offset, -20.0);
    }
  }

  return { bytes: new Uint8Array(cloned), selected };
}

/**
 * Build a physically pruned binary .ply containing ONLY vertices with sigma > minConf,
 * updating the ASCII header vertex count and compacting the binary vertex table.
 */
export function buildPrunedPlyBytes(parsed, minConf) {
  const { buffer, headerText, headerEnd, stride, props, vertexCount, alphaConf } = parsed;

  let selected = 0;
  for (let i = 0; i < vertexCount; i++) {
    if (alphaConf[i * 2 + 1] > minConf) selected++;
  }

  const newHeaderText = headerText.replace(/^(element\s+vertex\s+)\d+/m, `$1${selected}`);
  const headerBytes = new TextEncoder().encode(newHeaderText);
  const out = new Uint8Array(headerBytes.length + selected * stride);
  out.set(headerBytes, 0);

  const srcBytes = new Uint8Array(buffer, headerEnd, vertexCount * stride);
  const outDv = new DataView(out.buffer, headerBytes.length);

  let writeIdx = 0;
  for (let i = 0; i < vertexCount; i++) {
    const sigma = alphaConf[i * 2 + 1];
    if (sigma <= minConf) continue;

    const srcStart = i * stride;
    const dstOffset = writeIdx * stride;
    out.set(srcBytes.subarray(srcStart, srcStart + stride), headerBytes.length + dstOffset);

    const alpha = alphaConf[i * 2];
    const modAlpha = Math.min(0.9999, Math.max(1e-5, alpha * sigma));
    props.opacity.write(outDv, dstOffset + props.opacity.offset, Math.log(modAlpha / (1.0 - modAlpha)));
    writeIdx++;
  }

  return { bytes: out, selected };
}
