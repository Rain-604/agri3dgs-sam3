import * as THREE from 'three';

/**
 * Shared GLSL colormaps (0 = Turbo, 1 = Viridis, 2 = Inferno, 3 = Grayscale)
 * and matching JavaScript CSS gradient generator for the HUD colorbar.
 */
export const COLORMAP_GLSL = /* glsl */ `
  vec3 turboColor(float t) {
    float x = 0.12 + 0.8 * clamp(t, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(
      dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
      dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
      dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973))
    ), 0.0, 1.0);
  }

  vec3 viridisColor(float t) {
    float x = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.2777, 0.0054, 0.3341);
    vec3 c1 = vec3(0.1051, 1.4046, 1.3846);
    vec3 c2 = vec3(-0.3309, 0.2148, 0.0951);
    vec3 c3 = vec3(-4.6342, -5.7991, -19.3324);
    vec3 c4 = vec3(6.2283, 14.1799, 56.6906);
    vec3 c5 = vec3(4.7764, -13.7451, -65.3530);
    vec3 c6 = vec3(-5.4355, 4.6459, 26.3124);
    return clamp(c0 + x*(c1 + x*(c2 + x*(c3 + x*(c4 + x*(c5 + x*c6))))), 0.0, 1.0);
  }

  vec3 infernoColor(float t) {
    float x = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.0002, 0.0016, -0.0194);
    vec3 c1 = vec3(0.1065, 0.5640, 3.9327);
    vec3 c2 = vec3(11.6025, -3.9729, -15.9424);
    vec3 c3 = vec3(-41.7040, 17.4364, 44.3541);
    vec3 c4 = vec3(77.1629, -33.4024, -81.8073);
    vec3 c5 = vec3(-71.3194, 32.6261, 73.2095);
    vec3 c6 = vec3(25.1311, -12.2427, -23.0703);
    return clamp(c0 + x*(c1 + x*(c2 + x*(c3 + x*(c4 + x*(c5 + x*c6))))), 0.0, 1.0);
  }

  vec3 applyColormap(float t, int cmap) {
    if (cmap == 1) return viridisColor(t);
    if (cmap == 2) return infernoColor(t);
    if (cmap == 3) return vec3(clamp(t, 0.0, 1.0));
    return turboColor(t);
  }
`;

function evalPoly(coeffs, x) {
  let acc = 0;
  let xp = 1;
  for (let i = 0; i < coeffs.length; i++) {
    acc += coeffs[i] * xp;
    xp *= x;
  }
  return Math.round(255 * Math.min(1, Math.max(0, acc)));
}

const COLORMAP_COEFFS = {
  0: {
    scale: (s) => 0.12 + 0.8 * s,
    r: [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
    g: [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
    b: [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973],
  },
  1: {
    scale: (s) => s,
    r: [0.2777, 0.1051, -0.3309, -4.6342, 6.2283, 4.7764, -5.4355],
    g: [0.0054, 1.4046, 0.2148, -5.7991, 14.1799, -13.7451, 4.6459],
    b: [0.3341, 1.3846, 0.0951, -19.3324, 56.6906, -65.3530, 26.3124],
  },
  2: {
    scale: (s) => s,
    r: [0.0002, 0.1065, 11.6025, -41.7040, 77.1629, -71.3194, 25.1311],
    g: [0.0016, 0.5640, -3.9729, 17.4364, -33.4024, 32.6261, -12.2427],
    b: [-0.0194, 3.9327, -15.9424, 44.3541, -81.8073, 73.2095, -23.0703],
  },
};

export function buildColorbarGradient(cmapIndex = 0) {
  if (cmapIndex === 3) {
    return 'linear-gradient(to right, rgb(12,12,12), rgb(245,245,245))';
  }
  const spec = COLORMAP_COEFFS[cmapIndex] || COLORMAP_COEFFS[0];
  const stops = [];
  for (let s = 0; s <= 12; s++) {
    const x = spec.scale(s / 12);
    stops.push(`rgb(${evalPoly(spec.r, x)},${evalPoly(spec.g, x)},${evalPoly(spec.b, x)})`);
  }
  return `linear-gradient(to right, ${stops.join(', ')})`;
}

/**
 * Instanced 3DGS expected depth & confidence WBOIT accumulation material.
 * Uses bounded front-biased depth weighting so near surfaces dominate over occluded background splats.
 */
export function createSplatAccumMaterial(viewportW, viewportH, minConfidence, nearDepth, depthSpan) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uViewport: { value: new THREE.Vector2(viewportW, viewportH) },
      uMinConf: { value: minConfidence },
      uNearDepth: { value: nearDepth },
      uDepthSpan: { value: depthSpan },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aCenter;
      attribute vec3 aScale;
      attribute vec4 aQuat;
      attribute vec2 aAlphaConf;

      uniform vec2 uViewport;
      uniform float uMinConf;

      varying vec3 vConic;
      varying vec2 vPixelOffset;
      varying float vEffAlpha;
      varying float vDepthZ;
      varying float vConfidence;

      void main() {
        float alpha = aAlphaConf.x;
        float sigma = aAlphaConf.y;

        if (sigma <= uMinConf || alpha < 0.005) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          return;
        }

        vec4 viewPos = modelViewMatrix * vec4(aCenter, 1.0);
        float depthZ = -viewPos.z;
        if (depthZ <= 0.05) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          return;
        }

        vec4 clipPos = projectionMatrix * viewPos;
        vec3 ndc = clipPos.xyz / clipPos.w;
        if (abs(ndc.x) > 1.3 || abs(ndc.y) > 1.3) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          return;
        }

        // Build 3D covariance Sigma = R * S * S^T * R^T
        float w = aQuat.x, x = aQuat.y, y = aQuat.z, z = aQuat.w;
        mat3 R = mat3(
          1.0 - 2.0*(y*y + z*z), 2.0*(x*y + w*z),       2.0*(x*z - w*y),
          2.0*(x*y - w*z),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z + w*x),
          2.0*(x*z + w*y),       2.0*(y*z - w*x),       1.0 - 2.0*(x*x + y*y)
        );
        mat3 M = mat3(R[0] * aScale.x, R[1] * aScale.y, R[2] * aScale.z);
        mat3 Sigma = M * transpose(M);

        // Project 3D covariance to 2D screen space via perspective Jacobian J
        float fx = projectionMatrix[0][0] * uViewport.x * 0.5;
        float fy = projectionMatrix[1][1] * uViewport.y * 0.5;
        float invZ = 1.0 / depthZ;
        float invZ2 = invZ * invZ;

        mat3 J = mat3(
          fx * invZ, 0.0,       0.0,
          0.0,       fy * invZ, 0.0,
          fx * viewPos.x * invZ2, fy * viewPos.y * invZ2, 0.0
        );
        mat3 W = mat3(modelViewMatrix);
        mat3 T = J * W;
        mat3 cov2d = T * Sigma * transpose(T);

        float a = cov2d[0][0] + 0.3;
        float b = cov2d[0][1];
        float c = cov2d[1][1] + 0.3;

        float mid = 0.5 * (a + c);
        float rad = sqrt(max(0.1, mid * mid - (a * c - b * b)));
        float lambda1 = mid + rad;
        float lambda2 = max(0.1, mid - rad);

        vec2 eig1 = (abs(b) > 1e-6) ? normalize(vec2(lambda1 - c, b)) : ((a >= c) ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
        vec2 eig2 = vec2(-eig1.y, eig1.x);

        vec2 pixelOffset = position.x * min(3.0 * sqrt(lambda1), 512.0) * eig1
                         + position.y * min(3.0 * sqrt(lambda2), 512.0) * eig2;

        float det = max(1e-6, a * c - b * b);
        vConic = vec3(c / det, -b / det, a / det);
        vPixelOffset = pixelOffset;
        vEffAlpha = alpha * sigma;
        vDepthZ = depthZ;
        vConfidence = sigma;

        vec2 ndcOffset = pixelOffset / (uViewport * 0.5);
        gl_Position = vec4(clipPos.xy + ndcOffset * clipPos.w, clipPos.z, clipPos.w);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uNearDepth;
      uniform float uDepthSpan;

      varying vec3 vConic;
      varying vec2 vPixelOffset;
      varying float vEffAlpha;
      varying float vDepthZ;
      varying float vConfidence;

      void main() {
        float power = -0.5 * (
          vConic.x * vPixelOffset.x * vPixelOffset.x +
          2.0 * vConic.y * vPixelOffset.x * vPixelOffset.y +
          vConic.z * vPixelOffset.y * vPixelOffset.y
        );
        if (power > 0.0) discard;

        float rawW = vEffAlpha * exp(power);
        if (rawW < 1.0 / 255.0) discard;

        // Front-biased WBOIT weight so foreground surfaces dominate over occluded background splats
        float zNorm = max(0.0, (vDepthZ - uNearDepth) / max(uDepthSpan, 0.1));
        float frontBias = 1.0 / (1.0 + 4.0 * zNorm * zNorm);
        float w = rawW * frontBias;

        gl_FragColor = vec4(w * vDepthZ, w * vConfidence, w, 1.0);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

/**
 * Circular anti-aliased sparse Gaussian centre dots coloured by depth or confidence.
 */
export function createPointsMaterial(minConfidence, pointSizePx, nearDepth, depthSpan) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMode: { value: 0 },
      uColormap: { value: 0 },
      uMinConf: { value: minConfidence },
      uKeep: { value: 1.0 },
      uPointSize: { value: pointSizePx },
      uNearDepth: { value: nearDepth },
      uDepthSpan: { value: depthSpan },
    },
    vertexShader: /* glsl */ `
      attribute vec2 aAlphaConf;
      attribute float aRank;

      uniform int uMode;
      uniform float uMinConf;
      uniform float uKeep;
      uniform float uPointSize;
      uniform float uNearDepth;
      uniform float uDepthSpan;

      varying float vT;

      void main() {
        vec4 viewPos = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * viewPos;
        gl_PointSize = uPointSize;
        vT = (uMode == 0)
          ? (-viewPos.z - uNearDepth) / max(uDepthSpan, 0.0001)
          : aAlphaConf.y;

        if (aAlphaConf.y <= uMinConf || aAlphaConf.x < 0.1 || aRank >= uKeep || -viewPos.z <= 0.05) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        }
      }
    `,
    fragmentShader: /* glsl */ `
      uniform int uColormap;
      varying float vT;
      ${COLORMAP_GLSL}

      void main() {
        vec2 p = gl_PointCoord - vec2(0.5);
        float r2 = dot(p, p);
        if (r2 > 0.25) discard;
        float edge = 1.0 - smoothstep(0.16, 0.25, r2);
        gl_FragColor = vec4(applyColormap(vT, uColormap), edge);
      }
    `,
    transparent: true,
    depthTest: true,
    depthWrite: true,
  });
}

/**
 * Fullscreen post-processing pass turning accumulated WBOIT depth/confidence into a heatmap.
 */
export function createPostMaterial(accumTexture, nearDepth, depthSpan) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uAccumTex: { value: accumTexture },
      uChannel: { value: 0 },
      uColormap: { value: 0 },
      uNearDepth: { value: nearDepth },
      uDepthSpan: { value: depthSpan },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uAccumTex;
      uniform int uChannel;
      uniform int uColormap;
      uniform float uNearDepth;
      uniform float uDepthSpan;
      varying vec2 vUv;

      ${COLORMAP_GLSL}

      void main() {
        vec4 accum = texture2D(uAccumTex, vUv);
        float weight = accum.b;
        if (weight < 0.015) {
          gl_FragColor = vec4(0.051, 0.059, 0.071, 1.0);
          return;
        }

        float normVal;
        if (uChannel == 0) {
          float depthZ = accum.r / weight;
          normVal = clamp((depthZ - uNearDepth) / max(uDepthSpan, 0.0001), 0.0, 1.0);
        } else {
          normVal = clamp(accum.g / weight, 0.0, 1.0);
        }

        vec3 col = applyColormap(normVal, uColormap) * smoothstep(0.015, 0.20, weight);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
    depthTest: false,
    depthWrite: false,
  });
}
