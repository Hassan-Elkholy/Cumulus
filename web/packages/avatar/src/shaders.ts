/**
 * GLSL for the avatar. Written for CPU WebGL (SwiftShader) as well as GPUs:
 * no post-processing passes, no raymarching, branch-light fragment code.
 */

export const BODY_VERT = /* glsl */ `
uniform float uTime;
uniform float uWobble;
varying vec3 vObjPos;
varying vec3 vObjNormal;
varying vec3 vWorldNormal;
varying vec3 vViewDir;

// Cheap smooth 3D noise (value noise) for the living surface.
float hash(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float vnoise(vec3 p) {
  vec3 i = floor(p); vec3 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}

void main() {
  vObjPos = position;
  vObjNormal = normal;
  // Keep the face area calm: wobble mostly on the bumps and sides.
  float faceCalm = 1.0 - 0.8 * smoothstep(0.3, 0.8, normal.z) * (1.0 - smoothstep(0.2, 0.5, abs(position.y)));
  float n = vnoise(position * 2.6 + vec3(0.0, uTime * 0.35, uTime * 0.2)) - 0.5;
  vec3 displaced = position + normal * n * uWobble * 0.045 * faceCalm;
  vec4 world = modelMatrix * vec4(displaced, 1.0);
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vViewDir = normalize(cameraPosition - world.xyz);
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const BODY_FRAG = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uGlow;
uniform float uWarmth;
uniform vec3 uCoreMid;
uniform vec3 uCoreTop;
uniform vec3 uBase;
uniform vec3 uGlass;
uniform vec3 uFeature;
uniform vec3 uHalo;
uniform float uHue;
uniform vec3 uTintWarm;
uniform vec3 uTintCool;
uniform float uTintMax;
uniform float uDim;
// face
uniform vec2 uLook;
uniform vec4 uEye;    // open, smile, size, tilt
uniform float uSquint;
uniform vec4 uMouth;  // curve, open, width, skew
uniform float uBlush;
uniform vec3 uFace;   // eyeY, eyeSpacing, mouthY

varying vec3 vObjPos;
varying vec3 vObjNormal;
varying vec3 vWorldNormal;
varying vec3 vViewDir;

const float PI = 3.14159265;

// Smooth intersection: rounds the corner where two shapes meet.
float smax(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0) / k;
  return max(a, b) + h * h * k * 0.25;
}

float aaFill(float d) { float w = fwidth(d) * 0.8 + 1e-4; return 1.0 - smoothstep(-w, w, d); }
// Soft light around a feature: no post-processing, just distance falloff.
float bloom(float d, float k) { return exp(-max(d, 0.0) * k); }

float sdEllipse(vec2 p, vec2 r) {
  // Approximate ellipse SDF (good enough for small, smooth features).
  float k0 = length(p / r);
  float k1 = length(p / (r * r));
  return k0 * (k0 - 1.0) / max(k1, 1e-5);
}

float arcCurve(vec2 p, float w, float a, float th) {
  float x = clamp(p.x, -w, w);
  float y = a * (1.0 - (x * x) / (w * w)) - a * 0.45;
  return length(vec2(p.x - x, p.y - y)) - th;
}

// Signed distance to one eye. side: -1 left, +1 right.
float eye(vec2 f, float side) {
  vec2 p = f - vec2(side * uFace.y, uFace.x);
  p.x *= side;                       // mirrored: inner corner is p.x < 0
  float size = 0.115 * uEye.z;
  float open = clamp(uEye.x, 0.0, 1.2);
  vec2 r = vec2(size * 0.62, size * (0.3 + 0.85 * open));
  float dOpen = sdEllipse(p, r);
  // upper lid: tilt slants it (worried = inner corner up)
  // (sits just above the eye at rest, so it only shows when tilted; rounded corner)
  float lidTop = r.y * 1.04 - uEye.w * p.x * 0.9;
  dOpen = smax(dOpen, p.y - lidTop, 0.025);
  // lower lid squint, curved up like a smile
  dOpen = max(dOpen, -(p.y + r.y * (1.0 - uSquint * 0.75) - 0.6 * p.x * p.x / size));
  float dArc = arcCurve(p, size * 0.95, 0.075 * uEye.y, 0.017 * uEye.z);
  return mix(dArc, dOpen, smoothstep(0.1, 0.42, open));
}

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(vViewDir);
  vec3 L = normalize(vec3(-0.4, 0.8, 0.6));
  float h = clamp((vObjPos.y + 0.52) / 1.58, 0.0, 1.0);
  float ndv = clamp(dot(N, V), 0.0, 1.0);

  // A colored core inside a clear glass shell: a warm band at the bottom, a
  // wavy line where the core meets the glass of the lobes. Colors: palettes.ts.
  float wave = 0.035 * sin(vObjPos.x * 3.3 + uTime * 0.5) + 0.02 * sin(vObjPos.x * 7.1 - uTime * 0.3);
  vec3 core = mix(uBase * vec3(1.0, 0.92, 0.9), uCoreMid, smoothstep(0.03, 0.33, h + wave * 0.6));
  core = mix(core, uCoreTop, smoothstep(0.45, 0.72, h));
  core = mix(core, uHue > 0.0 ? uTintWarm : uTintCool, clamp(abs(uHue), 0.0, 1.0) * uTintMax);
  float inGlass = smoothstep(0.73, 0.8, h + wave);
  vec3 col = mix(core, uGlass, inGlass);
  // the glass shell shows at grazing angles all around
  vec3 shell = mix(uBase, uGlass, smoothstep(0.15, 0.55, h));
  col = mix(shell, col, smoothstep(0.08, 0.55, ndv));
  col = mix(col, col * vec3(1.10, 0.98, 0.86), clamp(uWarmth, 0.0, 1.0));
  col = mix(col, col * vec3(0.86, 0.95, 1.12), clamp(-uWarmth, 0.0, 1.0));

  // soft wrapped light reads as translucent volume
  float wrap = dot(N, L) * 0.5 + 0.5;
  col *= 0.84 + 0.24 * wrap;
  float fres = pow(1.0 - ndv, 2.2);
  vec3 rimCol = mix(uBase, mix(uGlass, vec3(0.55, 0.92, 1.0), 0.5), smoothstep(0.1, 0.6, h));
  col += rimCol * fres * (0.35 + uGlow * 0.9);
  vec3 H = normalize(L + V);
  col += pow(max(dot(N, H), 0.0), 90.0) * 0.35;
  col += vec3(0.85, 0.9, 1.0) * pow(max(dot(N, H), 0.0), 8.0) * 0.05;

  // face (drawn in object space so it wraps the curved front)
  float front = smoothstep(0.25, 0.5, vObjNormal.z);
  vec2 f = vObjPos.xy - vec2(uLook.x * 0.07, uLook.y * 0.055);

  float dEyes = min(eye(f, -1.0), eye(f, 1.0));

  vec2 m = f - vec2(0.0, uFace.z);
  m.y -= uMouth.w * m.x * 0.4;
  // closed: a smile stroke with round ends
  float w = 0.15 * uMouth.z;
  float xx = clamp(m.x / w, -1.0, 1.0);
  float curve = uMouth.x * 0.11;
  float yc = curve * xx * xx - curve * 0.35;
  float lineD = length(vec2(m.x - xx * w, m.y - yc)) - 0.016;
  // open: a "D" hanging from the smile line (happy), or a small "o" (no smile)
  float flatTop = clamp(uMouth.x * 1.4, 0.0, 1.0);
  float oh = 0.02 + 0.085 * uMouth.y;
  float ow = max(w * mix(0.42, 0.72, flatTop), oh * 0.85);
  float top = -curve * 0.35;
  float openD = sdEllipse(m - vec2(0.0, top - oh * 0.4 * (1.0 - flatTop)), vec2(ow, oh));
  openD = mix(openD, smax(openD, m.y - top, 0.035), flatTop);
  // One mouth that morphs from the smile stroke into the outline: never both at once.
  float isOpen = smoothstep(0.05, 0.35, uMouth.y);
  float dMouth = mix(lineD, abs(openD) - 0.016, isOpen);

  // blush
  vec2 bl = vec2(abs(f.x) - (uFace.y + 0.11), f.y - (uFace.x - 0.13));
  float blush = exp(-dot(bl / vec2(0.08, 0.042), bl / vec2(0.08, 0.042))) * uBlush * front;
  col = mix(col, vec3(1.0, 0.5, 0.72), blush * 0.6);

  // glowing features: soft cyan bloom, then the bright shapes on top
  float shine = 1.0 - 0.35 * uDim;
  float glowD = min(dEyes, dMouth);
  col += uHalo * bloom(glowD, 32.0) * 0.38 * front * shine;
  // An open mouth is line art like the rest of the face: a glowing outline, nothing inside.
  col = mix(col, uFeature * shine, aaFill(dEyes) * front);
  col = mix(col, uFeature * shine, aaFill(dMouth) * front);

  // sad/dim
  float lum = dot(col, vec3(0.3, 0.59, 0.11));
  col = mix(col, vec3(lum) * vec3(0.85, 0.88, 1.0), uDim * 0.55);

  float alpha = mix(0.88, 1.0, fres);
  gl_FragColor = vec4(col, alpha);
}
`;

export const HALO_VERT = /* glsl */ `
varying float vRim;
varying float vH;
void main() {
  vH = clamp((position.y + 0.52) / 1.58, 0.0, 1.0);
  vec4 world = modelMatrix * vec4(position, 1.0);
  vec3 n = normalize(mat3(modelMatrix) * normal);
  vec3 v = normalize(cameraPosition - world.xyz);
  vRim = clamp(1.0 + dot(n, v), 0.0, 1.0); // back faces: 1 at silhouette, 0 facing us
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const HALO_FRAG = /* glsl */ `
precision highp float;
uniform float uGlow;
uniform vec3 uColor;
uniform vec3 uWarm;
varying float vRim;
varying float vH;
void main() {
  float a = pow(vRim, 2.6) * (0.16 + 0.6 * uGlow);
  vec3 col = mix(uWarm, uColor, smoothstep(0.1, 0.55, vH));
  gl_FragColor = vec4(col * a, a);
}
`;

export const BACKDROP_FRAG = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2 uResolution;
uniform float uSparkle;
varying vec2 vUv;
float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
void main() {
  vec2 uv = vUv;
  vec3 top = vec3(0.05, 0.07, 0.19);
  vec3 bottom = vec3(0.12, 0.17, 0.38);
  vec3 col = mix(bottom, top, smoothstep(0.0, 1.0, uv.y));
  // a soft light behind the avatar
  vec2 c = (uv - vec2(0.5, 0.52)) * vec2(uResolution.x / uResolution.y, 1.0);
  col += vec3(0.30, 0.32, 0.65) * exp(-dot(c, c) * 3.0) * 0.45;
  // drifting bokeh
  for (int i = 0; i < 7; i++) {
    float fi = float(i);
    vec2 p = vec2(hash(vec2(fi, 1.0)), fract(hash(vec2(fi, 2.0)) + uTime * 0.008 * (0.5 + hash(vec2(fi, 3.0)))));
    vec2 d = (uv - p) * vec2(uResolution.x / uResolution.y, 1.0);
    float r = 0.03 + 0.05 * hash(vec2(fi, 4.0));
    col += vec3(0.7, 0.8, 1.0) * (1.0 - smoothstep(r * 0.6, r, length(d))) * 0.05;
  }
  // vignette
  vec2 q = uv - 0.5;
  col *= 1.0 - dot(q, q) * 0.35;
  // celebration glints
  if (uSparkle > 0.01) {
    for (int i = 0; i < 10; i++) {
      float fi = float(i);
      vec2 p = vec2(0.2 + 0.6 * hash(vec2(fi, 7.0)), 0.25 + 0.6 * hash(vec2(fi, 8.0)));
      vec2 d = (uv - p) * vec2(uResolution.x / uResolution.y, 1.0);
      float tw = 0.5 + 0.5 * sin(uTime * 6.0 + fi * 1.7);
      float star = max(0.0, 1.0 - abs(d.x) * 90.0 - abs(d.y) * 12.0) + max(0.0, 1.0 - abs(d.y) * 90.0 - abs(d.x) * 12.0);
      col += vec3(1.0, 0.95, 0.8) * star * tw * uSparkle;
    }
  }
  gl_FragColor = vec4(col, 1.0);
}
`;

export const FULLSCREEN_VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

export const RAIN_VERT = /* glsl */ `
uniform float uTime;
uniform float uRain;
attribute vec2 aSeed; // x position in [-1, 1], phase in [0, 1]
varying float vAlpha;
void main() {
  float fall = fract(aSeed.y + uTime * 0.9);
  vec3 p = vec3(aSeed.x * 0.85, -0.42 - fall * 1.15, 0.15 + 0.2 * aSeed.y);
  vAlpha = uRain * (1.0 - fall) * smoothstep(0.0, 0.08, fall);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = 20.0 * (5.5 / -mv.z);
  gl_Position = projectionMatrix * mv;
}
`;

export const RAIN_FRAG = /* glsl */ `
precision highp float;
varying float vAlpha;
void main() {
  vec2 c = gl_PointCoord - 0.5;
  float drop = 1.0 - smoothstep(0.25, 0.5, length(c * vec2(2.4, 1.0)));
  vec3 col = mix(vec3(0.30, 0.50, 0.95), vec3(0.85, 0.93, 1.0), smoothstep(0.1, -0.3, c.y));
  gl_FragColor = vec4(col, drop * vAlpha * 0.95);
}
`;

export const RAINBOW_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const RAINBOW_FRAG = /* glsl */ `
precision highp float;
uniform float uRainbow;
varying vec2 vUv;
vec3 spectrum(float x) {
  return clamp(vec3(abs(x * 6.0 - 3.0) - 1.0, 2.0 - abs(x * 6.0 - 2.0), 2.0 - abs(x * 6.0 - 4.0)), 0.0, 1.0);
}
void main() {
  // vUv.y wraps around the tube; use the outer half as the band, inner fades out.
  float band = fract(vUv.y + 0.25) * 2.0;
  if (band > 1.0) discard;
  vec3 col = mix(spectrum(band * 0.85), vec3(1.0), 0.25);
  float ends = smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.88, vUv.x);
  gl_FragColor = vec4(col, 0.55 * uRainbow * ends);
}
`;
