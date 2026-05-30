// 3D simplex noise — Ashima Arts / Stefan Gustavson, MIT licensed.
// Used for the orb's surface displacement and internal swirl.
const SIMPLEX_NOISE = /* glsl */ `
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
  const vec2 C = vec2(1.0/6.0, 1.0/3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i  = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod289(i);
  vec4 p = permute(permute(permute(
            i.z + vec4(0.0, i1.z, i2.z, 1.0))
          + i.y + vec4(0.0, i1.y, i2.y, 1.0))
          + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}
`;

export const ORB_VERT = /* glsl */ `
uniform float uTime;
uniform float uGrab;       // 0..1, eased grab state
uniform float uPinch;      // 0..1, raw pinch strength
varying vec3 vNormal;
varying vec3 vViewPos;
varying vec3 vWorldPos;
varying float vDisplace;

${SIMPLEX_NOISE}

// Layered noise — slow base swell + faster ripples that intensify when grabbed.
// Two octaves instead of three: the grab "energy" is folded into the ripple
// amplitude so a held orb still bristles, without a third per-vertex snoise.
float orbDisplacement(vec3 p) {
  float t = uTime * 0.35;
  float base = snoise(p * 1.1 + vec3(0.0, t, 0.0)) * 0.12;
  float ripple = snoise(p * 3.0 + vec3(t * 1.6, 0.0, t * 0.8)) * (0.05 + 0.04 * uGrab);
  return base + ripple;
}

void main() {
  vec3 pos = position;
  float d = orbDisplacement(normalize(pos));
  pos += normal * d;
  vDisplace = d;

  vec4 worldPos = modelMatrix * vec4(pos, 1.0);
  vec4 viewPos = viewMatrix * worldPos;

  vNormal = normalize(normalMatrix * normal);
  vViewPos = viewPos.xyz;
  vWorldPos = worldPos.xyz;

  gl_Position = projectionMatrix * viewPos;
}
`;

export const ORB_FRAG = /* glsl */ `
precision highp float;

uniform float uTime;
uniform float uGrab;
uniform float uPinch;
uniform vec3 uColorA;   // deep core
uniform vec3 uColorB;   // mid
uniform vec3 uColorC;   // rim / hot

varying vec3 vNormal;
varying vec3 vViewPos;
varying vec3 vWorldPos;
varying float vDisplace;

${SIMPLEX_NOISE}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(-vViewPos);

  // Fresnel rim — strong, slightly soft.
  float fres = pow(1.0 - max(dot(N, V), 0.0), 2.6);

  // Internal swirl — animated noise sampled in world-space.
  float t = uTime * 0.25;
  float swirl = snoise(vWorldPos * 2.2 + vec3(t, t * 1.3, -t)) * 0.5 + 0.5;
  swirl = pow(swirl, 1.6);

  // Color ramp: core (A) -> mid (B) -> rim (C)
  vec3 col = mix(uColorA, uColorB, swirl);
  col = mix(col, uColorC, fres);

  // Displacement-driven highlights (where the surface bulges, it glows).
  float bulge = smoothstep(-0.02, 0.12, vDisplace);
  col += uColorC * bulge * 0.35;

  // Grab response — saturate and brighten while held.
  float grabBoost = 1.0 + uGrab * 0.55;
  col *= grabBoost;
  col += uColorC * uPinch * 0.15;

  // Emissive boost — pushes the orb's brightest pixels into HDR space so the
  // bloom pass (high threshold) picks them up without touching the webcam.
  col *= 1.4;

  // Slight transparency at the rim so the bloom plays nicely with the video.
  float alpha = clamp(0.7 + fres * 0.9 + bulge * 0.3, 0.0, 1.0);

  gl_FragColor = vec4(col, alpha);
}
`;

// Background plane shader — webcam video, mirrored, with a subtle vignette
// and slight desaturation so the orb pops.
export const VIDEO_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.999, 1.0); // pin to far plane
}
`;

export const VIDEO_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D uVideo;
uniform vec2 uVideoAspectFix; // scale to cover the screen
varying vec2 vUv;

void main() {
  vec2 uv = (vUv - 0.5) * uVideoAspectFix + 0.5;
  // Mirror horizontally for natural webcam feel.
  uv.x = 1.0 - uv.x;
  uv = clamp(uv, 0.0, 1.0);
  vec3 col = texture2D(uVideo, uv).rgb;

  // Very subtle vignette only — keep the video reading natural.
  vec2 c = vUv - 0.5;
  float vig = smoothstep(0.95, 0.45, length(c));
  col *= mix(0.88, 1.0, vig);

  gl_FragColor = vec4(col, 1.0);
}
`;
