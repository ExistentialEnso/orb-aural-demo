import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import { clamp01 } from './util';

// MediaPipe wasm is served locally from /public/mediapipe-wasm/ because jsdelivr
// returns a non-JS Content-Type for the loader scripts and Chrome refuses to execute
// them under X-Content-Type-Options: nosniff. See README / postinstall script.
const WASM_BASE = '/mediapipe-wasm';
const MODEL_URL = '/hand_landmarker.task';

// Landmark indices we care about.
const WRIST = 0;
const THUMB_TIP = 4;
const INDEX_MCP = 5;
const INDEX_TIP = 8;
const MIDDLE_TIP = 12;
const RING_TIP = 16;
const PINKY_MCP = 17;
const PINKY_TIP = 20;
const FINGERTIP_INDICES = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP];
export const FINGER_NAMES = ['thumb', 'index', 'middle', 'ring', 'pinky'] as const;

// Per-channel smoothing factors. Higher = more responsive but noisier. Tuned
// so the pinch readout settles within ~3 frames while fingertip dots stay
// snappy enough to look attached to the user's hand.
const PINCH_SMOOTH_ALPHA = 0.35;
const INDEX_SMOOTH_ALPHA = 0.4;
const POINT_SMOOTH_ALPHA = 0.45;

// Pinch normalization, in units of "hand-scale" (knuckle width).
//   PINCH_OPEN   = thumb/index distance at which pinch reads 0 (hand open)
//   PINCH_CLOSED = distance at which pinch reads 1 (fully pinched)
// Range biased low so partial closures still register as a strong pinch.
const PINCH_OPEN = 0.95;
const PINCH_CLOSED = 0.45;

// Hand-scale (knuckle-width) is divided into pinch distance; clamp to a small
// floor so a hand turned edge-on doesn't divide by ~0 and blow up the value.
const MIN_HAND_SCALE = 0.05;

export interface Point3 {
  x: number;
  y: number;
  z: number;
}

export interface HandState {
  present: boolean;
  pinch: number;
  rawPinch: number;
  pinchPoint: Point3 | null;
  indexPoint: Point3 | null;
  fingertips: Point3[] | null;
  handScale: number;
  twistAngle: number;
  wrist: Point3 | null;
}

function dist(a: { x: number; y: number; z?: number }, b: { x: number; y: number; z?: number }): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// One-euro-ish low-pass smoothing for jitter. Higher alpha = more responsive.
class V3Smoother {
  alpha: number;
  v: Point3 | null;

  constructor(alpha = 0.35) {
    this.alpha = alpha;
    this.v = null;
  }
  step(x: number, y: number, z: number): Point3 {
    if (!this.v) {
      this.v = { x, y, z };
      return this.v;
    }
    this.v.x += (x - this.v.x) * this.alpha;
    this.v.y += (y - this.v.y) * this.alpha;
    this.v.z += (z - this.v.z) * this.alpha;
    return this.v;
  }
  reset(): void {
    this.v = null;
  }
}

export class Hands {
  landmarker: HandLandmarker | null;
  lastVideoTime: number;
  pinchSmooth: number;
  indexSmoother: V3Smoother;
  pinchPointSmoother: V3Smoother;
  fingertipSmoothers: V3Smoother[];
  present: boolean;
  lastResult: HandState | null;

  constructor() {
    this.landmarker = null;
    this.lastVideoTime = -1;
    this.pinchSmooth = 0;
    this.indexSmoother = new V3Smoother(INDEX_SMOOTH_ALPHA);
    this.pinchPointSmoother = new V3Smoother(POINT_SMOOTH_ALPHA);
    this.fingertipSmoothers = FINGERTIP_INDICES.map(() => new V3Smoother(POINT_SMOOTH_ALPHA));
    this.present = false;
    this.lastResult = null;
  }

  async init(): Promise<void> {
    if (import.meta.env.DEV) console.log('[hands] resolving WASM…');
    const filesetResolver = await FilesetResolver.forVisionTasks(WASM_BASE);
    if (import.meta.env.DEV) console.log('[hands] WASM ready, fetching model…');

    this.landmarker = await HandLandmarker.createFromOptions(filesetResolver, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
      runningMode: 'VIDEO',
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    if (import.meta.env.DEV) console.log('[hands] landmarker ready');
  }

  /**
   * Detect hands in the current video frame.
   * Returns a state object the main loop can consume.
   *
   * Coordinate conventions:
   *   - landmarks.x/y are normalized [0,1] in the *original* (unmirrored) video frame.
   *   - We mirror x ourselves so it matches what the user sees on screen.
   *   - z is relative depth from the wrist (negative = closer to camera).
   */
  detect(video: HTMLVideoElement, nowMs: number): HandState {
    if (!this.landmarker || video.readyState < 2) {
      return this._idle();
    }
    if (video.currentTime === this.lastVideoTime) {
      return this.lastResult ?? this._idle();
    }
    this.lastVideoTime = video.currentTime;

    const result: HandLandmarkerResult = this.landmarker.detectForVideo(video, nowMs);

    if (!result.landmarks || result.landmarks.length === 0) {
      this.present = false;
      this.indexSmoother.reset();
      this.pinchPointSmoother.reset();
      this.fingertipSmoothers.forEach((s) => s.reset());
      this.pinchSmooth = 0;
      this.lastResult = this._idle();
      return this.lastResult;
    }

    const lm: NormalizedLandmark[] = result.landmarks[0]; // single hand
    const wrist = lm[WRIST];
    const thumbTip = lm[THUMB_TIP];
    const indexTip = lm[INDEX_TIP];
    const indexMcp = lm[INDEX_MCP];
    const pinkyMcp = lm[PINKY_MCP];

    // Hand scale — distance across the knuckles. Normalizes pinch distance for
    // hands of different sizes / different distances from the camera.
    const handScale = Math.max(dist(indexMcp, pinkyMcp), MIN_HAND_SCALE);

    const pinchDist = dist(thumbTip, indexTip) / handScale; // ~0 closed, ~1+ open
    const rawPinch = 1 - clamp01((pinchDist - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED));
    this.pinchSmooth += (rawPinch - this.pinchSmooth) * PINCH_SMOOTH_ALPHA;

    // Pinch *point* = midpoint of thumb tip + index tip (mirrored).
    const pinchPointRaw = {
      x: 1 - (thumbTip.x + indexTip.x) * 0.5,
      y: (thumbTip.y + indexTip.y) * 0.5,
      z: ((thumbTip.z ?? 0) + (indexTip.z ?? 0)) * 0.5,
    };
    const pinchPoint: Point3 = { ...this.pinchPointSmoother.step(pinchPointRaw.x, pinchPointRaw.y, pinchPointRaw.z) };

    const indexRaw = {
      x: 1 - indexTip.x,
      y: indexTip.y,
      z: indexTip.z ?? 0,
    };
    const indexPoint: Point3 = { ...this.indexSmoother.step(indexRaw.x, indexRaw.y, indexRaw.z) };

    // All 5 fingertips, smoothed and mirrored. Order matches FINGER_NAMES.
    const fingertips: Point3[] = FINGERTIP_INDICES.map((idx, i) => {
      const p = lm[idx];
      const s = this.fingertipSmoothers[i].step(1 - p.x, p.y, p.z ?? 0);
      return { x: s.x, y: s.y, z: s.z };
    });

    // Twist angle = orientation of the palm-width line (index MCP → pinky MCP)
    // in the screen plane. Rolls as the user rotates their wrist. We mirror x
    // to match the mirrored video display.
    const palmDx = (1 - pinkyMcp.x) - (1 - indexMcp.x);
    const palmDy = pinkyMcp.y - indexMcp.y;
    const twistAngle = Math.atan2(palmDy, palmDx);

    this.present = true;
    this.lastResult = {
      present: true,
      pinch: this.pinchSmooth,
      rawPinch,
      pinchPoint,
      indexPoint,
      fingertips,
      handScale,
      twistAngle,
      wrist: { x: 1 - wrist.x, y: wrist.y, z: wrist.z ?? 0 },
    };
    return this.lastResult;
  }

  _idle(): HandState {
    return {
      present: false,
      pinch: 0,
      rawPinch: 0,
      pinchPoint: null,
      indexPoint: null,
      fingertips: null,
      handScale: 0,
      twistAngle: 0,
      wrist: null,
    };
  }
}
