import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import {
  ORB_VERT,
  ORB_FRAG,
  VIDEO_VERT,
  VIDEO_FRAG,
} from './shaders';
import type { HandState, Point3 } from './hands';
import { clamp01 } from './util';

// World-space "interaction box" the hand maps into. xy bounds are recomputed
// from the camera projection on resize so the orb never sits off-screen on
// narrow viewports. z bounds are constant (depth comes from MediaPipe's
// monocular z, which has no real scale to match to the viewport).
const WORLD_Z = { zNear: -0.4, zFar: 1.2 };
const WORLD_INSET = 0.92; // pull bounds in slightly so the orb's surface stays visible

// How much wrist rotation maps to the full volume sweep (0 → max).
const TWIST_RANGE = (120 * Math.PI) / 180;

// Once a grabbed orb travels this far (world units) from where it was grabbed,
// further twist is ignored and the volume freezes for the rest of the grab.
// Roughly one orb diameter — small adjustments and tuning twists stay live, but
// any real "carry it across the scene" gesture locks the level in.
const VOLUME_LOCK_DISTANCE = 0.6;

// Grab state machine — hysteresis on pinch strength.
const GRAB_ON = 0.5;   // pinch must exceed this to latch onto an orb
const GRAB_OFF = 0.25; // …and drop below this to release it
const GRAB_RADIUS = 0.45;

// Bounce-box inset: orbs are clamped to a slightly smaller region than the
// hand-reach box so their rim never clips the screen edge.
const BOUNDS_INSET = 0.95;
const BOUNDS_Z_PAD = 0.05;

// Spring-damper constants for grabbed orb tracking (in N/m and N·s/m terms).
const GRAB_SPRING = 28.0;
const GRAB_DAMPING = 8.0;
const RELEASE_DAMPING = 2.2; // exponential velocity decay when released

// Hand-z (MediaPipe normalized, negative = closer) → world-z mapping.
const HAND_Z_NEAR = 0.05;
const HAND_Z_RANGE = 0.20;

// Off-detent click thresholds (volume crossing 0 fires a click).
const AUDIBLE_FLOOR = 0.05;
const SILENT_FLOOR = 0.001;

// Grab-ease low-pass: how quickly uGrab rises/falls when grab state flips.
const GRAB_EASE_SPEED = 8;

// Idle rotation rates (rad/s).
const ORB_ROT_Y_PER_SEC = 0.18;
const ORB_ROT_X_PER_SEC = 0.07;

// Core mesh pulse — additive scale on top of 1.0.
const CORE_PULSE_GRAB = 0.4;
const CORE_PULSE_BREATHE = 0.05;

export interface OrbColors {
  a: THREE.ColorRepresentation;
  b: THREE.ColorRepresentation;
  c: THREE.ColorRepresentation;
}

export interface OrbSpec {
  radius: number;
  colors: OrbColors;
  coreColor: THREE.ColorRepresentation;
  position: THREE.Vector3;
}

interface World {
  halfWidth: number;
  halfHeight: number;
  zNear: number;
  zFar: number;
}

// One soft, glowing sphere. Owns its own physics and shader state.
class Orb {
  spec: OrbSpec;
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  target: THREE.Vector3;
  grabOffset: THREE.Vector3;
  grabStartPos: THREE.Vector3;
  grabbed: boolean;
  grabEase: number;
  level: number;
  levelAtGrab: number;
  prevTwist: number;
  cumulativeTwist: number;
  volumeLocked: boolean;
  wasAudibleThisGrab: boolean;
  pendingClick: boolean;
  material: THREE.ShaderMaterial;
  mesh: THREE.Mesh;
  core: THREE.Mesh;

  constructor(parent: THREE.Object3D, spec: OrbSpec) {
    this.spec = spec;
    this.position = spec.position.clone();
    this.velocity = new THREE.Vector3();
    this.target = new THREE.Vector3();
    this.grabOffset = new THREE.Vector3();
    this.grabStartPos = new THREE.Vector3();
    this.grabbed = false;
    this.grabEase = 0;

    // Volume knob state. level persists across releases. Starts silent —
    // user has to grab and twist to bring an orb in.
    this.level = 0;
    this.levelAtGrab = this.level;
    this.prevTwist = 0;           // last frame's raw twist angle (while grabbed)
    this.cumulativeTwist = 0;     // running sum of per-frame deltas since grab
    this.volumeLocked = false;    // true once this grab has been a real drag — twist no longer changes level
    this.wasAudibleThisGrab = false; // arms the off-click once level rises into the audible band
    this.pendingClick = false;

    // Subdivision level: 10 gives ~2k tris/orb. The displaced silhouette still
    // reads continuous because per-vertex noise is low-frequency, and the
    // fresnel rim + bloom blur paper over any faceting on the lit side.
    const geo = new THREE.IcosahedronGeometry(spec.radius, 10);
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uGrab: { value: 0 },
        uPinch: { value: 0 },
        uColorA: { value: new THREE.Color(spec.colors.a) },
        uColorB: { value: new THREE.Color(spec.colors.b) },
        uColorC: { value: new THREE.Color(spec.colors.c) },
      },
      vertexShader: ORB_VERT,
      fragmentShader: ORB_FRAG,
      transparent: true,
      // depthWrite on: each orb hard-occludes via depth so overlapping orbs
      // don't flicker from unstable transparency sort. The rim's alpha still
      // blends with the video background just fine.
      depthWrite: true,
    });
    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.position.copy(this.position);
    parent.add(this.mesh);

    const coreGeo = new THREE.IcosahedronGeometry(spec.radius * 0.46, 3);
    const coreMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(spec.coreColor),
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.core = new THREE.Mesh(coreGeo, coreMat);
    this.mesh.add(this.core);
  }

  /** 2.5D distance from a world-space point. z is weighted less than xy. */
  distanceTo(p: THREE.Vector3): number {
    const dx = p.x - this.position.x;
    const dy = p.y - this.position.y;
    const dz = p.z - this.position.z;
    return Math.sqrt(dx * dx + dy * dy + dz * dz * 0.2);
  }
}

export class OrbScene {
  canvas: HTMLCanvasElement;
  videoEl: HTMLVideoElement;
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  videoTexture!: THREE.VideoTexture;
  bgMaterial!: THREE.ShaderMaterial;
  bgMesh!: THREE.Mesh;
  orbs!: Orb[];
  composer!: EffectComposer;
  bloom!: UnrealBloomPass;
  clock: THREE.Clock;
  world: World;
  grabbedIndex: number;

  constructor(canvas: HTMLCanvasElement, videoEl: HTMLVideoElement) {
    this.canvas = canvas;
    this.videoEl = videoEl;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      // Bloom's blur hides edge aliasing — MSAA on a full-screen target is the
      // single biggest fragment cost we can drop without a visible change.
      antialias: false,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    this.renderer.setClearColor(0x05050a, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 50);
    this.camera.position.set(0, 0, 4);
    this.camera.lookAt(0, 0, 0);

    this._buildBackground();
    this._buildOrbs();
    this._buildLights();
    this._buildPostprocessing();

    this.clock = new THREE.Clock();

    // Initialized in _onResize().
    this.world = { halfWidth: 1.0, halfHeight: 1.0, ...WORLD_Z };

    // Index of the currently grabbed orb, or -1 if none.
    this.grabbedIndex = -1;

    this._onResize = this._onResize.bind(this);
    window.addEventListener('resize', this._onResize);
    this._onResize();
  }

  _buildBackground(): void {
    this.videoTexture = new THREE.VideoTexture(this.videoEl);
    this.videoTexture.colorSpace = THREE.SRGBColorSpace;
    this.videoTexture.minFilter = THREE.LinearFilter;
    this.videoTexture.magFilter = THREE.LinearFilter;

    this.bgMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uVideo: { value: this.videoTexture },
        uVideoAspectFix: { value: new THREE.Vector2(1, 1) },
      },
      vertexShader: VIDEO_VERT,
      fragmentShader: VIDEO_FRAG,
      depthWrite: false,
      depthTest: false,
    });

    const bgGeo = new THREE.PlaneGeometry(2, 2);
    this.bgMesh = new THREE.Mesh(bgGeo, this.bgMaterial);
    this.bgMesh.frustumCulled = false;
    this.bgMesh.renderOrder = -1;
    this.scene.add(this.bgMesh);
  }

  _buildOrbs(): void {
    this.orbs = [
      new Orb(this.scene, {
        radius: 0.30,
        // Green palette: deep mossy core → vivid spring green → pale mint rim.
        colors: { a: '#0c2a18', b: '#3eed85', c: '#c8ffe0' },
        coreColor: '#dfffe8',
        position: new THREE.Vector3(-0.7, -0.15, 0),
      }),
      new Orb(this.scene, {
        radius: 0.30,
        // Blue palette: deep midnight core → electric azure → cold cyan rim.
        colors: { a: '#0a1538', b: '#3aa6ff', c: '#cfe9ff' },
        coreColor: '#e0f1ff',
        position: new THREE.Vector3(0.7, -0.15, 0),
      }),
      new Orb(this.scene, {
        radius: 0.30,
        // Purple-pink palette: deep plum core → electric magenta → soft orchid rim.
        colors: { a: '#260a3d', b: '#e64bff', c: '#ffdcf6' },
        coreColor: '#fff0fa',
        position: new THREE.Vector3(0, 0.35, 0),
      }),
    ];
  }

  _buildLights(): void {
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.4));
  }

  _buildPostprocessing(): void {
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));

    // Bloom render targets at half resolution — the pass is a wide gaussian
    // blur so the downscale is invisible but quarters the fragment work.
    this.bloom = new UnrealBloomPass(
      new THREE.Vector2(window.innerWidth * 0.5, window.innerHeight * 0.5),
      0.35,  // strength
      0.55,  // radius
      0.95,  // threshold — only the orb's HDR-emissive pixels bloom, never the video
    );
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
  }

  _onResize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    // Composer.setSize propagates to every pass at the same dimensions; re-apply
    // the half-res override so bloom keeps its cheap render targets after resize.
    this.bloom.setSize(w * 0.5, h * 0.5);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();

    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const camZ = this.camera.position.z;
    const halfH = Math.tan(fov / 2) * camZ;
    const halfW = halfH * this.camera.aspect;
    this.world.halfWidth = halfW * WORLD_INSET;
    this.world.halfHeight = halfH * WORLD_INSET;

    this._updateVideoAspect();
  }

  _updateVideoAspect(): void {
    const vw = this.videoEl.videoWidth || 16;
    const vh = this.videoEl.videoHeight || 9;
    const sw = window.innerWidth;
    const sh = window.innerHeight;
    const videoAspect = vw / vh;
    const screenAspect = sw / sh;
    let sx = 1, sy = 1;
    if (videoAspect > screenAspect) {
      sx = screenAspect / videoAspect;
    } else {
      sy = videoAspect / screenAspect;
    }
    this.bgMaterial.uniforms.uVideoAspectFix.value.set(sx, sy);
  }

  /**
   * Map a normalized screen point (x,y in [0,1], z relative depth from MediaPipe)
   * to a world-space point in the interaction box.
   */
  handToWorld(p: Point3): THREE.Vector3 {
    const wx = (p.x - 0.5) * 2 * this.world.halfWidth;
    const wy = -(p.y - 0.5) * 2 * this.world.halfHeight;
    const tz = clamp01((-(p.z ?? 0) + HAND_Z_NEAR) / HAND_Z_RANGE);
    const wz = THREE.MathUtils.lerp(this.world.zNear, this.world.zFar, tz);
    return new THREE.Vector3(wx, wy, wz);
  }

  /**
   * Per-frame update. Picks the closest orb to grab when a pinch lands inside
   * the radius; only one orb can be grabbed at a time.
   */
  drive(hand: HandState, dt: number): void {
    const t = this.clock.getElapsedTime();

    // Grab state machine.
    if (hand.present && hand.pinchPoint) {
      const pinchWorld = this.handToWorld(hand.pinchPoint);

      if (this.grabbedIndex === -1) {
        if (hand.pinch > GRAB_ON) {
          // Find the closest orb within reach.
          let bestIdx = -1;
          let bestDist = GRAB_RADIUS;
          for (let i = 0; i < this.orbs.length; i++) {
            const d = this.orbs[i].distanceTo(pinchWorld);
            if (d < bestDist) {
              bestDist = d;
              bestIdx = i;
            }
          }
          if (bestIdx !== -1) {
            this.grabbedIndex = bestIdx;
            const orb = this.orbs[bestIdx];
            orb.grabbed = true;
            orb.grabOffset.copy(orb.position).sub(pinchWorld);
            orb.grabStartPos.copy(orb.position);
            orb.levelAtGrab = orb.level;
            orb.prevTwist = hand.twistAngle ?? 0;
            orb.cumulativeTwist = 0;
            orb.volumeLocked = false;
            orb.wasAudibleThisGrab = orb.level > AUDIBLE_FLOOR;
          }
        }
      } else {
        if (hand.pinch < GRAB_OFF) {
          this.orbs[this.grabbedIndex].grabbed = false;
          this.grabbedIndex = -1;
        } else {
          // Update the currently grabbed orb's target + twist-to-volume.
          const orb = this.orbs[this.grabbedIndex];
          orb.target.copy(pinchWorld).add(orb.grabOffset);

          // Per-frame delta, unwrapped. Frame deltas are tiny so the unwrap
          // is just a safety against the atan2 [-π,π] discontinuity. We sum
          // them so the user can rotate past 180° without the value wrapping.
          const cur = hand.twistAngle ?? 0;
          let dStep = cur - orb.prevTwist;
          if (dStep >  Math.PI) dStep -= 2 * Math.PI;
          if (dStep < -Math.PI) dStep += 2 * Math.PI;
          orb.prevTwist = cur;
          orb.cumulativeTwist += dStep;

          // Latch the volume once the orb has been dragged — wrist roll during
          // a translation is mostly incidental, so freezing the level here keeps
          // a hand-positioned orb from sliding up or down in volume.
          if (!orb.volumeLocked && orb.position.distanceTo(orb.grabStartPos) > VOLUME_LOCK_DISTANCE) {
            orb.volumeLocked = true;
          }

          const prevLevel = orb.level;
          if (!orb.volumeLocked) {
            orb.level = clamp01(orb.levelAtGrab + orb.cumulativeTwist / TWIST_RANGE);
          }

          // Off-detent: click only fires when the orb is turned all the way
          // down (positive → zero), not when it's turned back on. Require the
          // orb to have been audibly on at some point during this grab so that
          // wrist wobble while moving an already-silent orb doesn't retrigger.
          if (orb.level > AUDIBLE_FLOOR) orb.wasAudibleThisGrab = true;
          if (orb.wasAudibleThisGrab && prevLevel > SILENT_FLOOR && orb.level <= SILENT_FLOOR) {
            orb.pendingClick = true;
            orb.wasAudibleThisGrab = false;
          }
        }
      }
    } else if (this.grabbedIndex !== -1) {
      this.orbs[this.grabbedIndex].grabbed = false;
      this.grabbedIndex = -1;
    }

    // Integrate each orb.
    for (const orb of this.orbs) {
      orb.material.uniforms.uTime.value = t;

      if (orb.grabbed) {
        const toTarget = orb.target.clone().sub(orb.position);
        const force = toTarget.multiplyScalar(GRAB_SPRING).sub(orb.velocity.clone().multiplyScalar(GRAB_DAMPING));
        orb.velocity.addScaledVector(force, dt);
      } else {
        orb.velocity.multiplyScalar(Math.exp(-RELEASE_DAMPING * dt));
      }
      orb.position.addScaledVector(orb.velocity, dt);

      // Bound to the reachable box.
      const bx = this.world.halfWidth * BOUNDS_INSET;
      const by = this.world.halfHeight * BOUNDS_INSET;
      const bzN = this.world.zNear + BOUNDS_Z_PAD;
      const bzF = this.world.zFar - BOUNDS_Z_PAD;
      if (orb.position.x >  bx) { orb.position.x =  bx; orb.velocity.x = Math.min(0, orb.velocity.x); }
      if (orb.position.x < -bx) { orb.position.x = -bx; orb.velocity.x = Math.max(0, orb.velocity.x); }
      if (orb.position.y >  by) { orb.position.y =  by; orb.velocity.y = Math.min(0, orb.velocity.y); }
      if (orb.position.y < -by) { orb.position.y = -by; orb.velocity.y = Math.max(0, orb.velocity.y); }
      if (orb.position.z > bzF) { orb.position.z = bzF; orb.velocity.z = Math.min(0, orb.velocity.z); }
      if (orb.position.z < bzN) { orb.position.z = bzN; orb.velocity.z = Math.max(0, orb.velocity.z); }

      orb.mesh.position.copy(orb.position);
      orb.mesh.rotation.y += dt * ORB_ROT_Y_PER_SEC;
      orb.mesh.rotation.x += dt * ORB_ROT_X_PER_SEC;

      const grabTarget = orb.grabbed ? 1 : 0;
      orb.grabEase += (grabTarget - orb.grabEase) * Math.min(1, dt * GRAB_EASE_SPEED);
      orb.material.uniforms.uGrab.value = orb.grabEase;
      orb.material.uniforms.uPinch.value = orb.grabbed ? hand.pinch : 0;

      const corePulse = 1 + orb.grabEase * CORE_PULSE_GRAB + Math.sin(t * 4) * CORE_PULSE_BREATHE;
      orb.core.scale.setScalar(corePulse);
    }
  }

  render(): void {
    this._updateVideoAspect();
    this.composer.render();
  }

  /** Used by main.ts to find the nearest orb to the hand for audio cueing. */
  getOrbs(): Orb[] {
    return this.orbs;
  }

  getCamera(): THREE.PerspectiveCamera {
    return this.camera;
  }
}

export type { Orb };
