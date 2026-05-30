import * as THREE from 'three';
import { Hands } from './hands';
import { OrbScene } from './orb';
import { SpatialDrone } from './audio';
import type { Point3 } from './hands';

const intro = document.getElementById('intro') as HTMLElement;
const startBtn = document.getElementById('start') as HTMLButtonElement;
const errorEl = document.getElementById('error') as HTMLElement;
const videoEl = document.getElementById('cam') as HTMLVideoElement;
const canvas = document.getElementById('stage') as HTMLCanvasElement;
const pinchReadout = document.getElementById('pinch-readout') as HTMLElement;
const fingerDots: HTMLElement[] = [
  document.querySelector('.dot-thumb') as HTMLElement,
  document.querySelector('.dot-index') as HTMLElement,
  document.querySelector('.dot-middle') as HTMLElement,
  document.querySelector('.dot-ring') as HTMLElement,
  document.querySelector('.dot-pinky') as HTMLElement,
];

function showError(msg: string): void {
  errorEl.textContent = msg;
  errorEl.style.display = 'block';
  console.error(msg);
}

function setStatus(msg: string): void {
  startBtn.textContent = msg;
  if (import.meta.env.DEV) console.log('[boot]', msg);
}

async function boot(): Promise<void> {
  startBtn.disabled = true;
  setStatus('Requesting camera…');

  // 1) Camera. Must happen in a user gesture for AudioContext + getUserMedia.
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
  } catch (err) {
    showError(`Camera access denied: ${(err as Error).message}`);
    startBtn.disabled = false;
    startBtn.textContent = 'Retry';
    return;
  }

  // Resources acquired so far. On failure we walk this list to release
  // everything (camera tracks, AudioContext, oscillators) so a Retry click
  // starts from a clean slate instead of stacking ghost streams.
  const cleanup: Array<() => void> = [
    () => {
      for (const track of stream.getTracks()) track.stop();
      if (videoEl.srcObject === stream) videoEl.srcObject = null;
    },
  ];
  const teardown = (): void => {
    while (cleanup.length) {
      try { cleanup.pop()!(); } catch { /* best-effort */ }
    }
  };
  const fail = (msg: string, err?: unknown): void => {
    showError(msg);
    if (err) console.error(err);
    teardown();
    startBtn.disabled = false;
    startBtn.textContent = 'Retry';
  };

  videoEl.srcObject = stream;
  setStatus('Starting video…');
  try {
    await videoEl.play();
    // Wait until we have real dimensions so detectForVideo doesn't choke.
    if (videoEl.readyState < 2) {
      await new Promise<void>((resolve) => {
        videoEl.addEventListener('loadeddata', () => resolve(), { once: true });
      });
    }
  } catch (err) {
    fail(`Video playback failed: ${(err as Error).message}`, err);
    return;
  }
  if (import.meta.env.DEV) console.log('[boot] video', videoEl.videoWidth, 'x', videoEl.videoHeight);

  // 2) Hand tracking.
  setStatus('Loading hand tracker…');
  const hands = new Hands();
  try {
    await hands.init();
  } catch (err) {
    fail(`Hand tracker failed to load: ${(err as Error).message}`, err);
    return;
  }

  // 3) 3D scene.
  setStatus('Building scene…');
  const scene = new OrbScene(canvas, videoEl);
  const orbs = scene.getOrbs();

  // 4) Audio (must be created in user gesture — startBtn click counts).
  setStatus('Tuning audio…');
  const drone = new SpatialDrone();
  cleanup.push(() => drone.dispose());
  // A major triad rooted at A2:
  //   green = A2  (110.00 Hz)
  //   blue  = E3  (164.81 Hz, fifth)
  //   pink  = C#4 (277.18 Hz, major tenth)
  drone.configure([110.00, 164.81, 277.18]);
  try {
    await drone.start();
  } catch (err) {
    fail(`Audio start failed: ${(err as Error).message}`, err);
    return;
  }

  // Fade out the intro overlay.
  intro.classList.add('hidden');

  // Frame loop. Per-fingertip motion state.
  //   prevFingerPos: last frame's world position (for velocity)
  //   fingerArmed:   true if this finger is ready to strike a new note
  //                  (becomes false after a strike, re-armed when speed dips)
  //   fingerCooldown: minimum time before this finger can strike again
  const prevFingerPos: (THREE.Vector3 | null)[] = [null, null, null, null, null];
  const fingerArmed: boolean[] = [true, true, true, true, true];
  const fingerCooldown: number[] = [0, 0, 0, 0, 0];

  // Speed thresholds (world units per second). Tuned so only intentional
  // flicks trigger; tiny tracking jitter or slow drift does not.
  const STRIKE_SPEED = 2.2;  // must exceed this to fire a note
  const REARM_SPEED  = 0.7;  // must drop below this to be re-armed
  const COOLDOWN_MS  = 110;  // minimum gap between strikes on the same finger

  let last = performance.now();
  function frame(now: number): void {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;

    const hand = hands.detect(videoEl, now);
    scene.drive(hand, dt);

    // Drive each orb's audio voice independently. Volume comes from each orb's
    // twist-controlled level; grab still opens the filter / brings in partials.
    for (let i = 0; i < orbs.length; i++) {
      const orb = orbs[i];
      drone.setOrbState(i, orb.position, orb.level, orb.grabEase, orb.grabbed ? hand.pinch : 0);
      if (orb.pendingClick) {
        drone.triggerClick(i);
        orb.pendingClick = false;
      }
    }
    drone.setPresence(hand.present);

    // Per-fingertip piano + visual dots. Each finger strikes a note when its
    // speed crosses STRIKE_SPEED, then has to dip below REARM_SPEED before it
    // can fire again. Silent unless the user actually flicks a finger.
    const projected = new THREE.Vector3();
    const camera = scene.getCamera();
    if (hand.present && hand.fingertips) {
      for (let f = 0; f < hand.fingertips.length; f++) {
        const fpWorld = scene.handToWorld(hand.fingertips[f] as Point3);

        let speed = 0;
        const prev = prevFingerPos[f];
        if (prev) {
          const dx = fpWorld.x - prev.x;
          const dy = fpWorld.y - prev.y;
          const dz = fpWorld.z - prev.z;
          speed = Math.sqrt(dx * dx + dy * dy + dz * dz) / Math.max(dt, 1 / 240);
        }
        prevFingerPos[f] = fpWorld;

        // Leading-edge trigger with hysteresis + cooldown.
        if (fingerCooldown[f] > 0) fingerCooldown[f] -= dt * 1000;
        if (fingerArmed[f] && speed > STRIKE_SPEED && fingerCooldown[f] <= 0) {
          // velocity ∈ [0,1] — anything past 2× threshold maxes out.
          const vel = Math.min(1, (speed - STRIKE_SPEED) / STRIKE_SPEED);
          drone.triggerFingertip(f, vel);
          fingerArmed[f] = false;
          fingerCooldown[f] = COOLDOWN_MS;
        } else if (!fingerArmed[f] && speed < REARM_SPEED) {
          fingerArmed[f] = true;
        }

        drone.setFingertipPosition(f, fpWorld);

        projected.copy(fpWorld).project(camera);
        const sx = (projected.x * 0.5 + 0.5) * window.innerWidth;
        const sy = (1 - (projected.y * 0.5 + 0.5)) * window.innerHeight;
        const dot = fingerDots[f];
        dot.style.transform = `translate(${sx}px, ${sy}px)`;
        dot.classList.add('visible');
      }
    } else {
      for (let f = 0; f < 5; f++) {
        fingerDots[f].classList.remove('visible');
        prevFingerPos[f] = null;
        fingerArmed[f] = true;
        fingerCooldown[f] = 0;
      }
    }

    const pct = Math.round(hand.pinch * 100);
    pinchReadout.textContent = String(pct).padStart(3, '0');
    pinchReadout.classList.toggle('active', scene.grabbedIndex !== -1);

    scene.render();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

startBtn.addEventListener('click', () => {
  boot().catch((err: unknown) => showError((err as Error).message ?? String(err)));
});

// Helpful note when running without a secure context — getUserMedia silently fails on http.
if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
  showError('Camera access requires HTTPS or localhost.');
}
