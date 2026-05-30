/**
 * Spatial audio. Each orb has its own continuous synth voice; each fingertip
 * has a sampled piano "key" (via smplr/SplendidGrandPiano) triggered when the
 * finger flicks past a motion threshold. Both feed through HRTF panners so
 * everything is spatialized to its source in 3D.
 *
 * The AudioListener follows the Three.js camera (at z=4 looking toward -z).
 */
import { SampleLoader, SplendidGrandPiano } from 'smplr';

interface PointLike {
  x: number;
  y: number;
  z: number;
}

interface FingerVoice {
  panner: PannerNode;
  dest: GainNode;
  piano: SplendidGrandPiano;
  note: string;
}

/** One orb's audio chain. Created once at start(), driven each frame. */
class OrbVoice {
  ctx: AudioContext;
  fundamental: number;
  panner: PannerNode;
  filter: BiquadFilterNode;
  voice: GainNode;
  voiceLevelMax: number;
  osc1: OscillatorNode;
  osc2: OscillatorNode;
  sub: OscillatorNode;
  partial: OscillatorNode;
  partialGain: GainNode;
  lfo: OscillatorNode;
  lfoDepth: GainNode;
  private _baseCutoff: number;

  constructor(ctx: AudioContext, master: AudioNode, fundamental: number) {
    this.ctx = ctx;
    this.fundamental = fundamental;

    this.panner = ctx.createPanner();
    this.panner.panningModel = 'HRTF';
    this.panner.distanceModel = 'inverse';
    this.panner.refDistance = 1.0;
    this.panner.maxDistance = 12;
    this.panner.rolloffFactor = 1.4;
    this.panner.connect(master);

    // Lowpass — opens when grabbed.
    this.filter = ctx.createBiquadFilter();
    this.filter.type = 'lowpass';
    // Base cutoff scales with fundamental so higher-pitched orbs aren't muffled.
    this._baseCutoff = Math.max(420, fundamental * 4.5);
    this.filter.frequency.value = this._baseCutoff;
    this.filter.Q.value = 6;
    this.filter.connect(this.panner);

    // Voice gain — silent by default; opens up only while the orb is held.
    this.voice = ctx.createGain();
    this.voice.gain.value = 0;
    this.voiceLevelMax = 0.6;
    this.voice.connect(this.filter);

    // Two detuned sawtooths forming an open fifth.
    this.osc1 = ctx.createOscillator();
    this.osc1.type = 'sawtooth';
    this.osc1.frequency.value = fundamental;
    this.osc1.detune.value = -7;
    this.osc1.connect(this.voice);

    this.osc2 = ctx.createOscillator();
    this.osc2.type = 'sawtooth';
    this.osc2.frequency.value = fundamental * 1.5;
    this.osc2.detune.value = +9;
    this.osc2.connect(this.voice);

    // Sub octave.
    this.sub = ctx.createOscillator();
    this.sub.type = 'sine';
    this.sub.frequency.value = fundamental / 2;
    const subGain = ctx.createGain();
    subGain.gain.value = 0.6;
    this.sub.connect(subGain);
    subGain.connect(this.voice);

    // Upper partial — gated by grab via its own gain.
    this.partial = ctx.createOscillator();
    this.partial.type = 'sine';
    this.partial.frequency.value = fundamental * 3.0;
    this.partialGain = ctx.createGain();
    this.partialGain.gain.value = 0;
    this.partial.connect(this.partialGain);
    this.partialGain.connect(this.voice);

    // Slow filter breathing.
    this.lfo = ctx.createOscillator();
    this.lfo.frequency.value = 0.12;
    this.lfoDepth = ctx.createGain();
    this.lfoDepth.gain.value = this._baseCutoff * 0.25;
    this.lfo.connect(this.lfoDepth);
    this.lfoDepth.connect(this.filter.frequency);
  }

  start(now: number): void {
    this.osc1.start(now);
    this.osc2.start(now);
    this.sub.start(now);
    this.partial.start(now);
    this.lfo.start(now);
  }

  dispose(): void {
    const now = this.ctx.currentTime;
    for (const o of [this.osc1, this.osc2, this.sub, this.partial, this.lfo]) {
      try { o.stop(now); } catch { /* already stopped */ }
      o.disconnect();
    }
    this.voice.disconnect();
    this.filter.disconnect();
    this.panner.disconnect();
    this.partialGain.disconnect();
    this.lfoDepth.disconnect();
  }

  setPosition(x: number, y: number, z: number): void {
    const t = this.ctx.currentTime;
    const p = this.panner;
    if (p.positionX) {
      p.positionX.setTargetAtTime(x, t, 0.04);
      p.positionY.setTargetAtTime(y, t, 0.04);
      p.positionZ.setTargetAtTime(z, t, 0.04);
    } else {
      (p as unknown as { setPosition(x: number, y: number, z: number): void }).setPosition(x, y, z);
    }
  }

  /** level in [0,1]: persistent volume (twist-controlled). */
  setLevel(level: number): void {
    const t = this.ctx.currentTime;
    this.voice.gain.setTargetAtTime(level * this.voiceLevelMax, t, 0.08);
  }

  /** grab in [0,1]: opens the filter and brings in the partial while held. */
  setGrab(grab: number, pinch: number): void {
    const t = this.ctx.currentTime;
    const cutoff = this._baseCutoff + grab * this._baseCutoff * 4.5 + pinch * this._baseCutoff * 0.8;
    this.filter.frequency.setTargetAtTime(cutoff, t, 0.06);
    this.filter.Q.setTargetAtTime(6 + grab * 4, t, 0.1);
    this.partialGain.gain.setTargetAtTime(grab * 0.18, t, 0.08);
  }
}

export class SpatialDrone {
  ctx: AudioContext | null;
  started: boolean;
  orbVoices: OrbVoice[];
  master!: GainNode;
  fingerVoices!: FingerVoice[];
  fingerNotes!: string[];
  pianoReady: boolean;
  private _fundamentals?: number[];

  constructor() {
    this.ctx = null;
    this.started = false;
    this.orbVoices = [];
    this.pianoReady = false;
  }

  /** Configure the orb voices' fundamentals before start(). */
  configure(fundamentals: number[]): void {
    this._fundamentals = fundamentals;
  }

  async start(): Promise<void> {
    if (this.started) return;
    const Ctor: typeof AudioContext =
      window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new Ctor();
    this.ctx = ctx;

    // Listener follows the Three.js camera (z=4, looking -z).
    const listener = ctx.listener;
    if (listener.forwardX) {
      listener.forwardX.value = 0; listener.forwardY.value = 0; listener.forwardZ.value = -1;
      listener.upX.value = 0; listener.upY.value = 1; listener.upZ.value = 0;
      listener.positionX.value = 0; listener.positionY.value = 0; listener.positionZ.value = 4;
    } else {
      const l = listener as unknown as {
        setOrientation(fx: number, fy: number, fz: number, ux: number, uy: number, uz: number): void;
        setPosition(x: number, y: number, z: number): void;
      };
      l.setOrientation(0, 0, -1, 0, 1, 0);
      l.setPosition(0, 0, 4);
    }

    // Master.
    this.master = ctx.createGain();
    this.master.gain.value = 0;
    this.master.connect(ctx.destination);

    const now = ctx.currentTime;

    // Build one OrbVoice per configured fundamental.
    const fundamentals = this._fundamentals ?? [110];
    for (const f of fundamentals) {
      const v = new OrbVoice(ctx, this.master, f);
      v.start(now);
      this.orbVoices.push(v);
    }

    // ─── Fingertip piano keys ──────────────────────────────────────
    // Each finger maps to a piano note. Notes are triggered by leading-edge
    // motion in main.ts (not by sustained activity), so the hand is silent
    // unless the user actively flicks a finger.
    //
    // Each fingertip gets its own SplendidGrandPiano instance routed to its
    // own panner via the constructor-level `destination` — smplr's supported
    // per-instrument routing. To avoid 5× the sample download, we share a
    // SampleLoader AND construct the pianos serially: the first triggers the
    // fetch, then the remaining four hit the loader's warm URL cache and
    // initialize without network I/O. Constructing them in parallel would
    // race all 5 against an empty cache and fetch the sample pack 5 times.
    const fingerNotes = ['E4', 'A4', 'C#5', 'E5', 'A5']; // A major across two octaves
    this.fingerNotes = fingerNotes;
    const sharedLoader = SampleLoader(ctx);

    const makeFingerVoice = (note: string): FingerVoice => {
      const panner = ctx.createPanner();
      panner.panningModel = 'HRTF';
      panner.distanceModel = 'inverse';
      panner.refDistance = 3.0;
      panner.maxDistance = 20;
      panner.rolloffFactor = 0.15;
      panner.connect(this.master);

      // Per-voice destination gain — the sampler writes notes into this node.
      // Kept well below 1.0 so piano strikes sit underneath the orb hums
      // rather than dominating the mix.
      const dest = ctx.createGain();
      dest.gain.value = 0.32;
      dest.connect(panner);

      const piano = new SplendidGrandPiano(ctx, {
        decayTime: 0.5,
        destination: dest,
        loader: sharedLoader,
      });

      return { panner, dest, piano, note };
    };

    // Eagerly build the first voice so the (slow) network fetch starts now;
    // expose all five slots up front so index lookups in triggerFingertip
    // are stable. Slots fill in as their pianos finish initializing.
    this.fingerVoices = new Array(fingerNotes.length);
    this.fingerVoices[0] = makeFingerVoice(fingerNotes[0]);
    this.pianoReady = false;

    this.fingerVoices[0].piano.load.then(async () => {
      // Cache is warm — building the rest is effectively synchronous.
      for (let i = 1; i < fingerNotes.length; i++) {
        this.fingerVoices[i] = makeFingerVoice(fingerNotes[i]);
      }
      await Promise.all(this.fingerVoices.slice(1).map((v) => v.piano.load));
      this.pianoReady = true;
      if (import.meta.env.DEV) console.log('[audio] piano samples loaded');
    });

    this.master.gain.setValueAtTime(0, now);
    this.master.gain.linearRampToValueAtTime(0.45, now + 1.5);

    this.started = true;
  }

  /** Drive a single orb's voice. */
  setOrbState(index: number, pos: PointLike, level: number, grab: number, pinch: number): void {
    if (!this.started) return;
    const v = this.orbVoices[index];
    if (!v) return;
    v.setPosition(pos.x, pos.y, pos.z);
    v.setLevel(level);
    v.setGrab(grab, pinch);
  }

  /**
   * Synthesized "tick" — bandpass-filtered noise burst played through the
   * orb's own panner, so the click sounds like it came from the orb when its
   * volume crossed zero.
   */
  triggerClick(orbIndex: number): void {
    if (!this.started || !this.ctx) return;
    const v = this.orbVoices[orbIndex];
    if (!v) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;

    // Generate ~70ms of noise on the fly. Cheap and avoids holding a buffer.
    const dur = 0.07;
    const buf = ctx.createBuffer(1, Math.floor(ctx.sampleRate * dur), ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1);

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1600;
    bp.Q.value = 2.2;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0, now);
    env.gain.linearRampToValueAtTime(2.2, now + 0.002);
    env.gain.exponentialRampToValueAtTime(0.001, now + dur);

    // Bypass the orb's distance attenuation so the click is clearly audible
    // regardless of where the orb sits — route past the panner straight to
    // master (panning still happens for the orb voice itself, not the click).
    src.connect(bp);
    bp.connect(env);
    env.connect(this.master);
    src.start(now);
    src.stop(now + dur + 0.01);
  }

  /** Move one fingertip's panner. Called every frame. */
  setFingertipPosition(index: number, pos: PointLike | null): void {
    if (!this.started || !this.ctx) return;
    const v = this.fingerVoices[index];
    if (!v || !pos) return;
    const t = this.ctx.currentTime;
    if (v.panner.positionX) {
      v.panner.positionX.setTargetAtTime(pos.x, t, 0.03);
      v.panner.positionY.setTargetAtTime(pos.y, t, 0.03);
      v.panner.positionZ.setTargetAtTime(pos.z, t, 0.03);
    } else {
      (v.panner as unknown as { setPosition(x: number, y: number, z: number): void }).setPosition(pos.x, pos.y, pos.z);
    }
  }

  /**
   * Strike one fingertip's piano key. velocity in [0..1] maps to note loudness.
   * Called on leading-edge motion crossings in main.ts, not every frame.
   */
  triggerFingertip(index: number, velocity: number): void {
    if (!this.started || !this.pianoReady) return;
    const v = this.fingerVoices[index];
    if (!v) return;
    // smplr velocity is MIDI 1..127. Quieter range (30..80) for a subtle
    // ping rather than a percussive strike.
    const midiVel = Math.max(20, Math.min(80, Math.round(30 + velocity * 50)));
    v.piano.start({ note: v.note, velocity: midiVel });
  }

  setPresence(present: boolean): void {
    if (!this.started || !this.ctx) return;
    const t = this.ctx.currentTime;
    this.master.gain.setTargetAtTime(present ? 0.6 : 0.35, t, 0.5);
  }

  /** Stop all sources and close the AudioContext. Safe to call before start(). */
  dispose(): void {
    for (const v of this.orbVoices) v.dispose();
    this.orbVoices = [];
    if (this.fingerVoices) {
      for (const fv of this.fingerVoices) {
        if (!fv) continue;
        try { fv.piano.dispose(); } catch { /* not loaded yet */ }
        fv.dest.disconnect();
        fv.panner.disconnect();
      }
      this.fingerVoices = [];
    }
    if (this.master) {
      try { this.master.disconnect(); } catch { /* not connected */ }
    }
    if (this.ctx && this.ctx.state !== 'closed') {
      void this.ctx.close();
    }
    this.ctx = null;
    this.started = false;
    this.pianoReady = false;
  }
}
