import type { MachineClass } from '../types/acoustic';

/**
 * Deterministic Mulberry32 PRNG for reproducible acoustic synthesis and ML splits.
 */
export function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Synthesizes realistic urban rotating machinery acoustic signals matching
 * the spectral and temporal profiles of UrbanSound8K machinery classes.
 */
export function synthesizeMachineSignal(
  machineClass: MachineClass,
  options?: {
    sampleRate?: number;
    durationSec?: number;
    seed?: number;
  },
): { samples: Float32Array; sampleRate: number; durationSec: number } {
  const sampleRate = options?.sampleRate ?? 22050;
  const durationSec = options?.durationSec ?? 2.5;
  const seed = options?.seed ?? 1001;
  const rand = createPrng(seed);
  const numSamples = Math.floor(sampleRate * durationSec);
  const samples = new Float32Array(numSamples);

  const gaussianNoise = () => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  if (machineClass === 'engine_idling') {
    // Low fundamental (55..95 Hz) + rich low harmonics + combustion chug AM (8..13 Hz) + low-passed rumble
    const f0 = 58 + rand() * 32;
    const chugFreq = 8.5 + rand() * 4.5;
    const gain = 0.34 + rand() * 0.14;
    let lpState = 0;
    const lpAlpha = 0.08 + rand() * 0.05;

    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const chugEnv = 0.78 + 0.22 * Math.sin(2 * Math.PI * chugFreq * t);
      const jitter = 1 + 0.015 * Math.sin(2 * Math.PI * 1.3 * t);
      const harmonic =
        0.52 * Math.sin(2 * Math.PI * f0 * jitter * t) +
        0.34 * Math.sin(2 * Math.PI * f0 * 2 * jitter * t + 0.4) +
        0.21 * Math.sin(2 * Math.PI * f0 * 3 * jitter * t + 1.1) +
        0.13 * Math.sin(2 * Math.PI * f0 * 4 * jitter * t + 2.0) +
        0.07 * Math.sin(2 * Math.PI * f0 * 6 * jitter * t);

      const white = gaussianNoise();
      lpState = lpState + lpAlpha * (white - lpState);
      samples[i] = gain * (chugEnv * harmonic + 0.55 * lpState);
    }
  } else if (machineClass === 'drilling') {
    // High-speed rotational motor whine (950..2200 Hz) + harmonics + high-freq friction noise (2500..6500 Hz)
    const fMotor = 1050 + rand() * 950;
    const wobbleRate = 2.5 + rand() * 4.0;
    const wobbleDepth = 45 + rand() * 80;
    const gain = 0.32 + rand() * 0.14;
    let phase1 = 0;
    let phase2 = 0;
    let hpPrevIn = 0;
    let hpPrevOut = 0;

    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const instFreq = fMotor + wobbleDepth * Math.sin(2 * Math.PI * wobbleRate * t);
      phase1 += (2 * Math.PI * instFreq) / sampleRate;
      phase2 += (2 * Math.PI * instFreq * 2.01) / sampleRate;

      const motorTone =
        0.48 * Math.sin(phase1) +
        0.28 * Math.sin(phase2 + 0.6) +
        0.16 * Math.sin(phase1 * 3.0) +
        0.10 * Math.sin(2 * Math.PI * (fMotor * 0.25) * t);

      // High-pass filtered metallic cutting grit
      const white = gaussianNoise();
      const hp = 0.72 * (hpPrevOut + white - hpPrevIn);
      hpPrevIn = white;
      hpPrevOut = hp;

      const loadMod = 0.85 + 0.15 * Math.sin(2 * Math.PI * 1.8 * t);
      samples[i] = gain * loadMod * (motorTone + 0.42 * hp);
    }
  } else if (machineClass === 'air_conditioner') {
    // Very steady broadband airflow (band-limited pink/brown) + 100/120 Hz compressor hum + 400..1100 Hz duct resonance
    const humFreq = rand() > 0.5 ? 100 : 120;
    const ductFreq = 420 + rand() * 480;
    const gain = 0.26 + rand() * 0.10;
    let lp1 = 0;
    let lp2 = 0;
    const alpha1 = 0.24 + rand() * 0.12;
    const alpha2 = 0.16 + rand() * 0.08;

    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const white = gaussianNoise();
      lp1 = lp1 + alpha1 * (white - lp1);
      lp2 = lp2 + alpha2 * (lp1 - lp2);
      const airflow = lp1 * 0.65 + (lp1 - lp2) * 0.85;

      const hum =
        0.22 * Math.sin(2 * Math.PI * humFreq * t) +
        0.12 * Math.sin(2 * Math.PI * humFreq * 2 * t + 0.5) +
        0.09 * Math.sin(2 * Math.PI * ductFreq * t);

      samples[i] = gain * (airflow * 0.9 + hum);
    }
  } else if (machineClass === 'jackhammer') {
    // Rapid percussive pneumatic impacts (11..18 Hz) with sharp decay bursts & strong temporal RMS variance
    const strikeRate = 11.5 + rand() * 6.0;
    const strikePeriod = sampleRate / strikeRate;
    const decayRate = 45 + rand() * 35;
    const carrier1 = 420 + rand() * 380;
    const carrier2 = 1650 + rand() * 1100;
    const gain = 0.48 + rand() * 0.16;

    // Intermittent burst pattern (active hammering + brief pause cycles) to amplify real impulsive variance
    const burstCycle = 0.75 + rand() * 0.35;

    let lp = 0;
    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const inStrike = (i % strikePeriod) / sampleRate;
      const burstGate = Math.sin(2 * Math.PI * (t / burstCycle)) > -0.35 ? 1.0 : 0.14;
      const impactEnv = Math.exp(-decayRate * inStrike) * burstGate;

      const white = gaussianNoise();
      lp = lp + 0.38 * (white - lp);

      const impactBody =
        0.55 * lp +
        0.35 * Math.sin(2 * Math.PI * carrier1 * t) +
        0.22 * Math.sin(2 * Math.PI * carrier2 * t);

      // Background pneumatic exhaust hiss
      const hiss = 0.05 * white;
      samples[i] = gain * (impactEnv * impactBody + hiss);
    }
  } else {
    // ambient_urban: quiet, diffuse urban background rumble (1/f noise, low RMS)
    const gain = 0.055 + rand() * 0.035;
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const white = gaussianNoise();
      b0 = 0.997 * b0 + white * 0.029;
      b1 = 0.985 * b1 + white * 0.032;
      b2 = 0.95 * b2 + white * 0.048;
      const pink = b0 + b1 + b2 + white * 0.06;
      const swell = 0.8 + 0.2 * Math.sin(2 * Math.PI * 0.45 * t);
      samples[i] = gain * swell * pink;
    }
  }

  // Smooth fade in/out (20ms) to avoid click transients
  const fadeSamples = Math.min(Math.floor(sampleRate * 0.02), Math.floor(numSamples / 10));
  for (let i = 0; i < fadeSamples; i++) {
    const f = i / fadeSamples;
    samples[i] *= f;
    samples[numSamples - 1 - i] *= f;
  }

  // Soft clip safety
  for (let i = 0; i < numSamples; i++) {
    samples[i] = Math.max(-0.98, Math.min(0.98, samples[i]));
  }

  return { samples, sampleRate, durationSec };
}
