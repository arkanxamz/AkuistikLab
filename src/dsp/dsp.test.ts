import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeSignalDSP,
  computePowerRolloff,
  computeRfftMagnitude,
  createHannWindow,
  FFT_ENERGY_BANDS_12,
  HOP_LENGTH,
  linearPercentile,
  N_FFT,
} from './fft';
import {
  encodeWav16Bit,
  MAX_AUDIO_SAMPLES,
  parseWavHeader,
  preprocessSignalWithSilenceGate,
  selectHighestEnergySegment,
  SILENCE_PEAK_THRESHOLD,
  TARGET_SAMPLE_RATE,
} from './audioUtils';
import { synthesizeMachineSignal } from './synthesizer';

describe('DSP Core — 48-Feature V2 UrbanSound8K Pipeline & Silence Gate', () => {
  it('extracts exact 48-feature V2 vector on pure 440 Hz sinusoid at 22,050 Hz', () => {
    const sampleRate = TARGET_SAMPLE_RATE;
    const freqHz = 440;
    const len = sampleRate; // 1.0 sec
    const signal = new Float32Array(len);
    for (let n = 0; n < len; n++) {
      signal[n] = 0.6 * Math.sin((2 * Math.PI * freqHz * n) / sampleRate);
    }

    const dsp = analyzeSignalDSP(signal, sampleRate);
    assert.equal(dsp.isSilent, false);
    assert.equal(dsp.frameSize, N_FFT);
    assert.equal(dsp.hopSize, HOP_LENGTH);
    assert.equal(dsp.featureVector48.length, 48);
    assert.equal(FFT_ENERGY_BANDS_12.length, 12);

    const binRes = sampleRate / N_FFT; // ~10.7666 Hz
    // [17] Dominant Frequency
    assert.ok(
      Math.abs(dsp.featureVector48[17] - freqHz) <= binRes * 1.1,
      `Expected dominant freq ~${freqHz} Hz, got ${dsp.featureVector48[17]}`,
    );
    assert.equal(dsp.featureVector48[17], dsp.features.dominantFreqMean);

    // 440 Hz sits squarely in band #3: [300, 500) -> log10(~1.0 + 1e-8) ~= 0
    assert.ok(
      dsp.featureVector48[3] > -0.1 && dsp.featureVector48[3] <= 0.001,
      `Expected log10 band 300-500 Hz near 0, got ${dsp.featureVector48[3]}`,
    );
    // Out-of-band energy should be much lower (negative log10)
    assert.ok(
      dsp.featureVector48[10] < -3.0,
      `Expected high band 5500-7800 Hz log10 < -3, got ${dsp.featureVector48[10]}`,
    );

    // [12] Rolloff 50% <= [13] Rolloff 85% <= [14] Rolloff 95%
    assert.ok(dsp.featureVector48[12] <= dsp.featureVector48[13]);
    assert.ok(dsp.featureVector48[13] <= dsp.featureVector48[14]);
    assert.equal(dsp.featureVector48[13], dsp.features.rolloff85Mean);

    // [16] Spectral Bandwidth >= 0 and narrow for pure sine
    assert.ok(dsp.featureVector48[16] >= 0 && dsp.featureVector48[16] < 100);

    // [18] Spectral Flatness very low for pure tone
    assert.ok(
      dsp.featureVector48[18] >= 0 && dsp.featureVector48[18] < 0.05,
      `Expected low flatness for pure tone, got ${dsp.featureVector48[18]}`,
    );

    // [20] Frame Crest Factor of a sine wave is ~sqrt(2) ~= 1.4142
    assert.ok(
      Math.abs(dsp.featureVector48[20] - Math.SQRT2) < 0.05,
      `Expected sine crest factor ~1.414, got ${dsp.featureVector48[20]}`,
    );

    // [21] Frame RMS of peak-normalized sine wave is ~1/sqrt(2) ~= 0.7071
    assert.ok(
      Math.abs(dsp.featureVector48[21] - Math.SQRT1_2) < 0.02,
      `Expected normalized sine RMS ~0.707, got ${dsp.featureVector48[21]}`,
    );
    assert.equal(dsp.featureVector48[21], dsp.features.rmsMean);

    // [46] rms_cv near 0 for steady sine, [47] rms_p90_p50 near 1.0
    assert.ok(dsp.featureVector48[46] >= 0 && dsp.featureVector48[46] < 0.05);
    assert.ok(Math.abs(dsp.featureVector48[47] - 1.0) < 0.05);
  });

  it('selects the highest-RMS 4.0s segment (step 0.25s) when audio exceeds 4.0 seconds', () => {
    const sampleRate = TARGET_SAMPLE_RATE;
    // 7.0 seconds total: quiet background everywhere, loud burst at 2.0s..6.0s
    const totalLen = sampleRate * 7;
    const sig = new Float32Array(totalLen);
    for (let i = 0; i < totalLen; i++) {
      sig[i] = 0.02 * Math.sin((2 * Math.PI * 200 * i) / sampleRate);
    }
    const burstStart = Math.floor(2.0 * sampleRate);
    const burstEnd = Math.floor(6.0 * sampleRate);
    for (let i = burstStart; i < burstEnd; i++) {
      sig[i] = 0.9 * Math.sin((2 * Math.PI * 800 * i) / sampleRate);
    }

    const seg = selectHighestEnergySegment(sig, sampleRate, 4.0, 0.25);
    assert.equal(seg.wasCropped, true);
    assert.equal(seg.samples.length, MAX_AUDIO_SAMPLES);
    assert.ok(
      Math.abs(seg.startSec - 2.0) <= 0.26,
      `Expected highest-energy segment to start near 2.0s, got ${seg.startSec}s`,
    );

    // Passing full 7s audio directly into analyzeSignalDSP should automatically crop to the 800 Hz burst
    const dsp = analyzeSignalDSP(sig, sampleRate);
    assert.equal(dsp.isSilent, false);
    assert.ok(Math.abs(dsp.durationSec - 4.0) < 0.01);
    assert.ok(Math.abs(dsp.segmentStartSec - 2.0) <= 0.26);
    assert.ok(
      Math.abs(dsp.features.dominantFreqMean - 800) < 25,
      `Expected dominant freq from loud burst ~800 Hz, got ${dsp.features.dominantFreqMean}`,
    );
  });

  it('computes linear percentile identically to numpy.percentile', () => {
    const arr = [10, 20, 30, 40, 50];
    assert.equal(linearPercentile(arr, 0), 10);
    assert.equal(linearPercentile(arr, 50), 30);
    assert.equal(linearPercentile(arr, 90), 46); // pos = 0.9 * 4 = 3.6 -> 40*0.4 + 50*0.6 = 46
    assert.equal(linearPercentile(arr, 100), 50);
    assert.equal(linearPercentile([42], 90), 42);
  });

  it('triggers Silence Gate on quiet or DC-only signals (peak < 0.005)', () => {
    const sampleRate = TARGET_SAMPLE_RATE;
    // Constant DC offset 0.5 -> after DC removal, peak = 0
    const dcOnly = new Float32Array(sampleRate).fill(0.5);
    const dspDc = analyzeSignalDSP(dcOnly, sampleRate);
    assert.equal(dspDc.isSilent, true);
    assert.ok(dspDc.silenceReason?.includes('Sinyal terlalu lemah / hening'));
    assert.equal(dspDc.activeFrames, 0);
    assert.equal(dspDc.featureVector48.length, 48);

    // Very weak sine wave: peak = 0.003 < 0.005
    const weak = new Float32Array(sampleRate);
    for (let i = 0; i < weak.length; i++) {
      weak[i] = 0.003 * Math.sin((2 * Math.PI * 300 * i) / sampleRate);
    }
    const dspWeak = analyzeSignalDSP(weak, sampleRate);
    assert.equal(dspWeak.isSilent, true);
    assert.ok(dspWeak.peakAmplitude < SILENCE_PEAK_THRESHOLD);
  });

  it('performs exact DC removal and peak normalization (max abs === 1.0)', () => {
    const raw = new Float32Array(4096);
    for (let i = 0; i < raw.length; i++) {
      raw[i] = 0.25 + 0.1 * Math.sin((2 * Math.PI * 500 * i) / TARGET_SAMPLE_RATE);
    }
    const pre = preprocessSignalWithSilenceGate([raw], TARGET_SAMPLE_RATE);
    assert.equal(pre.isSilent, false);
    let maxAbs = 0;
    let sum = 0;
    for (let i = 0; i < pre.monoNormalized.length; i++) {
      sum += pre.monoNormalized[i];
      if (Math.abs(pre.monoNormalized[i]) > maxAbs) maxAbs = Math.abs(pre.monoNormalized[i]);
    }
    assert.ok(Math.abs(sum / pre.monoNormalized.length) < 1e-5, 'DC mean should be ~0');
    assert.ok(Math.abs(maxAbs - 1.0) < 1e-6, `Expected peak === 1.0, got ${maxAbs}`);
  });

  it('filters inactive silent trailing frames via active frame gate (frameRms >= 0.05 * maxFrameRms)', () => {
    const sampleRate = TARGET_SAMPLE_RATE;
    const sig = new Float32Array(sampleRate * 2);
    const activeLen = Math.floor(sampleRate * 0.5);
    for (let i = 0; i < activeLen; i++) {
      sig[i] = 0.8 * Math.sin((2 * Math.PI * 1000 * i) / sampleRate);
    }
    const dsp = analyzeSignalDSP(sig, sampleRate);
    assert.equal(dsp.isSilent, false);
    assert.ok(dsp.totalFrames > 30);
    assert.ok(
      dsp.activeFrames < dsp.totalFrames / 2,
      `Expected silent frames filtered out: active=${dsp.activeFrames}, total=${dsp.totalFrames}`,
    );
  });

  it('enforces exact 48-feature mathematical bounds & Hann window properties', () => {
    const hann = createHannWindow(N_FFT);
    assert.equal(hann.length, N_FFT);
    assert.ok(Math.abs(hann[0]) < 1e-6);
    assert.ok(Math.abs(hann[N_FFT - 1]) < 1e-6);
    assert.ok(Math.abs(hann[N_FFT / 2] - 1.0) < 1e-3);

    const synth = synthesizeMachineSignal('drilling', { sampleRate: TARGET_SAMPLE_RATE, durationSec: 1.0, seed: 77 });
    const dsp = analyzeSignalDSP(synth.samples, TARGET_SAMPLE_RATE);

    assert.equal(dsp.featureVector48.length, 48);
    for (let i = 0; i < 48; i++) {
      assert.ok(Number.isFinite(dsp.featureVector48[i]), `Feature[${i}] must be finite`);
    }
    // 12 log10 band energies in [-8, 0.001]
    for (let b = 0; b < 12; b++) {
      assert.ok(
        dsp.featureVector48[b] >= -8.001 && dsp.featureVector48[b] <= 0.001,
        `Band[${b}] log10 expected in [-8, 0], got ${dsp.featureVector48[b]}`,
      );
    }
    // Rolloff 50% <= Rolloff 85% <= Rolloff 95%
    assert.ok(dsp.featureVector48[12] <= dsp.featureVector48[13]);
    assert.ok(dsp.featureVector48[13] <= dsp.featureVector48[14]);
    // Spectral Flatness in [0, 1]
    assert.ok(dsp.featureVector48[18] >= 0 && dsp.featureVector48[18] <= 1.0001);
    // Spectral Flux >= 0
    assert.ok(dsp.featureVector48[19] >= 0);
    // Crest Factor >= 1
    assert.ok(dsp.featureVector48[20] >= 1.0);
    // All 23 population stds >= 0
    for (let i = 23; i < 46; i++) {
      assert.ok(dsp.featureVector48[i] >= 0, `Std[${i}] must be >= 0`);
    }
    // rms_cv >= 0, rms_p90_p50 >= 1
    assert.ok(dsp.featureVector48[46] >= 0);
    assert.ok(dsp.featureVector48[47] >= 0.99);
  });

  it('computes power rolloff thresholds (50%, 85%, 95%) accurately', () => {
    const freqs = new Float32Array([0, 100, 200, 300, 400]);
    const power = new Float32Array([0, 10, 40, 40, 10]); // total = 100; cum = [0, 10, 50, 90, 100]
    assert.equal(computePowerRolloff(power, freqs, 100, 0.50), 200);
    assert.equal(computePowerRolloff(power, freqs, 100, 0.85), 300);
    assert.equal(computePowerRolloff(power, freqs, 100, 0.95), 400);

    const frame = new Float32Array(256);
    frame[0] = 1;
    const rfft = computeRfftMagnitude(frame);
    assert.equal(rfft.length, 129);
    assert.ok(Math.abs(rfft[0] - 1) < 1e-5);
  });

  it('round-trips 16-bit PCM WAV encoding and RIFF header parsing', () => {
    const sampleRate = TARGET_SAMPLE_RATE;
    const synth = synthesizeMachineSignal('engine_idling', { sampleRate, durationSec: 0.5, seed: 99 });
    const wavBuf = encodeWav16Bit(synth.samples, sampleRate);
    const info = parseWavHeader(wavBuf);

    assert.equal(info.isValid, true);
    assert.equal(info.isNativeWav, true);
    assert.equal(info.sampleRate, sampleRate);
    assert.equal(info.resampledRate, TARGET_SAMPLE_RATE);
    assert.equal(info.channels, 1);
    assert.equal(info.bitDepth, 16);
    assert.ok(Math.abs(info.durationSec - 0.5) < 0.01);
  });
});
