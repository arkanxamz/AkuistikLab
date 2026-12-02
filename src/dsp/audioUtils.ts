import type { WavValidationInfo } from '../types/acoustic';

export const TARGET_SAMPLE_RATE = 22050;
export const MAX_AUDIO_DURATION_SEC = 4.0;
export const SEGMENT_STEP_SEC = 0.25;
export const MAX_AUDIO_SAMPLES = 88200; // 4.0 * 22050
export const SILENCE_PEAK_THRESHOLD = 0.005;

/**
 * Selects the 4.0-second window with the highest RMS energy (sliding every 0.25s)
 * when the audio signal exceeds 4.0 seconds. Matches Python Colab V2 preprocessing.
 */
export function selectHighestEnergySegment(
  samples: Float32Array,
  sampleRate: number = TARGET_SAMPLE_RATE,
  windowSec: number = MAX_AUDIO_DURATION_SEC,
  stepSec: number = SEGMENT_STEP_SEC,
): {
  samples: Float32Array;
  startSample: number;
  startSec: number;
  wasCropped: boolean;
} {
  const winLen = Math.max(1, Math.floor(windowSec * sampleRate));
  if (samples.length <= winLen) {
    return {
      samples,
      startSample: 0,
      startSec: 0,
      wasCropped: false,
    };
  }

  const stepLen = Math.max(1, Math.floor(stepSec * sampleRate));

  // Prefix sum of squared amplitudes for exact O(N) RMS evaluation across all windows
  const prefixSq = new Float64Array(samples.length + 1);
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    prefixSq[i + 1] = prefixSq[i] + v * v;
  }

  let bestStart = 0;
  let bestEnergy = -1;
  const maxStart = samples.length - winLen;

  for (let start = 0; start <= maxStart; start += stepLen) {
    const energy = prefixSq[start + winLen] - prefixSq[start];
    if (energy > bestEnergy) {
      bestEnergy = energy;
      bestStart = start;
    }
  }

  // Also check trailing window if maxStart is not an exact multiple of stepLen
  if (maxStart % stepLen !== 0) {
    const tailEnergy = prefixSq[samples.length] - prefixSq[maxStart];
    if (tailEnergy > bestEnergy) {
      bestEnergy = tailEnergy;
      bestStart = maxStart;
    }
  }

  return {
    samples: samples.slice(bestStart, bestStart + winLen),
    startSample: bestStart,
    startSec: bestStart / sampleRate,
    wasCropped: true,
  };
}

/**
 * Parses a RIFF/WAVE header from an ArrayBuffer and validates format metadata.
 */
export function parseWavHeader(buffer: ArrayBuffer): WavValidationInfo {
  const fileSizeBytes = buffer.byteLength;
  const warnings: string[] = [];

  if (fileSizeBytes < 44) {
    return {
      isValid: false,
      isNativeWav: false,
      formatLabel: 'Tidak valid',
      sampleRate: 0,
      resampledRate: TARGET_SAMPLE_RATE,
      channels: 0,
      bitDepth: 0,
      durationSec: 0,
      analyzedDurationSec: 0,
      totalSamples: 0,
      fileSizeBytes,
      warnings,
      error: 'Ukuran file terlalu kecil untuk header WAV (< 44 byte).',
    };
  }

  const view = new DataView(buffer);
  const readStr = (offset: number, len: number) => {
    let out = '';
    for (let i = 0; i < len; i++) {
      out += String.fromCharCode(view.getUint8(offset + i));
    }
    return out;
  };

  const riff = readStr(0, 4);
  const wave = readStr(8, 4);

  if (riff !== 'RIFF' || wave !== 'WAVE') {
    return {
      isValid: false,
      isNativeWav: false,
      formatLabel: 'Non-WAV',
      sampleRate: 0,
      resampledRate: TARGET_SAMPLE_RATE,
      channels: 0,
      bitDepth: 0,
      durationSec: 0,
      analyzedDurationSec: 0,
      totalSamples: 0,
      fileSizeBytes,
      warnings: ['File bukan container RIFF/WAVE standar. Akan dicoba dekode & resample via Web Audio API.'],
    };
  }

  let offset = 12;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitDepth = 0;
  let dataSize = 0;
  let foundFmt = false;
  let foundData = false;

  while (offset + 8 <= fileSizeBytes) {
    const chunkId = readStr(offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const nextOffset = offset + 8 + chunkSize + (chunkSize % 2);

    if (chunkId === 'fmt ' && offset + 24 <= fileSizeBytes) {
      audioFormat = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitDepth = view.getUint16(offset + 22, true);
      foundFmt = true;
    } else if (chunkId === 'data') {
      dataSize = Math.min(chunkSize, fileSizeBytes - (offset + 8));
      foundData = true;
    }

    if (nextOffset <= offset) break;
    offset = nextOffset;
  }

  if (!foundFmt || !foundData || sampleRate <= 0 || channels <= 0 || bitDepth <= 0) {
    return {
      isValid: false,
      isNativeWav: true,
      formatLabel: 'WAV Rusak',
      sampleRate,
      resampledRate: TARGET_SAMPLE_RATE,
      channels,
      bitDepth,
      durationSec: 0,
      analyzedDurationSec: 0,
      totalSamples: 0,
      fileSizeBytes,
      warnings,
      error: 'Chunk fmt atau data WAV tidak ditemukan atau bernilai nol.',
    };
  }

  const bytesPerSample = bitDepth / 8;
  const totalSamples = Math.floor(dataSize / (channels * bytesPerSample));
  const durationSec = totalSamples / sampleRate;
  const analyzedDurationSec = Math.min(durationSec, MAX_AUDIO_DURATION_SEC);

  const formatLabel =
    audioFormat === 1
      ? `WAV PCM ${bitDepth}-bit`
      : audioFormat === 3
        ? `WAV IEEE Float ${bitDepth}-bit`
        : `WAV Format #${audioFormat}`;

  if (durationSec > MAX_AUDIO_DURATION_SEC) {
    warnings.push(
      `Durasi > 4,0 dtk (${durationSec.toFixed(2)} dtk); sistem mengambil segmen 4,00 detik dengan energi RMS tertinggi (geser 0,25 dtk).`,
    );
  }
  if (sampleRate !== TARGET_SAMPLE_RATE) {
    warnings.push(`Diresample otomatis dari ${sampleRate.toLocaleString('id-ID')} Hz ke 22.050 Hz Mono.`);
  } else if (channels > 1) {
    warnings.push(`Audio ${channels}-channel dikonversi otomatis ke Mono 22.050 Hz.`);
  }

  return {
    isValid: true,
    isNativeWav: true,
    formatLabel,
    sampleRate,
    resampledRate: TARGET_SAMPLE_RATE,
    channels,
    bitDepth,
    durationSec,
    analyzedDurationSec,
    totalSamples,
    fileSizeBytes,
    warnings,
  };
}

/**
 * Encodes mono Float32Array samples (-1..1) into a standard 16-bit PCM WAV ArrayBuffer.
 */
export function encodeWav16Bit(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const blockAlign = numChannels * (bitsPerSample / 8);
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let pos = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(pos, int16, true);
    pos += 2;
  }

  return buffer;
}

/**
 * Resamples any decoded AudioBuffer in the browser to 22,050 Hz Mono using OfflineAudioContext,
 * then selects the 4.0-second segment with highest RMS energy (step 0.25s) if duration > 4.0s.
 */
export async function resampleAudioBufferTo22050Mono(
  sourceBuffer: AudioBuffer,
  maxDurationSec: number = MAX_AUDIO_DURATION_SEC,
): Promise<{ samples: Float32Array; sampleRate: number; durationSec: number; segmentStartSec: number }> {
  // Cap rendering at 120s for browser memory safety while scanning full typical recordings
  const renderDuration = Math.min(sourceBuffer.duration, 120);
  const targetLength = Math.max(1, Math.ceil(renderDuration * TARGET_SAMPLE_RATE));

  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext: typeof OfflineAudioContext }).webkitOfflineAudioContext;

  const offlineCtx = new OfflineCtx(1, targetLength, TARGET_SAMPLE_RATE);
  const srcNode = offlineCtx.createBufferSource();
  srcNode.buffer = sourceBuffer;
  srcNode.connect(offlineCtx.destination);
  srcNode.start(0, 0, renderDuration);

  const rendered = await offlineCtx.startRendering();
  const fullMono = new Float32Array(rendered.getChannelData(0));
  const best = selectHighestEnergySegment(fullMono, TARGET_SAMPLE_RATE, maxDurationSec, SEGMENT_STEP_SEC);

  return {
    samples: best.samples,
    sampleRate: TARGET_SAMPLE_RATE,
    durationSec: best.samples.length / TARGET_SAMPLE_RATE,
    segmentStartSec: best.startSec,
  };
}

/**
 * Resamples a raw mono Float32Array from an arbitrary sample rate (e.g., Live Mic 44.1/48 kHz)
 * to 22,050 Hz Mono via OfflineAudioContext, then selects the highest-RMS 4.0s segment (step 0.25s).
 */
export async function resampleMonoFloat32To22050(
  samples: Float32Array,
  sourceSampleRate: number,
  maxDurationSec: number = MAX_AUDIO_DURATION_SEC,
): Promise<{ samples: Float32Array; sampleRate: number; durationSec: number; segmentStartSec: number }> {
  if (sourceSampleRate === TARGET_SAMPLE_RATE) {
    const best = selectHighestEnergySegment(samples, TARGET_SAMPLE_RATE, maxDurationSec, SEGMENT_STEP_SEC);
    return {
      samples: new Float32Array(best.samples),
      sampleRate: TARGET_SAMPLE_RATE,
      durationSec: best.samples.length / TARGET_SAMPLE_RATE,
      segmentStartSec: best.startSec,
    };
  }

  const rawDuration = Math.min(samples.length / sourceSampleRate, 120);
  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext: typeof OfflineAudioContext }).webkitOfflineAudioContext;

  const targetLength = Math.max(1, Math.ceil(rawDuration * TARGET_SAMPLE_RATE));
  const offlineCtx = new OfflineCtx(1, targetLength, TARGET_SAMPLE_RATE);
  const sourceLength = Math.min(samples.length, Math.ceil(rawDuration * sourceSampleRate));
  const tempBuffer = offlineCtx.createBuffer(1, sourceLength, sourceSampleRate);
  tempBuffer.getChannelData(0).set(samples.subarray(0, sourceLength));

  const srcNode = offlineCtx.createBufferSource();
  srcNode.buffer = tempBuffer;
  srcNode.connect(offlineCtx.destination);
  srcNode.start(0);

  const rendered = await offlineCtx.startRendering();
  const fullMono = new Float32Array(rendered.getChannelData(0));
  const best = selectHighestEnergySegment(fullMono, TARGET_SAMPLE_RATE, maxDurationSec, SEGMENT_STEP_SEC);

  return {
    samples: best.samples,
    sampleRate: TARGET_SAMPLE_RATE,
    durationSec: best.samples.length / TARGET_SAMPLE_RATE,
    segmentStartSec: best.startSec,
  };
}

/**
 * Mandatory V2 preprocessing step matching Python Colab V2:
 * 1. Mixes multi-channel input to mono (if needed) and selects the 4.0s highest-RMS window (step 0.25s) if > 4.0s.
 * 2. Removes DC offset: x[i] -= mean.
 * 3. Evaluates Silence Gate: if peak < 0.005 -> flags isSilent = true.
 * 4. Applies exact Peak Normalization: x[i] /= peak.
 */
export function preprocessSignalWithSilenceGate(
  channelBuffers: Float32Array[],
  sampleRate: number = TARGET_SAMPLE_RATE,
): {
  monoDcRemoved: Float32Array;
  monoNormalized: Float32Array;
  segmentStartSec: number;
  peakAmplitude: number;
  rawRms: number;
  isSilent: boolean;
  silenceReason?: string;
} {
  if (channelBuffers.length === 0 || channelBuffers[0].length === 0) {
    return {
      monoDcRemoved: new Float32Array(0),
      monoNormalized: new Float32Array(0),
      segmentStartSec: 0,
      peakAmplitude: 0,
      rawRms: 0,
      isSilent: true,
      silenceReason: 'Sinyal terlalu lemah / hening (buffer audio kosong).',
    };
  }

  const numChannels = channelBuffers.length;
  const fullLen = channelBuffers[0].length;
  let monoFull: Float32Array;
  if (numChannels === 1) {
    monoFull = channelBuffers[0];
  } else {
    monoFull = new Float32Array(fullLen);
    for (let i = 0; i < fullLen; i++) {
      let val = 0;
      for (let c = 0; c < numChannels; c++) {
        val += channelBuffers[c][i] || 0;
      }
      monoFull[i] = val / numChannels;
    }
  }

  // Step 0: If duration > 4.0s, pick highest-RMS 4.0s segment (step 0.25s)
  const seg = selectHighestEnergySegment(monoFull, sampleRate, MAX_AUDIO_DURATION_SEC, SEGMENT_STEP_SEC);
  const segLen = seg.samples.length;
  const mono = new Float32Array(segLen);

  let sum = 0;
  for (let i = 0; i < segLen; i++) {
    const val = seg.samples[i];
    mono[i] = val;
    sum += val;
  }

  // Step 1: DC offset removal (x[i] -= mean)
  const mean = sum / segLen;
  let peak = 0;
  let sqSum = 0;
  for (let i = 0; i < segLen; i++) {
    const centered = mono[i] - mean;
    mono[i] = centered;
    const abs = Math.abs(centered);
    if (abs > peak) peak = abs;
    sqSum += centered * centered;
  }

  const rawRms = Math.sqrt(sqSum / segLen);

  // Step 2: Silence Gate (peak < 0.005)
  if (peak < SILENCE_PEAK_THRESHOLD) {
    return {
      monoDcRemoved: mono,
      monoNormalized: new Float32Array(mono),
      segmentStartSec: seg.startSec,
      peakAmplitude: peak,
      rawRms,
      isSilent: true,
      silenceReason: `Sinyal terlalu lemah / hening (peak ${peak.toFixed(5)} < ${SILENCE_PEAK_THRESHOLD}).`,
    };
  }

  // Step 3: Exact Peak Normalization (x[i] /= peak)
  const monoNormalized = new Float32Array(segLen);
  for (let i = 0; i < segLen; i++) {
    monoNormalized[i] = mono[i] / peak;
  }

  return {
    monoDcRemoved: mono,
    monoNormalized,
    segmentStartSec: seg.startSec,
    peakAmplitude: peak,
    rawRms,
    isSilent: false,
  };
}

/**
 * Formats byte sizes cleanly in metric notation.
 */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
