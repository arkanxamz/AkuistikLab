import type { AcousticFeatureSummary, DspAnalysisResult } from '../types/acoustic';
import { preprocessSignalWithSilenceGate, TARGET_SAMPLE_RATE } from './audioUtils';

export const N_FFT = 2048;
export const HOP_LENGTH = 1024;

/**
 * Exact 12 FFT frequency bands matching Python Colab V2 (`urbansound8k-rf-v2-48feat`):
 * (lo <= freq && freq < hi), converted to log10(sumPowerInBand / totalP + 1e-8).
 */
export const FFT_ENERGY_BANDS_12: ReadonlyArray<readonly [number, number]> = [
  [20, 80],
  [80, 160],
  [160, 300],
  [300, 500],
  [500, 800],
  [800, 1200],
  [1200, 1800],
  [1800, 2600],
  [2600, 3800],
  [3800, 5500],
  [5500, 7800],
  [7800, 11025],
];

/**
 * Exact Hann window: 0.5 * (1 - Math.cos(2 * Math.PI * n / (N_FFT - 1)))
 */
export function createHannWindow(size: number = N_FFT): Float32Array {
  const win = new Float32Array(size);
  const denom = size - 1;
  for (let n = 0; n < size; n++) {
    win[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / denom));
  }
  return win;
}

/**
 * Linear interpolation percentile identical to `numpy.percentile(sorted, p)`.
 * Expects `sorted` to be sorted in ascending order.
 */
export function linearPercentile(sorted: number[] | Float64Array, p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const clampedP = Math.max(0, Math.min(100, p));
  const pos = (clampedP / 100) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * In-place iterative Cooley-Tukey Radix-2 FFT (unnormalized, without dividing by N).
 * `re` and `im` must have equal power-of-2 length.
 */
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) !== 0) {
    throw new Error(`FFT size must be a power of 2, received ${n}`);
  }

  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      const ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  // Butterfly stages
  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const angleStep = (-2 * Math.PI) / size;
    const wStepRe = Math.cos(angleStep);
    const wStepIm = Math.sin(angleStep);

    for (let i = 0; i < n; i += size) {
      let wRe = 1;
      let wIm = 0;
      for (let k = 0; k < halfSize; k++) {
        const evenIdx = i + k;
        const oddIdx = evenIdx + halfSize;
        const oddRe = re[oddIdx] * wRe - im[oddIdx] * wIm;
        const oddIm = re[oddIdx] * wIm + im[oddIdx] * wRe;

        re[oddIdx] = re[evenIdx] - oddRe;
        im[oddIdx] = im[evenIdx] - oddIm;
        re[evenIdx] += oddRe;
        im[evenIdx] += oddIm;

        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }
}

/**
 * Computes single-sided magnitude spectrum (bins 0..N/2) matching numpy.abs(numpy.fft.rfft(frame)).
 */
export function computeRfftMagnitude(frame: Float32Array): Float32Array {
  const n = frame.length;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  re.set(frame);
  fftRadix2(re, im);

  const half = (n >> 1) + 1;
  const mag = new Float32Array(half);
  for (let k = 0; k < half; k++) {
    mag[k] = Math.hypot(re[k], im[k]);
  }
  return mag;
}

/**
 * Computes Spectral Rolloff frequency (first freq[k] where cumulative power >= threshold * totalP).
 */
export function computePowerRolloff(
  power: Float32Array,
  freqs: Float32Array,
  totalP: number,
  threshold: number,
): number {
  const target = threshold * totalP;
  let cumulative = 0;
  for (let k = 0; k < power.length; k++) {
    cumulative += power[k];
    if (cumulative >= target) {
      return freqs[k];
    }
  }
  return freqs[freqs.length - 1];
}

/**
 * Runs the exact UrbanSound8K V2 (`urbansound8k-rf-v2-48feat`) 48-feature DSP pipeline:
 * - If > 4.0s, picks highest-RMS 4.0s segment (step 0.25s)
 * - DC offset removal, Silence Gate (peak < 0.005), exact Peak Normalization (x /= peak)
 * - Framing: N_FFT = 2048, HOP = 1024 (50% overlap), Hann window
 * - Active frame filtering: frameRms >= 0.05 * maxFrameRms
 * - 23 exact per-frame features -> 48-element vector:
 *   [0..22] means, [23..45] population stds (ddof=0), [46] rms_cv, [47] rms_p90_p50
 * - Also computes waveform preview, averaged FFT spectrum (dB), and spectrogram matrix for HiDPI charts.
 */
export function analyzeSignalDSP(
  mono22050Input: Float32Array,
  sampleRate: number = TARGET_SAMPLE_RATE,
): DspAnalysisResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const pre = preprocessSignalWithSilenceGate([mono22050Input], sampleRate);

  const durationSec = pre.monoDcRemoved.length / sampleRate;
  const halfBins = (N_FFT >> 1) + 1; // 1025 bins: 0..1024
  const freqs = new Float32Array(halfBins);
  for (let k = 0; k < halfBins; k++) {
    freqs[k] = (k * sampleRate) / N_FFT;
  }

  // Downsample waveform preview for HiDPI canvas (use DC-removed raw if silent so user sees flat line)
  const waveformSource = pre.isSilent ? pre.monoDcRemoved : pre.monoNormalized;
  const previewLen = Math.min(1600, waveformSource.length);
  const waveformPreview = new Float32Array(previewLen);
  if (waveformSource.length <= previewLen) {
    waveformPreview.set(waveformSource);
  } else if (previewLen > 0) {
    const stride = waveformSource.length / previewLen;
    for (let i = 0; i < previewLen; i++) {
      const start = Math.floor(i * stride);
      const end = Math.max(start + 1, Math.floor((i + 1) * stride));
      let extrema = 0;
      for (let k = start; k < end && k < waveformSource.length; k++) {
        if (Math.abs(waveformSource[k]) > Math.abs(extrema)) {
          extrema = waveformSource[k];
        }
      }
      waveformPreview[i] = extrema;
    }
  }

  const spectrogramMaxFreqHz = Math.min(8000, sampleRate / 2);

  // If Silence Gate tripped, return cleanly without forcing feature classification
  if (pre.isSilent) {
    const empty48 = new Array<number>(48).fill(0);
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      sampleRate,
      durationSec,
      segmentStartSec: pre.segmentStartSec,
      frameSize: N_FFT,
      hopSize: HOP_LENGTH,
      totalFrames: 0,
      activeFrames: 0,
      isSilent: true,
      silenceReason: pre.silenceReason,
      peakAmplitude: pre.peakAmplitude,
      rawRms: pre.rawRms,
      waveformPreview,
      avgSpectrumFreqs: freqs,
      avgSpectrumDb: new Float32Array(halfBins).fill(-80),
      avgSpectrumMag: new Float32Array(halfBins),
      spectrogramDb: [],
      spectrogramMaxFreqHz,
      featureVector48: empty48,
      features: {
        bandEnergiesMean: new Array(12).fill(-8),
        rolloff50Mean: 0,
        rolloff50Std: 0,
        rolloff85Mean: 0,
        rolloff85Std: 0,
        rolloff95Mean: 0,
        rolloff95Std: 0,
        centroidMean: 0,
        centroidStd: 0,
        bandwidthMean: 0,
        bandwidthStd: 0,
        dominantFreqMean: 0,
        dominantFreqStd: 0,
        flatnessMean: 0,
        flatnessStd: 0,
        fluxMean: 0,
        fluxStd: 0,
        crestFactorMean: 0,
        crestFactorStd: 0,
        rmsMean: 0,
        rmsStd: 0,
        zcrMean: 0,
        zcrStd: 0,
        rmsCv: 0,
        rmsP90P50: 0,
      },
      processingTimeMs: Math.max(0.1, t1 - t0),
    };
  }

  const x = pre.monoNormalized;
  const totalSamples = x.length;
  const hann = createHannWindow(N_FFT);

  // Slice frames (N_FFT = 2048, HOP = 1024)
  const frameStarts: number[] = [];
  if (totalSamples < N_FFT) {
    frameStarts.push(0);
  } else {
    for (let start = 0; start + N_FFT <= totalSamples; start += HOP_LENGTH) {
      frameStarts.push(start);
    }
  }

  // Pass 1: compute frameRms for each frame & find maxFrameRms
  const allFrameRms = new Float64Array(frameStarts.length);
  let maxFrameRms = 0;
  for (let fIdx = 0; fIdx < frameStarts.length; fIdx++) {
    const start = frameStarts[fIdx];
    let sqSum = 0;
    for (let i = 0; i < N_FFT; i++) {
      const s = start + i < totalSamples ? x[start + i] : 0;
      sqSum += s * s;
    }
    const rms = Math.sqrt(sqSum / N_FFT);
    allFrameRms[fIdx] = rms;
    if (rms > maxFrameRms) maxFrameRms = rms;
  }

  // Active frame threshold: frameRms >= 0.05 * maxFrameRms
  const rmsGate = 0.05 * maxFrameRms;
  const activeIndices: number[] = [];
  for (let fIdx = 0; fIdx < frameStarts.length; fIdx++) {
    if (allFrameRms[fIdx] >= rmsGate) {
      activeIndices.push(fIdx);
    }
  }
  if (activeIndices.length === 0) {
    activeIndices.push(0);
  }

  // Precompute 12 frequency band bin membership strictly matching Python: (lo <= freq) & (freq < hi)
  const bandBinIndices: number[][] = FFT_ENERGY_BANDS_12.map(([lo, hi]) => {
    const bins: number[] = [];
    for (let k = 0; k < halfBins; k++) {
      const fk = freqs[k];
      if (fk >= lo && fk < hi) {
        bins.push(k);
      }
    }
    return bins;
  });

  // Buffers for FFT & visualization
  const fr = new Float32Array(N_FFT);
  const re = new Float32Array(N_FFT);
  const im = new Float32Array(N_FFT);
  const mag = new Float32Array(halfBins);
  const power = new Float32Array(halfBins);
  const normMag = new Float32Array(halfBins);
  let prevNormMag: Float32Array | null = null;

  const avgMagAccum = new Float64Array(halfBins);
  const rawSpectrogramFrames: Float32Array[] = [];
  const binHz = sampleRate / N_FFT;
  const maxSpecBin = Math.min(halfBins - 1, Math.ceil(spectrogramMaxFreqHz / binHz));
  const targetSpecBins = 128;

  // Store 23 features per active frame
  const activeCount = activeIndices.length;
  const perFrameMatrix: Float64Array[] = Array.from({ length: 23 }, () => new Float64Array(activeCount));
  const activeRmsList: number[] = new Array<number>(activeCount);
  const activeIndexSet = new Set(activeIndices);

  let activeCursor = 0;

  for (let fIdx = 0; fIdx < frameStarts.length; fIdx++) {
    const start = frameStarts[fIdx];
    const isActive = activeIndexSet.has(fIdx);

    // Fill unwindowed frame & windowed FFT real input
    let frameMaxAbs = 0;
    for (let i = 0; i < N_FFT; i++) {
      const s = start + i < totalSamples ? x[start + i] : 0;
      fr[i] = s;
      const absS = Math.abs(s);
      if (absS > frameMaxAbs) frameMaxAbs = absS;
      re[i] = s * hann[i];
      im[i] = 0;
    }

    fftRadix2(re, im);

    let totalP = 1e-12;
    let sumMag = 0;
    let weightedFreqMag = 0;
    let maxMagVal = -1;
    let argMaxBin = 1;
    let logPowerSum = 0;
    let powerNonDcSum = 0;

    for (let k = 0; k < halfBins; k++) {
      const m = Math.hypot(re[k], im[k]);
      const p = m * m;
      mag[k] = m;
      power[k] = p;
      totalP += p;
      sumMag += m;
      weightedFreqMag += freqs[k] * m;

      if (k >= 1) {
        if (m > maxMagVal) {
          maxMagVal = m;
          argMaxBin = k;
        }
        const pEps = p + 1e-12;
        logPowerSum += Math.log(pEps);
        powerNonDcSum += pEps;
      }
    }

    // Collect spectrogram column across all chronological frames for continuous timeline view
    const specCol = new Float32Array(targetSpecBins);
    const specScale = 2 / N_FFT;
    for (let b = 0; b < targetSpecBins; b++) {
      const binStart = Math.floor((b / targetSpecBins) * maxSpecBin);
      const binEnd = Math.max(binStart + 1, Math.floor(((b + 1) / targetSpecBins) * maxSpecBin));
      let maxVal = 0;
      for (let k = binStart; k < binEnd && k <= maxSpecBin; k++) {
        const scaledM = mag[k] * specScale;
        if (scaledM > maxVal) maxVal = scaledM;
      }
      specCol[b] = 20 * Math.log10(maxVal + 1e-6);
    }
    rawSpectrogramFrames.push(specCol);

    if (!isActive) continue;

    // Accumulate active-frame average magnitude spectrum for FFT plot
    for (let k = 0; k < halfBins; k++) {
      avgMagAccum[k] += mag[k];
    }

    // [0..11] 12 Log-dB FFT Band Energy: Math.log10(sumPowerInBand / totalP + 1e-8)
    for (let b = 0; b < 12; b++) {
      const bins = bandBinIndices[b];
      let bandP = 0;
      for (let j = 0; j < bins.length; j++) {
        bandP += power[bins[j]];
      }
      perFrameMatrix[b][activeCursor] = Math.log10(bandP / totalP + 1e-8);
    }

    // [12] Spectral Rolloff 50% (Hz)
    perFrameMatrix[12][activeCursor] = computePowerRolloff(power, freqs, totalP, 0.50);

    // [13] Spectral Rolloff 85% (Hz)
    perFrameMatrix[13][activeCursor] = computePowerRolloff(power, freqs, totalP, 0.85);

    // [14] Spectral Rolloff 95% (Hz)
    perFrameMatrix[14][activeCursor] = computePowerRolloff(power, freqs, totalP, 0.95);

    // [15] Spectral Centroid (Hz): sum(freq * mag) / (sum(mag) + 1e-12)
    const centroid = weightedFreqMag / (sumMag + 1e-12);
    perFrameMatrix[15][activeCursor] = centroid;

    // [16] Spectral Bandwidth (Hz): sqrt(sum(((freq - centroid) ** 2) * power) / totalP)
    let bwAccum = 0;
    for (let k = 0; k < halfBins; k++) {
      const diff = freqs[k] - centroid;
      bwAccum += diff * diff * power[k];
    }
    perFrameMatrix[16][activeCursor] = Math.sqrt(bwAccum / totalP);

    // [17] Dominant Frequency (Hz): freq[argmax(mag[1..1024])]
    perFrameMatrix[17][activeCursor] = freqs[argMaxBin];

    // [18] Spectral Flatness: exp(mean(ln(power[1..1024] + 1e-12))) / mean(power[1..1024] + 1e-12)
    const nonDcCount = halfBins - 1; // 1024
    const geoMean = Math.exp(logPowerSum / nonDcCount);
    const arithMean = powerNonDcSum / nonDcCount;
    perFrameMatrix[18][activeCursor] = geoMean / arithMean;

    // [19] Spectral Flux: L2-norm of normMag(t) - normMag(t-1), 0 on first active frame
    const magDenom = sumMag + 1e-12;
    for (let k = 0; k < halfBins; k++) {
      normMag[k] = mag[k] / magDenom;
    }
    let flux = 0;
    if (prevNormMag !== null) {
      let sqDiff = 0;
      for (let k = 0; k < halfBins; k++) {
        const diff = normMag[k] - prevNormMag[k];
        sqDiff += diff * diff;
      }
      flux = Math.sqrt(sqDiff);
    }
    prevNormMag = new Float32Array(normMag);
    perFrameMatrix[19][activeCursor] = flux;

    // [20] Frame Crest Factor: max(|fr|) / (frameRms + 1e-12)
    const frameRms = allFrameRms[fIdx];
    perFrameMatrix[20][activeCursor] = frameMaxAbs / (frameRms + 1e-12);

    // [21] Frame RMS (normalized signal)
    perFrameMatrix[21][activeCursor] = frameRms;
    activeRmsList[activeCursor] = frameRms;

    // [22] Zero-Crossing Rate: count(fr[i-1] * fr[i] < 0) / (N_FFT - 1)
    let zcCount = 0;
    for (let i = 1; i < N_FFT; i++) {
      if (fr[i - 1] * fr[i] < 0) {
        zcCount++;
      }
    }
    perFrameMatrix[22][activeCursor] = zcCount / (N_FFT - 1);

    activeCursor++;
  }

  // Aggregate 48-feature vector:
  // [0..22]: 23 means
  // [23..45]: 23 population stds (ddof=0, divisor N)
  // [46]: rms_cv = std(activeRms, ddof=0) / (mean(activeRms) + 1e-12)
  // [47]: rms_p90_p50 = percentile(sortedActiveRms, 90) / (percentile(sortedActiveRms, 50) + 1e-12)
  const featureVector48 = new Array<number>(48).fill(0);
  for (let featIdx = 0; featIdx < 23; featIdx++) {
    const col = perFrameMatrix[featIdx];
    let sum = 0;
    for (let i = 0; i < activeCount; i++) {
      sum += col[i];
    }
    const mean = sum / activeCount;

    let sqDev = 0;
    for (let i = 0; i < activeCount; i++) {
      const d = col[i] - mean;
      sqDev += d * d;
    }
    const popStd = Math.sqrt(sqDev / activeCount);

    featureVector48[featIdx] = mean;
    featureVector48[23 + featIdx] = popStd;
  }

  const rmsMean = featureVector48[21];
  const rmsStd = featureVector48[44]; // 23 + 21
  featureVector48[46] = rmsStd / (rmsMean + 1e-12);

  const sortedActiveRms = [...activeRmsList].sort((a, b) => a - b);
  const p90 = linearPercentile(sortedActiveRms, 90);
  const p50 = linearPercentile(sortedActiveRms, 50);
  featureVector48[47] = p90 / (p50 + 1e-12);

  // Downsample spectrogram time columns to <= 160 for crisp HiDPI rendering
  let spectrogramDb = rawSpectrogramFrames;
  const maxCols = 160;
  if (rawSpectrogramFrames.length > maxCols) {
    spectrogramDb = [];
    for (let c = 0; c < maxCols; c++) {
      const idx = Math.floor((c / maxCols) * rawSpectrogramFrames.length);
      spectrogramDb.push(rawSpectrogramFrames[idx]);
    }
  }

  // Average FFT magnitude & dB spectrum for plotting
  const avgSpectrumMag = new Float32Array(halfBins);
  const avgSpectrumDb = new Float32Array(halfBins);
  let maxAvgMag = 1e-9;
  for (let k = 0; k < halfBins; k++) {
    const m = avgMagAccum[k] / activeCount;
    avgSpectrumMag[k] = m;
    if (k > 0 && m > maxAvgMag) maxAvgMag = m;
  }
  for (let k = 0; k < halfBins; k++) {
    const rel = avgSpectrumMag[k] / maxAvgMag;
    avgSpectrumDb[k] = Math.max(-80, 20 * Math.log10(rel + 1e-6));
  }

  const features: AcousticFeatureSummary = {
    bandEnergiesMean: featureVector48.slice(0, 12),
    rolloff50Mean: featureVector48[12],
    rolloff50Std: featureVector48[35],
    rolloff85Mean: featureVector48[13],
    rolloff85Std: featureVector48[36],
    rolloff95Mean: featureVector48[14],
    rolloff95Std: featureVector48[37],
    centroidMean: featureVector48[15],
    centroidStd: featureVector48[38],
    bandwidthMean: featureVector48[16],
    bandwidthStd: featureVector48[39],
    dominantFreqMean: featureVector48[17],
    dominantFreqStd: featureVector48[40],
    flatnessMean: featureVector48[18],
    flatnessStd: featureVector48[41],
    fluxMean: featureVector48[19],
    fluxStd: featureVector48[42],
    crestFactorMean: featureVector48[20],
    crestFactorStd: featureVector48[43],
    rmsMean: featureVector48[21],
    rmsStd: featureVector48[44],
    zcrMean: featureVector48[22],
    zcrStd: featureVector48[45],
    rmsCv: featureVector48[46],
    rmsP90P50: featureVector48[47],
  };

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  return {
    sampleRate,
    durationSec,
    segmentStartSec: pre.segmentStartSec,
    frameSize: N_FFT,
    hopSize: HOP_LENGTH,
    totalFrames: frameStarts.length,
    activeFrames: activeCount,
    isSilent: false,
    peakAmplitude: pre.peakAmplitude,
    rawRms: pre.rawRms,
    waveformPreview,
    avgSpectrumFreqs: freqs,
    avgSpectrumDb,
    avgSpectrumMag,
    spectrogramDb,
    spectrogramMaxFreqHz,
    featureVector48,
    features,
    processingTimeMs: Math.max(0.1, t1 - t0),
  };
}
