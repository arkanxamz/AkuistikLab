import { V2_FEATURE_COUNT, type MicCalibrationSample, type PredictionResult } from '../types/acoustic';

const MIC_CALIBRATION_STORAGE_KEY = 'acousticlab_mic_calibration_v2_48feat';

/**
 * Physical scale denominators for each of the 48 V2 features so Hz-scale features
 * (rolloff50, rolloff85, rolloff95, centroid, bandwidth, dominant_freq) do not numerically overwhelm
 * log10 band energies, flatness, flux, crest factor, RMS, ZCR, rms_cv, and rms_p90_p50.
 */
export const FEATURE_48_SCALES: readonly number[] = [
  // Means [0..22]
  4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, // [0..11] 12 log10 band energies (~ -8..0)
  11025, 11025, 11025, 11025, 11025, 11025, // [12..17] rolloff50, rolloff85, rolloff95, centroid, bandwidth, dominant_freq (Hz)
  1, // [18] flatness
  0.5, // [19] flux
  10, // [20] crest factor
  1, // [21] frame rms
  0.5, // [22] zcr
  // Population Stds [23..45]
  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  5500, 5500, 5500, 5500, 5500, 5500,
  0.5,
  0.25,
  5,
  0.5,
  0.25,
  // Global envelope stats [46..47]
  1, // [46] rms_cv
  3, // [47] rms_p90_p50
];

/**
 * Computes scale-normalized cosine similarity in [0, 1] between two 48-element acoustic feature vectors.
 */
export function scaledCosineSimilarity(vecA: number[], vecB: number[]): number {
  const len = Math.min(vecA.length, vecB.length, FEATURE_48_SCALES.length);
  if (len === 0) return 0;

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < len; i++) {
    const scale = FEATURE_48_SCALES[i] || 1;
    const a = (vecA[i] ?? 0) / scale;
    const b = (vecB[i] ?? 0) / scale;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom <= 1e-12) return 0;
  return Math.max(0, Math.min(1, dot / denom));
}

/**
 * Combines Random Forest class probabilities with Cosine Similarity against locally stored
 * room-microphone calibration samples so real-world microphone acoustics adapt accurately.
 */
export function fusePredictionWithMicCalibration(
  rfPrediction: PredictionResult,
  featureVector48: number[],
  calibrationSamples: MicCalibrationSample[],
): PredictionResult {
  const classes =
    rfPrediction.classesOrder.length > 0
      ? rfPrediction.classesOrder
      : Object.keys(rfPrediction.probabilities);

  const relevantSamples = calibrationSamples.filter(
    (s) =>
      Array.isArray(s.featureVector48) &&
      s.featureVector48.length === V2_FEATURE_COUNT &&
      classes.includes(s.label),
  );

  if (relevantSamples.length === 0 || classes.length === 0) {
    return {
      ...rfPrediction,
      calibrationApplied: false,
      calibrationWeightPct: 0,
      bestCalibrationSimilarity: 0,
      calibrationSampleCount: relevantSamples.length,
    };
  }

  // Group similarities by class (use top-3 mean similarity per class for robustness against outliers)
  const simsByClass = new Map<string, number[]>();
  for (const sample of relevantSamples) {
    const sim = scaledCosineSimilarity(featureVector48, sample.featureVector48);
    const list = simsByClass.get(sample.label) ?? [];
    list.push(sim);
    simsByClass.set(sample.label, list);
  }

  const classSim = new Map<string, number>();
  let bestSim = 0;
  for (const [cls, list] of simsByClass.entries()) {
    list.sort((a, b) => b - a);
    const topK = list.slice(0, Math.min(3, list.length));
    const avgTopK = topK.reduce((acc, v) => acc + v, 0) / topK.length;
    classSim.set(cls, avgTopK);
    if (avgTopK > bestSim) bestSim = avgTopK;
  }

  const calibratedClassCount = classSim.size;
  const fusedProbs: Record<string, number> = {};
  let appliedWeight = 0;

  if (calibratedClassCount >= 2) {
    const temperature = 0.08;
    const expScores = new Map<string, number>();
    let expSum = 0;

    for (const cls of classes) {
      if (classSim.has(cls)) {
        const score = Math.exp((classSim.get(cls)! - bestSim) / temperature);
        expScores.set(cls, score);
        expSum += score;
      } else {
        expScores.set(cls, 0);
      }
    }

    const simGate = Math.max(0, Math.min(1, (bestSim - 0.55) / 0.4));
    const maxWeight = Math.min(0.6, 0.3 + 0.05 * relevantSamples.length);
    appliedWeight = maxWeight * simGate;

    let total = 0;
    for (const cls of classes) {
      const rfP = (rfPrediction.probabilities[cls] ?? 0) / 100;
      const calP = expSum > 0 ? (expScores.get(cls) ?? 0) / expSum : 0;
      const combined = (1 - appliedWeight) * rfP + appliedWeight * calP;
      fusedProbs[cls] = combined;
      total += combined;
    }

    for (const cls of classes) {
      fusedProbs[cls] = total > 0 ? Number(((fusedProbs[cls] / total) * 100).toFixed(2)) : 0;
    }
  } else {
    const [onlyCls, onlySim] = Array.from(classSim.entries())[0];
    if (onlySim >= 0.78) {
      appliedWeight = Math.min(0.5, ((onlySim - 0.75) / 0.25) * 0.5);
      let total = 0;
      for (const cls of classes) {
        const rfP = (rfPrediction.probabilities[cls] ?? 0) / 100;
        const combined =
          cls === onlyCls ? (1 - appliedWeight) * rfP + appliedWeight * 1.0 : (1 - appliedWeight) * rfP;
        fusedProbs[cls] = combined;
        total += combined;
      }
      for (const cls of classes) {
        fusedProbs[cls] = total > 0 ? Number(((fusedProbs[cls] / total) * 100).toFixed(2)) : 0;
      }
    } else {
      for (const cls of classes) {
        fusedProbs[cls] = rfPrediction.probabilities[cls] ?? 0;
      }
    }
  }

  let bestClass = classes[0];
  let bestProb = -1;
  for (const cls of classes) {
    const p = fusedProbs[cls] ?? 0;
    if (p > bestProb) {
      bestProb = p;
      bestClass = cls;
    }
  }

  return {
    ...rfPrediction,
    predictedClass: bestClass,
    confidencePct: Number(bestProb.toFixed(2)),
    probabilities: fusedProbs,
    calibrationApplied: appliedWeight > 0.01,
    calibrationWeightPct: Number((appliedWeight * 100).toFixed(1)),
    bestCalibrationSimilarity: Number((bestSim * 100).toFixed(1)),
    calibrationSampleCount: relevantSamples.length,
  };
}

export function loadMicCalibrationSamples(): MicCalibrationSample[] {
  try {
    const raw = localStorage.getItem(MIC_CALIBRATION_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (s): s is MicCalibrationSample =>
        Boolean(s) &&
        typeof s.id === 'string' &&
        typeof s.label === 'string' &&
        Array.isArray(s.featureVector48) &&
        s.featureVector48.length === V2_FEATURE_COUNT,
    );
  } catch {
    return [];
  }
}

export function saveMicCalibrationSamples(samples: MicCalibrationSample[]): void {
  try {
    localStorage.setItem(MIC_CALIBRATION_STORAGE_KEY, JSON.stringify(samples));
  } catch {
    // Ignore storage quota issues
  }
}
