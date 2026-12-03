export type MachineClass =
  | 'engine_idling'
  | 'drilling'
  | 'air_conditioner'
  | 'jackhammer'
  | 'non_mesin';

export const MACHINE_CLASSES: MachineClass[] = [
  'engine_idling',
  'drilling',
  'air_conditioner',
  'jackhammer',
  'non_mesin',
];

export function normalizeMachineClass(cls: string): string {
  const trimmed = (cls || '').trim();
  if (trimmed === 'ambient_urban') return 'non_mesin';
  return trimmed || 'non_mesin';
}

export interface MachineClassMeta {
  id: string;
  labelId: string;
  urbanSound8kId: number | null;
  shortDesc: string;
  freqProfile: string;
  accentColor: string;
}

export const MACHINE_CLASS_META: Record<string, MachineClassMeta> = {
  engine_idling: {
    id: 'engine_idling',
    labelId: 'Mesin Stasioner (Engine Idling)',
    urbanSound8kId: 5,
    shortDesc: 'Deru rotasi rendah stabil dengan harmonik pembakaran periodik (50–350 Hz).',
    freqProfile: 'Dominan rendah · Rolloff 400–1100 Hz',
    accentColor: '#4F46E5',
  },
  drilling: {
    id: 'drilling',
    labelId: 'Bor Listrik / Mekanik (Drilling)',
    urbanSound8kId: 4,
    shortDesc: 'Desingan motor putaran tinggi disertai gesekan logam frekuensi tinggi.',
    freqProfile: 'Dominan menengah-tinggi · Rolloff 3200–6000 Hz',
    accentColor: '#F59E0B',
  },
  air_conditioner: {
    id: 'air_conditioner',
    labelId: 'Unit Pendingin Udara (Air Conditioner)',
    urbanSound8kId: 0,
    shortDesc: 'Aliran udara broadband kontinu dan dengung kompresor konstan berenergi stabil.',
    freqProfile: 'Broadband halus · Rolloff 1100–2400 Hz',
    accentColor: '#0EA5E9',
  },
  jackhammer: {
    id: 'jackhammer',
    labelId: 'Palu Pneumatik (Jackhammer)',
    urbanSound8kId: 7,
    shortDesc: 'Impuls perkusif berulang cepat (10–20 Hz) dengan transien lebar berenergi tinggi.',
    freqProfile: 'Impulsif lebar · Rolloff 2400–4800 Hz',
    accentColor: '#10B981',
  },
  non_mesin: {
    id: 'non_mesin',
    labelId: 'Non-Mesin / Lingkungan Perkotaan',
    urbanSound8kId: null,
    shortDesc: 'Suara latar non-mesin (percakapan, lalu lintas jauh, sirene, musik jalanan, atau kebisingan lingkungan).',
    freqProfile: 'Non-mesin · Variasi spektral & amplop dinamis',
    accentColor: '#8B5CF6',
  },
};

export function getClassMeta(className: string): MachineClassMeta {
  const normalized = normalizeMachineClass(className);
  return (
    MACHINE_CLASS_META[normalized] ?? {
      id: normalized,
      labelId: normalized.replace(/_/g, ' '),
      urbanSound8kId: null,
      shortDesc: `Kelas akustik "${normalized}" dari model Random Forest terpasang.`,
      freqProfile: 'Profil spektral 48-fitur FFT (V2)',
      accentColor: '#6366F1',
    }
  );
}

export type InputMethod = 'Upload WAV' | 'Live Mic' | 'Simulasi';

export interface WavValidationInfo {
  isValid: boolean;
  isNativeWav: boolean;
  formatLabel: string;
  sampleRate: number;
  resampledRate: number;
  channels: number;
  bitDepth: number;
  durationSec: number;
  analyzedDurationSec: number;
  totalSamples: number;
  fileSizeBytes: number;
  warnings: string[];
  error?: string;
}

export const V2_MODEL_VERSION = 'urbansound8k-rf-v2-48feat';
export const V2_FEATURE_COUNT = 48;

/**
 * Exact 23 per-frame features matching Python Colab V2 (`urbansound8k-rf-v2-48feat`):
 * - [0..22]: Mean across active frames
 * - [23..45]: Population Std (ddof=0) across active frames
 * - [46]: rms_cv = std(activeRms, ddof=0) / (mean(activeRms) + 1e-12)
 * - [47]: rms_p90_p50 = percentile(sortedActiveRms, 90) / (percentile(sortedActiveRms, 50) + 1e-12)
 */
export const BASE_23_FEATURE_LABELS: Array<{ key: string; label: string; unit: string }> = [
  { key: 'band_20_80', label: 'Band 20–80 Hz (Log)', unit: 'log10' },
  { key: 'band_80_160', label: 'Band 80–160 Hz (Log)', unit: 'log10' },
  { key: 'band_160_300', label: 'Band 160–300 Hz (Log)', unit: 'log10' },
  { key: 'band_300_500', label: 'Band 300–500 Hz (Log)', unit: 'log10' },
  { key: 'band_500_800', label: 'Band 500–800 Hz (Log)', unit: 'log10' },
  { key: 'band_800_1200', label: 'Band 800–1200 Hz (Log)', unit: 'log10' },
  { key: 'band_1200_1800', label: 'Band 1200–1800 Hz (Log)', unit: 'log10' },
  { key: 'band_1800_2600', label: 'Band 1800–2600 Hz (Log)', unit: 'log10' },
  { key: 'band_2600_3800', label: 'Band 2600–3800 Hz (Log)', unit: 'log10' },
  { key: 'band_3800_5500', label: 'Band 3800–5500 Hz (Log)', unit: 'log10' },
  { key: 'band_5500_7800', label: 'Band 5500–7800 Hz (Log)', unit: 'log10' },
  { key: 'band_7800_11025', label: 'Band 7800–11025 Hz (Log)', unit: 'log10' },
  { key: 'rolloff_50', label: 'Spectral Rolloff 50%', unit: 'Hz' },
  { key: 'rolloff_85', label: 'Spectral Rolloff 85%', unit: 'Hz' },
  { key: 'rolloff_95', label: 'Spectral Rolloff 95%', unit: 'Hz' },
  { key: 'centroid', label: 'Spectral Centroid', unit: 'Hz' },
  { key: 'bandwidth', label: 'Spectral Bandwidth', unit: 'Hz' },
  { key: 'dominant_freq', label: 'Dominant Frequency', unit: 'Hz' },
  { key: 'flatness', label: 'Spectral Flatness', unit: 'rasio' },
  { key: 'flux', label: 'Spectral Flux', unit: 'euclid' },
  { key: 'crest_factor', label: 'Frame Crest Factor', unit: 'rasio' },
  { key: 'rms', label: 'Frame RMS', unit: 'norm' },
  { key: 'zcr', label: 'Zero-Crossing Rate', unit: 'rasio' },
];

export const FEATURE_48_NAMES: string[] = [
  ...BASE_23_FEATURE_LABELS.map((f) => `${f.key}_mean`),
  ...BASE_23_FEATURE_LABELS.map((f) => `${f.key}_std`),
  'rms_cv',
  'rms_p90_p50',
];

export const FEATURE_48_LABELS: string[] = [
  ...BASE_23_FEATURE_LABELS.map((f) => `${f.label} (Mean)`),
  ...BASE_23_FEATURE_LABELS.map((f) => `${f.label} (Std)`),
  'RMS Coeff. of Variation (CV)',
  'RMS Ratio P90 / P50',
];

export interface AcousticFeatureSummary {
  bandEnergiesMean: number[]; // length 12 (log10 energy ratios)
  rolloff50Mean: number;
  rolloff50Std: number;
  rolloff85Mean: number;
  rolloff85Std: number;
  rolloff95Mean: number;
  rolloff95Std: number;
  centroidMean: number;
  centroidStd: number;
  bandwidthMean: number;
  bandwidthStd: number;
  dominantFreqMean: number;
  dominantFreqStd: number;
  flatnessMean: number;
  flatnessStd: number;
  fluxMean: number;
  fluxStd: number;
  crestFactorMean: number;
  crestFactorStd: number;
  rmsMean: number;
  rmsStd: number;
  zcrMean: number;
  zcrStd: number;
  rmsCv: number;
  rmsP90P50: number;
}

export interface DspAnalysisResult {
  sampleRate: number; // Always 22050 Hz after preprocessing
  durationSec: number;
  segmentStartSec: number; // Start offset if >4s audio was cropped to highest-RMS 4.0s segment
  frameSize: number; // 2048
  hopSize: number; // 1024
  totalFrames: number;
  activeFrames: number;
  isSilent: boolean;
  silenceReason?: string;
  peakAmplitude: number;
  rawRms: number;
  waveformPreview: Float32Array;
  avgSpectrumFreqs: Float32Array;
  avgSpectrumDb: Float32Array;
  avgSpectrumMag: Float32Array;
  spectrogramDb: Float32Array[];
  spectrogramMaxFreqHz: number;
  featureVector48: number[]; // Exact 48-element V2 vector [23 means, 23 population stds, rms_cv, rms_p90_p50]
  features: AcousticFeatureSummary;
  processingTimeMs: number;
}

export interface PredictionResult {
  predictedClass: string;
  confidencePct: number;
  probabilities: Record<string, number>; // 0..100
  classesOrder: string[];
  modelSource: 'urbansound8k_json' | 'local_rf';
  calibrationApplied?: boolean;
  calibrationWeightPct?: number;
  bestCalibrationSimilarity?: number;
  calibrationSampleCount?: number;
}

export interface MicCalibrationSample {
  id: string;
  label: string;
  featureVector48: number[];
  sourceName: string;
  inputMethod: InputMethod;
  createdAt: string;
}

export type ExternalTreeNode =
  | { f: number; t: number; l: ExternalTreeNode; r: ExternalTreeNode }
  | { p: number[] };

export interface ExternalRfModelJson {
  version?: string;
  feature_count?: number;
  sample_rate?: number;
  n_fft?: number;
  hop_length?: number;
  eval_fold?: number | string;
  classes: string[];
  test_accuracy: number;
  confusion_matrix: number[][];
  train_samples: number;
  test_samples: number;
  trees: ExternalTreeNode[];
  fold?: number | string;
  feature_importances?: number[];
  model_name?: string;
}

export interface StoredExternalModel {
  version: string;
  feature_count: number;
  fileName: string;
  loadedAt: string;
  source?: 'cloud' | 'upload';
  model: ExternalRfModelJson;
}

export interface TrainingSample {
  id: string;
  label: MachineClass;
  featureVector48: number[];
  rolloff85Mean: number;
  source: 'baseline' | 'custom';
  sourceName: string;
  createdAt?: string;
}

export interface ClassMetrics {
  className: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelEvaluation {
  modelSource: 'urbansound8k_json' | 'local_rf';
  modelTitle: string;
  modelVersion?: string;
  featureCount: number;
  sourceFileName?: string;
  classes: string[];
  nTrees: number;
  maxDepth?: number;
  trainRatio?: number;
  totalSamples: number;
  trainCount: number;
  testCount: number;
  customSampleCount: number;
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  confusionMatrix: number[][]; // [actualIdx][predictedIdx]
  perClassMetrics: ClassMetrics[];
  featureImportances: Array<{
    featureIndex: number;
    feature: string;
    label: string;
    importance: number; // 0..1
  }>;
  trainedAt: string;
}

export interface BenchmarkRunResult {
  id: string;
  label: string;
  source: 'cloud_v2' | 'benchmark' | 'manual_local';
  featureCount: number;
  splitLabel: string;
  nTrees: number;
  trainCount: number;
  testCount: number;
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  durationMs: number | null;
  ranAt: string;
}

export type SyncStatus = 'synced' | 'local' | 'failed';

export interface SpreadsheetRow {
  test_id: string;
  timestamp: string;
  source_name: string;
  input_method: InputMethod;
  sample_rate_hz: number;
  duration_sec: number;
  channels: number;
  total_frames: number;
  peak_freq_hz: number;
  spectral_rolloff_hz: number;
  spectral_centroid_hz: number;
  rms_energy: number;
  zcr: number;
  predicted_class: string;
  confidence_pct: number;
  class_probabilities: string;
  notes: string;
}

export interface FlatSheetsPayload {
  timestamp: string;
  source: 'Upload WAV' | 'Rekam Mikrofon' | 'Sample Demo';
  filename: string;
  sampleRate: number;
  durationSec: number;
  spectralRolloffHz: number;
  dominantFreqHz: number;
  rmsEnergy: number;
  predictedClass: string;
  confidence: number;
  verifiedLabel: string;
  notes: string;
}

export interface HistoryRecord extends SpreadsheetRow {
  isoTimestamp?: string;
  verified_label?: string;
  syncStatus: SyncStatus;
  syncError?: string;
  syncedAt?: string;
  probabilitiesMap?: Record<string, number>;
  isSeed?: boolean;
}

export interface SheetsConfig {
  webAppUrl: string;
  autoSync: boolean;
  defaultNotes: string;
  lastTestedAt?: string;
  lastTestOk?: boolean;
}

export type PipelineStageIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6;
