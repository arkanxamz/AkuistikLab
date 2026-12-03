import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioWaveform,
  Cpu,
  FileSpreadsheet,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  X,
  CheckCircle2,
  AlertCircle,
  Info,
} from 'lucide-react';
import {
  V2_FEATURE_COUNT,
  V2_MODEL_VERSION,
  type BenchmarkRunResult,
  type DspAnalysisResult,
  type HistoryRecord,
  type InputMethod,
  type MachineClass,
  type MicCalibrationSample,
  type ModelEvaluation,
  type PipelineStageIndex,
  type PredictionResult,
  type SheetsConfig,
  type StoredExternalModel,
  type TrainingSample,
  type WavValidationInfo,
} from './types/acoustic';
import {
  encodeWav16Bit,
  MAX_AUDIO_DURATION_SEC,
  parseWavHeader,
  resampleAudioBufferTo22050Mono,
  resampleMonoFloat32To22050,
  TARGET_SAMPLE_RATE,
} from './dsp/audioUtils';
import { analyzeSignalDSP } from './dsp/fft';
import { synthesizeMachineSignal } from './dsp/synthesizer';
import { getBaselineDataset } from './ml/seedDataset';
import {
  buildEvaluationFromExternalModel,
  formatActiveModelBadge,
  predictWithExternalModel,
  RandomForestClassifier,
  trainAndEvaluateRandomForest,
  validateExternalRfModelJson,
} from './ml/randomForest';
import {
  fusePredictionWithMicCalibration,
  loadMicCalibrationSamples,
  saveMicCalibrationSamples,
} from './ml/calibrationFusion';
import {
  clearExternalModelFromIdb,
  fetchAndCacheCloudModelV2,
  loadOrAutoRefreshModelV2,
  saveExternalModelToIdb,
} from './services/modelStorage';
import {
  createHistoryRecord,
  DEFAULT_SHEETS_API_URL,
  fetchHistoryFromSheets,
  isValidAppsScriptUrl,
  loadCustomSamples,
  loadHistoryRecords,
  loadSheetsConfig,
  saveCustomSamples,
  saveHistoryRecords,
  saveSheetsConfig,
  syncBatchRecordsToSheets,
  syncSingleRecordToSheets,
} from './services/sheetsService';
import { buildInitialSeedHistory } from './utils/dashboardMetrics';
import { DashboardTab } from './components/DashboardTab';
import { PipelineStepper } from './components/PipelineStepper';
import { AudioInputPanel } from './components/AudioInputPanel';
import { SignalCharts } from './components/SignalCharts';
import { PredictionPanel } from './components/PredictionPanel';
import { ModelEvaluationTab } from './components/ModelEvaluationTab';
import { HistorySyncTab } from './components/HistorySyncTab';
import { SheetsConfigModal } from './components/SheetsConfigModal';

type NavTab = 'dashboard' | 'analysis' | 'history' | 'model';

interface ToastMessage {
  id: number;
  tone: 'success' | 'error' | 'info';
  text: string;
}

const HISTORY_SEEDED_FLAG = 'acousticlab_history_initialized_v2';

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  pageTitle: string;
  icon: typeof LayoutDashboard;
}> = [
  { id: 'dashboard', label: 'Dashboard', pageTitle: 'Beranda Analisis Akustik', icon: LayoutDashboard },
  { id: 'analysis', label: 'Analisis Audio Baru', pageTitle: 'Analisis Audio Baru', icon: SlidersHorizontal },
  { id: 'history', label: 'Riwayat & Log Sheets', pageTitle: 'Riwayat & Log Sheets', icon: FileSpreadsheet },
  { id: 'model', label: 'Model & Dataset', pageTitle: 'Model & Dataset', icon: Cpu },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Persistent config, calibration samples & mic calibration samples
  const [sheetsConfig, setSheetsConfig] = useState<SheetsConfig>(() => loadSheetsConfig());
  const [customSamples, setCustomSamples] = useState<TrainingSample[]>(() => loadCustomSamples());
  const [micCalibrationSamples, setMicCalibrationSamples] = useState<MicCalibrationSample[]>(() =>
    loadMicCalibrationSamples(),
  );
  const [pendingRetrainCount, setPendingRetrainCount] = useState<number>(0);
  const [notes, setNotes] = useState<string>(() => loadSheetsConfig().defaultNotes || '');

  // Local 48-feature ML model state (fallback / local calibration)
  const [nTrees, setNTrees] = useState<number>(25);
  const [trainRatio, setTrainRatio] = useState<number>(0.8);
  const [isRetraining, setIsRetraining] = useState(false);

  const initialModelBundle = useMemo(() => {
    const baseline = getBaselineDataset();
    const storedCustom = loadCustomSamples();
    return trainAndEvaluateRandomForest([...baseline, ...storedCustom], {
      nTrees: 25,
      maxDepth: 8,
      trainRatio: 0.8,
      seed: 2026,
    });
  }, []);

  const [rfModel, setRfModel] = useState<RandomForestClassifier>(() => initialModelBundle.model);
  const [localEvaluation, setLocalEvaluation] = useState<ModelEvaluation>(() => initialModelBundle.evaluation);

  // External UrbanSound8K V2 JSON model (persisted in IndexedDB, auto-refreshed from Cloud if V1/missing)
  const [externalModel, setExternalModel] = useState<StoredExternalModel | null>(null);
  const [activeInferenceMode, setActiveInferenceMode] = useState<'external' | 'local'>('external');
  const [isLoadingCloudModel, setIsLoadingCloudModel] = useState<boolean>(false);
  const [hasRetrainedLocalWhileExternal, setHasRetrainedLocalWhileExternal] = useState<boolean>(false);

  // Real experiment benchmark runs (15/25/45 trees & manual retrain results)
  const [benchmarkRuns, setBenchmarkRuns] = useState<BenchmarkRunResult[]>([]);
  const [isBenchmarkRunning, setIsBenchmarkRunning] = useState<boolean>(false);

  const isExternalActive = activeInferenceMode === 'external' && externalModel !== null;

  const activeEvaluation = useMemo<ModelEvaluation>(() => {
    if (isExternalActive && externalModel) {
      return buildEvaluationFromExternalModel(externalModel, customSamples.length);
    }
    return localEvaluation;
  }, [isExternalActive, externalModel, localEvaluation, customSamples.length]);

  const runInference = useCallback(
    (
      featureVector48: number[],
      calOverride?: MicCalibrationSample[],
      modeOverride?: 'external' | 'local',
      modelOverride?: RandomForestClassifier,
    ): PredictionResult => {
      const effectiveMode = modeOverride ?? activeInferenceMode;
      const useExternal = effectiveMode === 'external' && externalModel !== null;
      const localModelToUse = modelOverride ?? rfModel;
      const basePred = useExternal
        ? predictWithExternalModel(externalModel.model, featureVector48)
        : localModelToUse.predict(featureVector48);
      const samplesToUse = calOverride ?? micCalibrationSamples;
      return fusePredictionWithMicCalibration(basePred, featureVector48, samplesToUse);
    },
    [activeInferenceMode, externalModel, rfModel, micCalibrationSamples],
  );

  // History state: initialize with real-DSP baseline logs on first launch
  const [history, setHistory] = useState<HistoryRecord[]>(() => {
    const stored = loadHistoryRecords();
    if (stored.length > 0) return stored;
    try {
      if (localStorage.getItem(HISTORY_SEEDED_FLAG) === '1') {
        return [];
      }
      const seeded = buildInitialSeedHistory(initialModelBundle.model);
      localStorage.setItem(HISTORY_SEEDED_FLAG, '1');
      saveHistoryRecords(seeded);
      return seeded;
    } catch {
      return buildInitialSeedHistory(initialModelBundle.model);
    }
  });

  // Current analysis workbench state
  const [pipelineStage, setPipelineStage] = useState<PipelineStageIndex>(0);
  const [isProcessing, setIsProcessing] = useState(false);
  const [sourceName, setSourceName] = useState<string | null>(null);
  const [inputMethodActive, setInputMethodActive] = useState<InputMethod>('Simulasi');
  const [validation, setValidation] = useState<WavValidationInfo | null>(null);
  const [dspResult, setDspResult] = useState<DspAnalysisResult | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [activeTestId, setActiveTestId] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [playbackRatio, setPlaybackRatio] = useState(0);

  // Selected record when inspecting from Dashboard -> History
  const [inspectedTestId, setInspectedTestId] = useState<string | null>(null);

  // Sync & UI state
  const [configModalOpen, setConfigModalOpen] = useState(false);
  const [syncingIds, setSyncingIds] = useState<Set<string>>(new Set());
  const [isBatchSyncing, setIsBatchSyncing] = useState(false);
  const [isPulling, setIsPulling] = useState(false);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const historyRef = useRef<HistoryRecord[]>(history);
  historyRef.current = history;

  const sheetsConfigRef = useRef<SheetsConfig>(sheetsConfig);
  sheetsConfigRef.current = sheetsConfig;

  const simCounterRef = useRef(0);

  const pushToast = useCallback((tone: ToastMessage['tone'], text: string) => {
    const id = Date.now() + Math.floor(Math.random() * 1000);
    setToasts((prev) => [...prev.slice(-2), { id, tone, text }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  // Load persisted V2 model from IndexedDB; automatically discard stale V1 (32-feat) cache and fetch V2 from Cloud
  useEffect(() => {
    let mounted = true;
    const apiUrl = sheetsConfigRef.current.webAppUrl || DEFAULT_SHEETS_API_URL;
    setIsLoadingCloudModel(true);

    loadOrAutoRefreshModelV2(apiUrl)
      .then((res) => {
        if (!mounted) return;
        if (res.stored) {
          setExternalModel(res.stored);
          setActiveInferenceMode('external');
          if (res.invalidatedStaleCache) {
            pushToast(
              'info',
              `Cache model V1 lama dibuang & diperbarui otomatis ke UrbanSound8K V2 (${res.stored.model.trees.length} trees · 48 Fitur).`,
            );
          } else if (res.source === 'cloud_refreshed') {
            pushToast(
              'success',
              `Model UrbanSound8K V2 (${res.stored.model.trees.length} trees · ${(res.stored.model.test_accuracy * 100).toFixed(2)}%) dimuat dari cloud.`,
            );
          }
        } else {
          setActiveInferenceMode('local');
        }
      })
      .finally(() => {
        if (mounted) setIsLoadingCloudModel(false);
      });

    return () => {
      mounted = false;
    };
  }, [pushToast]);

  useEffect(() => {
    saveHistoryRecords(history);
  }, [history]);

  useEffect(() => {
    saveCustomSamples(customSamples);
  }, [customSamples]);

  useEffect(() => {
    saveMicCalibrationSamples(micCalibrationSamples);
  }, [micCalibrationSamples]);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const activeRecord = useMemo(
    () => (activeTestId ? history.find((r) => r.test_id === activeTestId) ?? null : null),
    [history, activeTestId],
  );

  const handleSaveConfig = useCallback(
    (nextConfig: SheetsConfig) => {
      setSheetsConfig(nextConfig);
      saveSheetsConfig(nextConfig);
      if (nextConfig.defaultNotes && !notes) {
        setNotes(nextConfig.defaultNotes);
      }
      pushToast('success', 'Pengaturan URL Apps Script disimpan ke penyimpanan lokal.');
    },
    [notes, pushToast],
  );

  const syncRecordById = useCallback(
    async (record: HistoryRecord) => {
      const cfg = sheetsConfigRef.current;
      if (!isValidAppsScriptUrl(cfg.webAppUrl)) {
        pushToast('info', 'Atur URL Apps Script terlebih dahulu untuk mengirim data ke Google Sheets.');
        setConfigModalOpen(true);
        return;
      }

      setSyncingIds((prev) => new Set(prev).add(record.test_id));
      const res = await syncSingleRecordToSheets(cfg.webAppUrl, record);

      setSyncingIds((prev) => {
        const next = new Set(prev);
        next.delete(record.test_id);
        return next;
      });

      if (res.ok) {
        setHistory((prev) =>
          prev.map((item) =>
            item.test_id === record.test_id
              ? { ...item, syncStatus: 'synced', syncError: undefined, syncedAt: new Date().toISOString() }
              : item,
          ),
        );
        pushToast('success', `Data ${record.test_id} berhasil dicatat ke Google Sheets.`);
      } else {
        setHistory((prev) =>
          prev.map((item) =>
            item.test_id === record.test_id
              ? { ...item, syncStatus: 'failed', syncError: res.error }
              : item,
          ),
        );
        pushToast('error', `${record.test_id} gagal terkirim ke Sheets (aman di lokal): ${res.error}`);
      }
    },
    [pushToast],
  );

  /**
   * Executes the exact 22,050 Hz Mono V2 DSP pipeline (48 features) + Silence Gate + Active Random Forest inference.
   */
  const runFullAnalysisPipeline = useCallback(
    async (params: {
      mono22050Samples: Float32Array;
      validationInfo: WavValidationInfo;
      sourceName: string;
      inputMethod: InputMethod;
      wavBlob: Blob;
    }) => {
      setIsProcessing(true);
      setPipelineStage(1);
      setSourceName(params.sourceName);
      setInputMethodActive(params.inputMethod);
      setValidation(params.validationInfo);
      setPlaybackRatio(0);

      const nextUrl = URL.createObjectURL(params.wavBlob);
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return nextUrl;
      });

      setPipelineStage(2);

      // Run DC removal, Silence Gate (peak < 0.005), Peak Normalization, N_FFT=2048/HOP=1024 active-frame 48-feature DSP
      const dsp = analyzeSignalDSP(params.mono22050Samples, TARGET_SAMPLE_RATE);
      setDspResult(dsp);
      setPipelineStage(3);

      // Silence Gate: NEVER force classification if peak < 0.005
      if (dsp.isSilent) {
        setPrediction(null);
        setActiveTestId(null);
        setIsProcessing(false);
        pushToast('error', 'Sinyal terlalu lemah / hening — klasifikasi mesin tidak dijalankan.');
        return;
      }

      setPipelineStage(4);

      const pred = runInference(dsp.featureVector48);
      setPrediction(pred);
      setPipelineStage(5);

      const newRecord = createHistoryRecord({
        existingRecords: historyRef.current,
        sourceName: params.sourceName,
        inputMethod: params.inputMethod,
        channels: params.validationInfo.channels || 1,
        originalSampleRate: params.validationInfo.sampleRate || TARGET_SAMPLE_RATE,
        dsp,
        prediction: pred,
        notes: notes || sheetsConfigRef.current.defaultNotes || '',
      });

      setHistory((prev) => [newRecord, ...prev]);
      setActiveTestId(newRecord.test_id);
      setPipelineStage(6);
      setIsProcessing(false);

      const cfg = sheetsConfigRef.current;
      if (cfg.autoSync && isValidAppsScriptUrl(cfg.webAppUrl)) {
        syncRecordById(newRecord);
      }
    },
    [runInference, notes, syncRecordById, pushToast],
  );

  const handleFileSelected = useCallback(
    async (file: File) => {
      setIsProcessing(true);
      setPipelineStage(1);
      try {
        const arrayBuffer = await file.arrayBuffer();
        const headerInfo = parseWavHeader(arrayBuffer);

        const AudioCtx =
          window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtx();
        let decoded: AudioBuffer;
        try {
          decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
        } finally {
          ctx.close().catch(() => {});
        }

        // Mandatory OfflineAudioContext resampling to 22,050 Hz Mono + highest-RMS 4.0s window (step 0.25s)
        const resampled = await resampleAudioBufferTo22050Mono(decoded, MAX_AUDIO_DURATION_SEC);

        const mergedValidation: WavValidationInfo = headerInfo.isNativeWav
          ? {
              ...headerInfo,
              isValid: true,
              sampleRate: headerInfo.sampleRate || decoded.sampleRate,
              resampledRate: TARGET_SAMPLE_RATE,
              channels: headerInfo.channels || decoded.numberOfChannels,
              durationSec: headerInfo.durationSec || decoded.duration,
              analyzedDurationSec: resampled.durationSec,
              totalSamples: headerInfo.totalSamples || decoded.length,
            }
          : {
              isValid: true,
              isNativeWav: false,
              formatLabel: file.type || 'Audio Terdekode',
              sampleRate: decoded.sampleRate,
              resampledRate: TARGET_SAMPLE_RATE,
              channels: decoded.numberOfChannels,
              bitDepth: 32,
              durationSec: decoded.duration,
              analyzedDurationSec: resampled.durationSec,
              totalSamples: decoded.length,
              fileSizeBytes: arrayBuffer.byteLength,
              warnings: [
                decoded.duration > MAX_AUDIO_DURATION_SEC
                  ? `Diresample ke 22.050 Hz Mono & diambil segmen 4,0 dtk energi RMS tertinggi (mulai ${resampled.segmentStartSec.toFixed(2)} dtk).`
                  : `Diresample otomatis dari ${decoded.sampleRate.toLocaleString('id-ID')} Hz ke 22.050 Hz Mono.`,
              ],
            };

        await runFullAnalysisPipeline({
          mono22050Samples: resampled.samples,
          validationInfo: mergedValidation,
          sourceName: file.name,
          inputMethod: 'Upload WAV',
          wavBlob: new Blob([arrayBuffer], { type: file.type || 'audio/wav' }),
        });
      } catch (err) {
        setIsProcessing(false);
        setPipelineStage(0);
        pushToast(
          'error',
          err instanceof Error
            ? `Gagal membaca berkas audio: ${err.message}`
            : 'Berkas audio rusak atau tidak didukung browser.',
        );
      }
    },
    [runFullAnalysisPipeline, pushToast],
  );

  const handleMicRecorded = useCallback(
    async (wavBuffer: ArrayBuffer, samples: Float32Array, sampleRate: number, recSourceName: string) => {
      setIsProcessing(true);
      try {
        const headerInfo = parseWavHeader(wavBuffer);
        // Mandatory OfflineAudioContext resampling to 22,050 Hz Mono + highest-RMS 4.0s window (step 0.25s)
        const resampled = await resampleMonoFloat32To22050(samples, sampleRate, MAX_AUDIO_DURATION_SEC);
        await runFullAnalysisPipeline({
          mono22050Samples: resampled.samples,
          validationInfo: {
            ...headerInfo,
            resampledRate: TARGET_SAMPLE_RATE,
            analyzedDurationSec: resampled.durationSec,
          },
          sourceName: recSourceName,
          inputMethod: 'Live Mic',
          wavBlob: new Blob([wavBuffer], { type: 'audio/wav' }),
        });
      } catch (err) {
        setIsProcessing(false);
        pushToast(
          'error',
          err instanceof Error ? `Gagal meresample rekaman mikrofon: ${err.message}` : 'Gagal memproses rekaman.',
        );
      }
    },
    [runFullAnalysisPipeline, pushToast],
  );

  const handleSimulateSample = useCallback(
    async (machineClass: MachineClass) => {
      simCounterRef.current += 1;
      const seed = 7000 + simCounterRef.current * 97 + machineClass.length * 13;
      const synth = synthesizeMachineSignal(machineClass, {
        sampleRate: TARGET_SAMPLE_RATE,
        durationSec: 2.5,
        seed,
      });
      const wavBuffer = encodeWav16Bit(synth.samples, synth.sampleRate);
      const headerInfo = parseWavHeader(wavBuffer);
      const simFileName = `sim_${machineClass}_${String(simCounterRef.current).padStart(2, '0')}.wav`;

      await runFullAnalysisPipeline({
        mono22050Samples: synth.samples,
        validationInfo: headerInfo,
        sourceName: simFileName,
        inputMethod: 'Simulasi',
        wavBlob: new Blob([wavBuffer], { type: 'audio/wav' }),
      });
    },
    [runFullAnalysisPipeline],
  );

  const handleRefreshCloudModelV2 = useCallback(async () => {
    const apiUrl = sheetsConfigRef.current.webAppUrl || DEFAULT_SHEETS_API_URL;
    setIsLoadingCloudModel(true);
    await clearExternalModelFromIdb();
    const res = await fetchAndCacheCloudModelV2(apiUrl);
    setIsLoadingCloudModel(false);

    if (!res.ok) {
      pushToast('error', res.error);
      return;
    }

    setExternalModel(res.stored);
    setActiveInferenceMode('external');
    setHasRetrainedLocalWhileExternal(false);
    if (dspResult && !dspResult.isSilent) {
      const basePred = predictWithExternalModel(res.stored.model, dspResult.featureVector48);
      setPrediction(fusePredictionWithMicCalibration(basePred, dspResult.featureVector48, micCalibrationSamples));
    }
    pushToast(
      'success',
      `Model UrbanSound8K V2 (${res.stored.model.trees.length} trees · ${(res.stored.model.test_accuracy * 100).toFixed(2)}%) diperbarui dari cloud.`,
    );
  }, [dspResult, micCalibrationSamples, pushToast]);

  const handleLoadExternalModelJson = useCallback(
    async (file: File) => {
      const text = await file.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new Error('Berkas bukan JSON yang valid.');
      }

      const validated = validateExternalRfModelJson(parsed);
      if (!validated.ok) {
        throw new Error(validated.error);
      }

      const stored: StoredExternalModel = {
        version: validated.model.version || V2_MODEL_VERSION,
        feature_count: validated.model.feature_count || V2_FEATURE_COUNT,
        fileName: file.name,
        loadedAt: new Date().toISOString(),
        source: 'upload',
        model: validated.model,
      };

      await saveExternalModelToIdb(stored);
      setExternalModel(stored);
      setActiveInferenceMode('external');
      setHasRetrainedLocalWhileExternal(false);

      if (dspResult && !dspResult.isSilent) {
        const basePred = predictWithExternalModel(validated.model, dspResult.featureVector48);
        setPrediction(fusePredictionWithMicCalibration(basePred, dspResult.featureVector48, micCalibrationSamples));
      }

      pushToast(
        'success',
        `Model "${file.name}" (${validated.model.trees.length} trees, akurasi ${(validated.model.test_accuracy * 100).toFixed(2)}%) dimuat & tersimpan di IndexedDB.`,
      );
    },
    [dspResult, micCalibrationSamples, pushToast],
  );

  const handleClearExternalModel = useCallback(async () => {
    await clearExternalModelFromIdb();
    setExternalModel(null);
    setActiveInferenceMode('local');
    setHasRetrainedLocalWhileExternal(false);
    if (dspResult && !dspResult.isSilent) {
      const basePred = rfModel.predict(dspResult.featureVector48);
      setPrediction(fusePredictionWithMicCalibration(basePred, dspResult.featureVector48, micCalibrationSamples));
    }
    pushToast('info', 'Model JSON dilepas. Kembali menggunakan Model Lokal 48 Fitur.');
  }, [dspResult, rfModel, micCalibrationSamples, pushToast]);

  const handleSwitchInferenceMode = useCallback(
    (nextMode: 'external' | 'local') => {
      if (nextMode === 'external' && !externalModel) {
        pushToast('info', 'Model UrbanSound8K V2 Cloud/JSON belum tersedia.');
        return;
      }
      setActiveInferenceMode(nextMode);
      if (nextMode === 'local') {
        setHasRetrainedLocalWhileExternal(false);
      }
      if (dspResult && !dspResult.isSilent) {
        setPrediction(runInference(dspResult.featureVector48, micCalibrationSamples, nextMode));
      }
      pushToast(
        'info',
        nextMode === 'external'
          ? 'Mode inferensi dialihkan ke Model UrbanSound8K V2 (Cloud/JSON).'
          : `Mode inferensi dialihkan ke Model Lokal (${localEvaluation.nTrees} trees · 48 Fitur).`,
      );
    },
    [externalModel, dspResult, micCalibrationSamples, runInference, localEvaluation.nTrees, pushToast],
  );

  const handleSaveMicCalibration = useCallback(
    (verifiedLabel: string) => {
      if (!dspResult || dspResult.isSilent || !sourceName) return;
      const sample: MicCalibrationSample = {
        id: `CAL-${Date.now()}`,
        label: verifiedLabel,
        featureVector48: [...dspResult.featureVector48],
        sourceName,
        inputMethod: inputMethodActive,
        createdAt: new Date().toISOString(),
      };
      const nextSamples = [sample, ...micCalibrationSamples];
      setMicCalibrationSamples(nextSamples);

      if (activeTestId) {
        setHistory((prev) =>
          prev.map((rec) =>
            rec.test_id === activeTestId ? { ...rec, verified_label: verifiedLabel } : rec,
          ),
        );
      }

      const nextPred = runInference(dspResult.featureVector48, nextSamples);
      setPrediction(nextPred);
      pushToast(
        'success',
        `Sampel kalibrasi mikrofon "${verifiedLabel}" disimpan (${nextSamples.length} total). Skor RF + Cosine diperbarui.`,
      );
    },
    [dspResult, sourceName, inputMethodActive, micCalibrationSamples, activeTestId, runInference, pushToast],
  );

  const handleClearMicCalibration = useCallback(() => {
    setMicCalibrationSamples([]);
    if (dspResult && !dspResult.isSilent) {
      setPrediction(runInference(dspResult.featureVector48, []));
    }
    pushToast('info', 'Seluruh sampel kalibrasi mikrofon telah dihapus.');
  }, [dspResult, runInference, pushToast]);

  const handleRetrainModel = useCallback(() => {
    setIsRetraining(true);
    setTimeout(() => {
      const baseline = getBaselineDataset();
      const combined = [...baseline, ...customSamples];
      const t0 = performance.now();
      const { model, evaluation: nextEval } = trainAndEvaluateRandomForest(combined, {
        nTrees,
        maxDepth: 8,
        trainRatio,
        seed: 2026 + customSamples.length,
      });
      const elapsedMs = Number((performance.now() - t0).toFixed(1));

      setRfModel(model);
      setLocalEvaluation(nextEval);
      setPendingRetrainCount(0);

      const splitPct = `${Math.round(trainRatio * 100)}/${Math.round((1 - trainRatio) * 100)}`;
      const manualRow: BenchmarkRunResult = {
        id: `manual-${nTrees}-${splitPct}`,
        label: `RF Lokal Manual (${nTrees} trees, ${splitPct})`,
        source: 'manual_local',
        featureCount: nextEval.featureCount,
        splitLabel: `Hold-Out ${splitPct}`,
        nTrees,
        trainCount: nextEval.trainCount,
        testCount: nextEval.testCount,
        accuracy: nextEval.accuracy,
        macroPrecision: nextEval.macroPrecision,
        macroRecall: nextEval.macroRecall,
        macroF1: nextEval.macroF1,
        durationMs: elapsedMs,
        ranAt: new Date().toISOString(),
      };
      setBenchmarkRuns((prev) => {
        const filtered = prev.filter((item) => item.id !== manualRow.id);
        return [...filtered, manualRow];
      });

      const keepingCloudActive = externalModel !== null && activeInferenceMode === 'external';
      if (keepingCloudActive) {
        // Keep Cloud V2 intact & active; notify user explicitly so they can switch if desired
        setHasRetrainedLocalWhileExternal(true);
        pushToast(
          'info',
          `Model Lokal (${nTrees} trees · ${(nextEval.accuracy * 100).toFixed(2)}% · ${elapsedMs} ms) selesai dilatih. Inferensi aktif masih UrbanSound8K V2 Cloud.`,
        );
      } else {
        setHasRetrainedLocalWhileExternal(false);
        if (dspResult && !dspResult.isSilent) {
          setPrediction(runInference(dspResult.featureVector48, micCalibrationSamples, 'local', model));
        }
        pushToast(
          'success',
          `Model Lokal (${nTrees} trees, 48 Fitur) dilatih ulang: Akurasi ${(nextEval.accuracy * 100).toFixed(2)}% (${elapsedMs} ms).`,
        );
      }

      setIsRetraining(false);
    }, 30);
  }, [
    customSamples,
    nTrees,
    trainRatio,
    externalModel,
    activeInferenceMode,
    dspResult,
    micCalibrationSamples,
    runInference,
    pushToast,
  ]);

  const handleRunParameterBenchmark = useCallback(() => {
    setIsBenchmarkRunning(true);
    setTimeout(() => {
      const baseline = getBaselineDataset();
      const combined = [...baseline, ...customSamples];
      const configs: Array<{ id: string; label: string; nTrees: number; trainRatio: number; splitLabel: string }> = [
        { id: 'bench-15-80-20', label: 'RF Lokal (15 trees, 80/20)', nTrees: 15, trainRatio: 0.8, splitLabel: 'Hold-Out 80/20' },
        { id: 'bench-25-80-20', label: 'RF Lokal (25 trees, 80/20)', nTrees: 25, trainRatio: 0.8, splitLabel: 'Hold-Out 80/20' },
        { id: 'bench-45-80-20', label: 'RF Lokal (45 trees, 80/20)', nTrees: 45, trainRatio: 0.8, splitLabel: 'Hold-Out 80/20' },
        { id: 'bench-25-70-30', label: 'RF Lokal (25 trees, 70/30)', nTrees: 25, trainRatio: 0.7, splitLabel: 'Hold-Out 70/30' },
      ];

      const results: BenchmarkRunResult[] = configs.map((cfg) => {
        const t0 = performance.now();
        const { evaluation: ev } = trainAndEvaluateRandomForest(combined, {
          nTrees: cfg.nTrees,
          maxDepth: 8,
          trainRatio: cfg.trainRatio,
          seed: 2026 + customSamples.length,
        });
        const elapsedMs = Number((performance.now() - t0).toFixed(1));
        return {
          id: cfg.id,
          label: cfg.label,
          source: 'benchmark',
          featureCount: ev.featureCount,
          splitLabel: cfg.splitLabel,
          nTrees: cfg.nTrees,
          trainCount: ev.trainCount,
          testCount: ev.testCount,
          accuracy: ev.accuracy,
          macroPrecision: ev.macroPrecision,
          macroRecall: ev.macroRecall,
          macroF1: ev.macroF1,
          durationMs: elapsedMs,
          ranAt: new Date().toISOString(),
        };
      });

      setBenchmarkRuns((prev) => {
        const manualOnly = prev.filter((item) => item.source === 'manual_local');
        return [...results, ...manualOnly];
      });
      setIsBenchmarkRunning(false);
      pushToast(
        'success',
        `Benchmark nyata 4 konfigurasi parameter selesai pada ${combined.length} sampel (48 Fitur).`,
      );
    }, 30);
  }, [customSamples, pushToast]);

  const handleAddCurrentSample = useCallback(
    (label: MachineClass) => {
      if (!dspResult || dspResult.isSilent || !sourceName) return;
      const sample: TrainingSample = {
        id: `USR-${Date.now()}`,
        label,
        featureVector48: [...dspResult.featureVector48],
        rolloff85Mean: dspResult.features.rolloff85Mean,
        source: 'custom',
        sourceName,
        createdAt: new Date().toISOString(),
      };
      setCustomSamples((prev) => [sample, ...prev]);
      setPendingRetrainCount((c) => c + 1);
      pushToast('info', `Sampel "${sourceName}" ditambahkan ke kelas ${label}.`);
    },
    [dspResult, sourceName, pushToast],
  );

  const handleUploadTrainingFile = useCallback(async (file: File, label: MachineClass) => {
    const arrayBuffer = await file.arrayBuffer();
    const AudioCtx =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    let decoded: AudioBuffer;
    try {
      decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    } finally {
      ctx.close().catch(() => {});
    }

    const resampled = await resampleAudioBufferTo22050Mono(decoded, MAX_AUDIO_DURATION_SEC);
    const dsp = analyzeSignalDSP(resampled.samples, TARGET_SAMPLE_RATE);
    if (dsp.isSilent) {
      throw new Error('Sinyal terlalu lemah / hening — sampel tidak dapat ditambahkan ke dataset latih.');
    }

    const sample: TrainingSample = {
      id: `USR-${Date.now()}`,
      label,
      featureVector48: [...dsp.featureVector48],
      rolloff85Mean: dsp.features.rolloff85Mean,
      source: 'custom',
      sourceName: file.name,
      createdAt: new Date().toISOString(),
    };
    setCustomSamples((prev) => [sample, ...prev]);
    setPendingRetrainCount((c) => c + 1);
  }, []);

  const handleSyncAllPending = useCallback(async () => {
    const cfg = sheetsConfigRef.current;
    if (!isValidAppsScriptUrl(cfg.webAppUrl)) {
      setConfigModalOpen(true);
      return;
    }
    const pending = historyRef.current.filter((r) => r.syncStatus !== 'synced');
    if (pending.length === 0) return;

    setIsBatchSyncing(true);
    const res = await syncBatchRecordsToSheets(cfg.webAppUrl, pending);
    setIsBatchSyncing(false);

    if (res.ok) {
      const syncedSet = new Set(res.syncedIds);
      setHistory((prev) =>
        prev.map((item) =>
          syncedSet.has(item.test_id)
            ? { ...item, syncStatus: 'synced', syncError: undefined, syncedAt: new Date().toISOString() }
            : item,
        ),
      );
      pushToast('success', `${res.syncedIds.length} baris berhasil disinkronkan ke Google Sheets.`);
    } else {
      const failedSet = new Set(pending.map((p) => p.test_id));
      setHistory((prev) =>
        prev.map((item) =>
          failedSet.has(item.test_id) ? { ...item, syncStatus: 'failed', syncError: res.error } : item,
        ),
      );
      pushToast('error', `Gagal sinkronisasi massal (data lokal tetap aman): ${res.error}`);
    }
  }, [pushToast]);

  const handlePullFromSheets = useCallback(async () => {
    const cfg = sheetsConfigRef.current;
    if (!isValidAppsScriptUrl(cfg.webAppUrl)) {
      setHistory([...historyRef.current]);
      pushToast('info', 'Ringkasan data lokal diperbarui. Atur URL Apps Script untuk menarik data Google Sheets.');
      return;
    }
    setIsPulling(true);
    const res = await fetchHistoryFromSheets(cfg.webAppUrl);
    setIsPulling(false);

    if (!res.ok) {
      pushToast('error', res.error || 'Gagal menarik riwayat dari Google Sheets.');
      return;
    }

    setHistory((prev) => {
      const existingById = new Map<string, HistoryRecord>();
      for (const r of prev) existingById.set(r.test_id, r);
      for (const remote of res.records) {
        existingById.set(remote.test_id, remote);
      }
      return Array.from(existingById.values()).sort((a, b) => b.timestamp.localeCompare(a.timestamp));
    });

    pushToast('success', `Berhasil memuat ${res.records.length} baris dari Google Sheets.`);
  }, [pushToast]);

  const isSheetsConnected = isValidAppsScriptUrl(sheetsConfig.webAppUrl);
  const activeNavMeta = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];
  const activeModelBadge = formatActiveModelBadge(
    isExternalActive ? externalModel : null,
    localEvaluation,
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#F8FAFC] text-[#0F172A]">
      {/* Fixed Left Sidebar (~252px, White, Right Border #E2E8F0) */}
      <aside className="hidden lg:flex lg:w-[252px] lg:shrink-0 lg:flex-col bg-white border-r border-[#E2E8F0] no-print">
        {/* Top Brand Area */}
        <div className="h-[68px] px-5 flex items-center gap-3 border-b border-[#E2E8F0]">
          <div className="w-9 h-9 rounded-lg bg-[#4F46E5] text-white flex items-center justify-center shrink-0">
            <AudioWaveform className="w-5 h-5" />
          </div>
          <span className="text-base font-bold tracking-tight text-[#0F172A] whitespace-nowrap">
            AcousticLab
          </span>
        </div>

        {/* Navigation Links */}
        <div className="px-3.5 py-4 flex-1">
          <nav aria-label="Navigasi utama AcousticLab" className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-lg text-[13px] font-medium transition-colors whitespace-nowrap ${
                    isActive
                      ? 'bg-[#EEF2FF] text-[#4F46E5] font-semibold'
                      : 'text-[#64748B] hover:text-[#0F172A] hover:bg-[#F8FAFC]'
                  }`}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Icon className="w-4 h-4 shrink-0" strokeWidth={1.85} />
                    <span className="truncate">{item.label}</span>
                  </span>

                  {item.id === 'history' && (
                    <span
                      className={`tabular-mono text-[11px] font-semibold px-1.5 py-0.5 rounded-md ${
                        isActive ? 'bg-[#4F46E5]/10 text-[#4F46E5]' : 'bg-[#F1F5F9] text-[#64748B]'
                      }`}
                    >
                      {history.length}
                    </span>
                  )}

                  {item.id === 'model' &&
                    (pendingRetrainCount > 0 ? (
                      <span
                        title={`${pendingRetrainCount} sampel baru belum di-retrain`}
                        className="tabular-mono text-[11px] font-semibold px-1.5 py-0.5 rounded-md bg-[#FEF2F2] text-[#DC2626] border border-[#FECACA]"
                      >
                        {pendingRetrainCount}
                      </span>
                    ) : (
                      <span
                        className={`tabular-mono text-[11px] font-semibold px-1.5 py-0.5 rounded-md ${
                          isExternalActive
                            ? 'bg-[#ECFDF5] text-[#059669]'
                            : isActive
                              ? 'bg-[#4F46E5]/10 text-[#4F46E5]'
                              : 'bg-[#F1F5F9] text-[#64748B]'
                        }`}
                      >
                        {activeEvaluation.classes.length}
                      </span>
                    ))}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Sidebar Footer */}
        <div className="p-4 border-t border-[#E2E8F0] space-y-3">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span
                className={`font-semibold ${
                  isSheetsConnected ? 'text-[#10B981]' : 'text-[#0F172A]'
                }`}
              >
                {isSheetsConnected ? 'Google Sheets Aktif' : 'Mode Lokal'}
              </span>
              <span className="tabular-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-[#EEF2FF] text-[#4F46E5]">
                48 Fitur
              </span>
            </div>
            <div
              data-testid="sidebar-model-info"
              className="tabular-mono text-[11px] leading-snug text-[#475569] bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg px-2.5 py-1.5"
            >
              {isLoadingCloudModel ? 'Memuat Model V2 dari Cloud...' : activeModelBadge}
            </div>
          </div>

          <button
            type="button"
            onClick={() => setConfigModalOpen(true)}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
          >
            <Settings className="w-3.5 h-3.5 text-[#64748B]" />
            Atur URL Apps Script
          </button>
        </div>
      </aside>

      {/* Right Main Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Header Bar (~68px, White, Bottom Border #E2E8F0) */}
        <header className="h-[68px] bg-white border-b border-[#E2E8F0] px-4 lg:px-7 flex items-center justify-between gap-4 no-print">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen((o) => !o)}
              aria-label="Buka menu navigasi"
              className="lg:hidden p-2 text-[#0F172A] border border-[#E2E8F0] rounded-lg"
            >
              {mobileNavOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="lg:hidden w-7 h-7 rounded-lg bg-[#4F46E5] text-white flex items-center justify-center shrink-0">
                <AudioWaveform className="w-4 h-4" />
              </div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-[#0F172A] truncate">
                {activeNavMeta.pageTitle}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <span
              data-testid="header-model-badge"
              className="hidden xl:inline-flex items-center px-2.5 py-1 rounded-md border border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold tabular-mono text-[#0F172A] whitespace-nowrap"
            >
              {isLoadingCloudModel ? 'Memuat Model V2...' : activeModelBadge}
            </span>

            <button
              type="button"
              disabled={isPulling}
              onClick={handlePullFromSheets}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 text-[#64748B] ${isPulling ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh Data</span>
            </button>

            <button
              type="button"
              onClick={() => setConfigModalOpen(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Settings className="w-3.5 h-3.5" />
              <span>Pengaturan API</span>
            </button>
          </div>
        </header>

        {/* Mobile Navigation Drawer */}
        {mobileNavOpen && (
          <nav
            aria-label="Navigasi mobile"
            className="lg:hidden bg-white border-b border-[#E2E8F0] px-4 py-3 flex flex-wrap gap-2 no-print"
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(item.id);
                    setMobileNavOpen(false);
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg whitespace-nowrap ${
                    isActive
                      ? 'bg-[#EEF2FF] text-[#4F46E5] font-semibold'
                      : 'bg-[#F8FAFC] text-[#64748B] border border-[#E2E8F0]'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        )}

        {/* Main Content Viewport */}
        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto space-y-5 print-full-width">
          {/* Print-Only Academic Report Header */}
          <div className="hidden print:flex items-center justify-between border-b border-[#CBD5E1] pb-2 mb-3">
            <div>
              <div className="text-base font-bold text-[#0F172A]">AcousticLab — {activeNavMeta.pageTitle}</div>
              <div className="text-[11px] text-[#475569] tabular-mono">{activeModelBadge}</div>
            </div>
            <div className="text-[10px] text-[#475569] tabular-mono">
              48 Fitur FFT (V2) · 22.050 Hz Mono
            </div>
          </div>
          {activeTab === 'dashboard' && (
            <DashboardTab
              records={history}
              evaluation={activeEvaluation}
              sheetsConfigured={isSheetsConnected}
              syncingIds={syncingIds}
              onNavigateHistory={() => setActiveTab('history')}
              onNavigateNewAnalysis={() => setActiveTab('analysis')}
              onSyncSingle={syncRecordById}
              onOpenConfig={() => setConfigModalOpen(true)}
              onInspectRecord={(rec) => {
                setInspectedTestId(rec.test_id);
                setActiveTab('history');
              }}
            />
          )}

          {activeTab === 'analysis' && (
            <>
              <PipelineStepper
                activeStage={pipelineStage}
                totalFrames={dspResult?.activeFrames}
                processingTimeMs={dspResult?.processingTimeMs}
              />

              <AudioInputPanel
                onFileSelected={handleFileSelected}
                onMicRecorded={handleMicRecorded}
                onSimulateSample={handleSimulateSample}
                validation={validation}
                sourceName={sourceName}
                totalFrames={dspResult?.totalFrames ?? null}
                activeFrames={dspResult?.activeFrames ?? null}
                audioUrl={audioUrl}
                notes={notes}
                onNotesChange={setNotes}
                isProcessing={isProcessing}
                onPlaybackTimeUpdate={(curr, dur) => {
                  setPlaybackRatio(dur > 0 ? Math.min(1, curr / dur) : 0);
                }}
              />

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
                <div className="xl:col-span-8">
                  <SignalCharts dsp={dspResult} playbackRatio={playbackRatio} />
                </div>
                <div className="xl:col-span-4">
                  <PredictionPanel
                    dsp={dspResult}
                    prediction={prediction}
                    activeRecord={activeRecord}
                    activeClasses={activeEvaluation.classes}
                    activeModelBadge={activeModelBadge}
                    micCalibrationCount={micCalibrationSamples.length}
                    sheetsConfigured={isSheetsConnected}
                    isSyncing={activeRecord ? syncingIds.has(activeRecord.test_id) : false}
                    onSaveMicCalibration={handleSaveMicCalibration}
                    onClearMicCalibration={handleClearMicCalibration}
                    onSaveToSheets={() => {
                      if (activeRecord) syncRecordById(activeRecord);
                    }}
                    onOpenSheetsConfig={() => setConfigModalOpen(true)}
                    onJumpToAddSample={() => setActiveTab('model')}
                  />
                </div>
              </div>
            </>
          )}

          {activeTab === 'history' && (
            <HistorySyncTab
              records={history}
              sheetsConfig={sheetsConfig}
              syncingIds={syncingIds}
              isBatchSyncing={isBatchSyncing}
              isPulling={isPulling}
              initialSelectedTestId={inspectedTestId}
              onOpenConfig={() => setConfigModalOpen(true)}
              onSyncSingle={syncRecordById}
              onSyncAllPending={handleSyncAllPending}
              onPullFromSheets={handlePullFromSheets}
              onDeleteRecord={(testId) => {
                setHistory((prev) => prev.filter((r) => r.test_id !== testId));
                if (activeTestId === testId) setActiveTestId(null);
                if (inspectedTestId === testId) setInspectedTestId(null);
              }}
              onClearAllRecords={() => {
                setHistory([]);
                setActiveTestId(null);
                setInspectedTestId(null);
                pushToast('info', 'Riwayat lokal telah dibersihkan.');
              }}
            />
          )}

          {activeTab === 'model' && (
            <ModelEvaluationTab
              evaluation={activeEvaluation}
              localEvaluation={localEvaluation}
              externalModel={externalModel}
              activeInferenceMode={isExternalActive ? 'external' : 'local'}
              hasRetrainedLocalWhileExternal={hasRetrainedLocalWhileExternal}
              activeModelBadge={activeModelBadge}
              isLoadingCloudModel={isLoadingCloudModel}
              customSamples={customSamples}
              pendingRetrainCount={pendingRetrainCount}
              currentAudio={dspResult && sourceName ? { sourceName, dsp: dspResult } : null}
              nTrees={nTrees}
              trainRatio={trainRatio}
              benchmarkRuns={benchmarkRuns}
              isBenchmarkRunning={isBenchmarkRunning}
              onChangeNTrees={setNTrees}
              onChangeTrainRatio={setTrainRatio}
              onRefreshCloudModel={handleRefreshCloudModelV2}
              onLoadExternalModelJson={handleLoadExternalModelJson}
              onClearExternalModel={handleClearExternalModel}
              onSwitchInferenceMode={handleSwitchInferenceMode}
              onRunParameterBenchmark={handleRunParameterBenchmark}
              onAddCurrentSample={handleAddCurrentSample}
              onUploadTrainingFile={handleUploadTrainingFile}
              onDeleteCustomSample={(id) =>
                setCustomSamples((prev) => prev.filter((s) => s.id !== id))
              }
              onRetrainModel={handleRetrainModel}
              isRetraining={isRetraining}
            />
          )}
        </main>

        {/* Mandatory Academic Footer Disclaimer */}
        <footer className="border-t border-[#E2E8F0] bg-white px-4 lg:px-7 py-3.5 print-break-inside-avoid">
          <div className="max-w-[1440px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-[11px] text-[#64748B]">
            <p className="leading-relaxed">
              Prototipe indikatif untuk keperluan akademik (Matematika 3) berbasis subset kelas UrbanSound8K (evaluasi Fold-10). Bukan sertifikasi alat ukur dan tidak mengklaim diagnosis kerusakan fisik mesin.
            </p>
            <span className="tabular-mono whitespace-nowrap shrink-0">
              AcousticLab V2 · 48 Fitur DSP
            </span>
          </div>
        </footer>
      </div>

      {/* Pengaturan API & Kode Apps Script Modal */}
      <SheetsConfigModal
        isOpen={configModalOpen}
        config={sheetsConfig}
        onClose={() => setConfigModalOpen(false)}
        onSaveConfig={handleSaveConfig}
      />

      {/* Non-intrusive Toast Notifications */}
      {toasts.length > 0 && (
        <div
          aria-live="polite"
          className="fixed bottom-4 right-4 z-40 flex flex-col gap-2 max-w-sm w-full pointer-events-none no-print"
        >
          {toasts.map((toast) => (
            <div
              key={toast.id}
              className={`pointer-events-auto flex items-start gap-2 rounded-lg border bg-white px-3.5 py-2.5 text-xs shadow-sm ${
                toast.tone === 'success'
                  ? 'border-[#A7F3D0] text-[#059669]'
                  : toast.tone === 'error'
                    ? 'border-[#FECACA] text-[#DC2626]'
                    : 'border-[#E2E8F0] text-[#0F172A]'
              }`}
            >
              {toast.tone === 'success' ? (
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              ) : toast.tone === 'error' ? (
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              ) : (
                <Info className="w-4 h-4 shrink-0 mt-0.5 text-[#4F46E5]" />
              )}
              <span className="leading-relaxed">{toast.text}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
