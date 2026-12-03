import React, { useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  CheckCircle2,
  CloudDownload,
  ExternalLink,
  FileJson,
  Info,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Trash2,
  Upload,
  AlertCircle,
} from 'lucide-react';
import {
  FEATURE_48_NAMES,
  getClassMeta,
  MACHINE_CLASSES,
  MACHINE_CLASS_META,
  normalizeMachineClass,
  type BenchmarkRunResult,
  type DspAnalysisResult,
  type MachineClass,
  type ModelEvaluation,
  type StoredExternalModel,
  type TrainingSample,
} from '../types/acoustic';
import { buildEvaluationFromExternalModel } from '../ml/randomForest';

interface ModelEvaluationTabProps {
  evaluation: ModelEvaluation;
  localEvaluation: ModelEvaluation;
  externalModel: StoredExternalModel | null;
  activeInferenceMode: 'external' | 'local';
  hasRetrainedLocalWhileExternal: boolean;
  activeModelBadge: string;
  isLoadingCloudModel: boolean;
  customSamples: TrainingSample[];
  pendingRetrainCount: number;
  currentAudio: {
    sourceName: string;
    dsp: DspAnalysisResult;
  } | null;
  nTrees: number;
  trainRatio: number;
  benchmarkRuns: BenchmarkRunResult[];
  isBenchmarkRunning: boolean;
  onChangeNTrees: (n: number) => void;
  onChangeTrainRatio: (r: number) => void;
  onRefreshCloudModel: () => Promise<void>;
  onLoadExternalModelJson: (file: File) => Promise<void>;
  onClearExternalModel: () => Promise<void>;
  onSwitchInferenceMode: (mode: 'external' | 'local') => void;
  onRunParameterBenchmark: () => void;
  onAddCurrentSample: (label: MachineClass) => void;
  onUploadTrainingFile: (file: File, label: MachineClass) => Promise<void>;
  onDeleteCustomSample: (id: string) => void;
  onRetrainModel: () => void;
  isRetraining: boolean;
}

export function ModelEvaluationTab({
  evaluation,
  localEvaluation,
  externalModel,
  activeInferenceMode,
  hasRetrainedLocalWhileExternal,
  activeModelBadge,
  isLoadingCloudModel,
  customSamples,
  pendingRetrainCount,
  currentAudio,
  nTrees,
  trainRatio,
  benchmarkRuns,
  isBenchmarkRunning,
  onChangeNTrees,
  onChangeTrainRatio,
  onRefreshCloudModel,
  onLoadExternalModelJson,
  onClearExternalModel,
  onSwitchInferenceMode,
  onRunParameterBenchmark,
  onAddCurrentSample,
  onUploadTrainingFile,
  onDeleteCustomSample,
  onRetrainModel,
  isRetraining,
}: ModelEvaluationTabProps) {
  const [selectedLabel, setSelectedLabel] = useState<MachineClass>('engine_idling');
  const [hoveredCell, setHoveredCell] = useState<{ actual: number; pred: number; count: number } | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [modelLoadStatus, setModelLoadStatus] = useState<{ tone: 'ok' | 'err'; text: string } | null>(null);
  const [isLoadingJson, setIsLoadingJson] = useState(false);

  const fileRef = useRef<HTMLInputElement | null>(null);
  const jsonFileRef = useRef<HTMLInputElement | null>(null);

  const evalClasses = evaluation.classes.map(normalizeMachineClass);
  const maxMatrixVal = Math.max(1, ...evaluation.confusionMatrix.flat());
  const topImportances = evaluation.featureImportances.slice(0, 10);
  const maxImp = Math.max(0.001, topImportances[0]?.importance ?? 1);
  const isExternalActive = activeInferenceMode === 'external' && externalModel !== null;

  const referenceClasses = Array.from(new Set([...evalClasses, ...MACHINE_CLASSES]));

  const comparisonRows = useMemo<BenchmarkRunResult[]>(() => {
    const rows: BenchmarkRunResult[] = [];
    if (externalModel) {
      const cloudEval = buildEvaluationFromExternalModel(externalModel, customSamples.length);
      rows.push({
        id: 'cloud-v2-fold10',
        label: 'UrbanSound8K V2 (Cloud/JSON)',
        source: 'cloud_v2',
        featureCount: cloudEval.featureCount,
        splitLabel: 'Fold-10 (Resmi)',
        nTrees: cloudEval.nTrees,
        trainCount: cloudEval.trainCount,
        testCount: cloudEval.testCount,
        accuracy: cloudEval.accuracy,
        macroPrecision: cloudEval.macroPrecision,
        macroRecall: cloudEval.macroRecall,
        macroF1: cloudEval.macroF1,
        durationMs: null,
        ranAt: externalModel.loadedAt,
      });
    }

    if (benchmarkRuns.length > 0) {
      rows.push(...benchmarkRuns);
    } else {
      const splitRatio = localEvaluation.trainRatio ?? 0.8;
      const splitPct = `${Math.round(splitRatio * 100)}/${Math.round((1 - splitRatio) * 100)}`;
      rows.push({
        id: 'local-default-baseline',
        label: `RF Lokal Awal (${localEvaluation.nTrees} trees, ${splitPct})`,
        source: 'manual_local',
        featureCount: localEvaluation.featureCount,
        splitLabel: `Hold-Out ${splitPct}`,
        nTrees: localEvaluation.nTrees,
        trainCount: localEvaluation.trainCount,
        testCount: localEvaluation.testCount,
        accuracy: localEvaluation.accuracy,
        macroPrecision: localEvaluation.macroPrecision,
        macroRecall: localEvaluation.macroRecall,
        macroF1: localEvaluation.macroF1,
        durationMs: null,
        ranAt: localEvaluation.trainedAt,
      });
    }

    return rows;
  }, [externalModel, customSamples.length, benchmarkRuns, localEvaluation]);

  async function handleJsonModelFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsLoadingJson(true);
    setModelLoadStatus(null);
    try {
      await onLoadExternalModelJson(file);
      setModelLoadStatus({
        tone: 'ok',
        text: `Model "${file.name}" (48 Fitur) berhasil dimuat dan disimpan di IndexedDB. Inferensi sekarang memakai model ini.`,
      });
    } catch (err) {
      setModelLoadStatus({
        tone: 'err',
        text: err instanceof Error ? err.message : 'Gagal memuat file JSON model Random Forest.',
      });
    } finally {
      setIsLoadingJson(false);
      e.target.value = '';
    }
  }

  async function handleTrainFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadStatus('Meresample ke 22.050 Hz Mono & mengekstrak 48 Fitur...');
    try {
      await onUploadTrainingFile(file, selectedLabel);
      setUploadStatus(
        `Berhasil menambahkan "${file.name}" ke kelas ${selectedLabel}. Klik Latih Ulang Model untuk menerapkan.`,
      );
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : 'Gagal membaca file audio.');
    }
    e.target.value = '';
  }

  return (
    <div className="space-y-5">
      {/* External UrbanSound8K V2 JSON Model Loader Card */}
      <section
        data-testid="external-model-section"
        className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4"
      >
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Model Random Forest UrbanSound8K V2 (48 Fitur)
              </h2>
              <span
                data-testid="active-model-badge"
                className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md text-[11px] font-semibold tabular-mono border ${
                  isExternalActive
                    ? 'bg-[#ECFDF5] text-[#059669] border-[#A7F3D0]'
                    : 'bg-[#EEF2FF] text-[#4F46E5] border-[#C7D2FE]'
                }`}
              >
                {isExternalActive && <CheckCircle2 className="w-3 h-3 shrink-0" />}
                {isLoadingCloudModel ? 'Mengunduh Model V2 dari Cloud...' : activeModelBadge}
              </span>
            </div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Model <span className="tabular-mono">urbansound8k-rf-v2-48feat</span> (48 Fitur: 23 mean + 23 std + <span className="tabular-mono">rms_cv</span> + <span className="tabular-mono">rms_p90_p50</span>) dimuat otomatis dari endpoint Apps Script dan disimpan di <strong>IndexedDB</strong>. Cache V1 (32 fitur) otomatis dibuang saat aplikasi dimulai.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="refresh-cloud-model-btn"
              disabled={isLoadingCloudModel}
              onClick={async () => {
                setModelLoadStatus(null);
                await onRefreshCloudModel();
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-semibold text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap"
            >
              <CloudDownload className={`w-3.5 h-3.5 ${isLoadingCloudModel ? 'animate-pulse' : ''}`} />
              {isLoadingCloudModel ? 'Mengunduh V2...' : 'Segarkan V2 dari Cloud'}
            </button>

            <input
              ref={jsonFileRef}
              type="file"
              accept=".json,application/json"
              data-testid="rf-json-file-input"
              onChange={handleJsonModelFileChange}
              className="hidden"
              aria-label="Muat Model UrbanSound8K V2 (.json)"
            />
            <button
              type="button"
              data-testid="load-rf-json-btn"
              disabled={isLoadingJson}
              onClick={() => jsonFileRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap"
            >
              <FileJson className="w-3.5 h-3.5" />
              {isLoadingJson ? 'Memuat Model...' : 'Muat Model V2 (.json)'}
            </button>

            {externalModel && isExternalActive && (
              <button
                type="button"
                data-testid="switch-local-model-btn"
                onClick={() => onSwitchInferenceMode('local')}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5 text-[#64748B]" />
                Pakai Model Lokal
              </button>
            )}

            {externalModel && !isExternalActive && (
              <button
                type="button"
                data-testid="switch-cloud-model-btn"
                onClick={() => onSwitchInferenceMode('external')}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-semibold text-[#059669] bg-[#ECFDF5] hover:bg-[#D1FAE5] border border-[#A7F3D0] rounded-lg transition-colors whitespace-nowrap"
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                Kembali ke UrbanSound8K V2 (Cloud)
              </button>
            )}
          </div>
        </div>

        {externalModel && (
          <div
            data-testid="loaded-json-summary"
            className="grid grid-cols-2 sm:grid-cols-4 gap-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5 text-xs"
          >
            <div>
              <div className="text-[10px] text-[#64748B]">Versi Model Cloud/JSON</div>
              <div
                className="tabular-mono font-semibold text-[#0F172A] truncate mt-0.5"
                title={externalModel.version}
              >
                {externalModel.version}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[#64748B]">Jumlah Pohon &amp; Fitur</div>
              <div className="tabular-mono font-semibold text-[#4F46E5] mt-0.5">
                {externalModel.model.trees.length} trees · {externalModel.feature_count} Fitur
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[#64748B]">Sampel Latih / Uji</div>
              <div className="tabular-mono font-semibold text-[#0F172A] mt-0.5">
                {externalModel.model.train_samples.toLocaleString('id-ID')} /{' '}
                {externalModel.model.test_samples.toLocaleString('id-ID')}
              </div>
            </div>
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[10px] text-[#64748B]">Status Inferensi</div>
                <div
                  className={`tabular-mono text-[11px] font-semibold mt-0.5 ${
                    isExternalActive ? 'text-[#059669]' : 'text-[#D97706]'
                  }`}
                >
                  {isExternalActive ? 'Aktif (Cloud V2)' : 'Tersimpan (Lokal Aktif)'}
                </div>
              </div>
              <button
                type="button"
                onClick={async () => {
                  await onClearExternalModel();
                  setModelLoadStatus({
                    tone: 'ok',
                    text: 'Cache model JSON dihapus. Inferensi menggunakan Model Lokal 48 Fitur.',
                  });
                }}
                title="Hapus cache model JSON dari IndexedDB"
                aria-label="Hapus cache model JSON dari IndexedDB"
                className="p-1 text-[#64748B] hover:text-[#DC2626] rounded transition-colors no-print"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {modelLoadStatus && (
          <div
            className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
              modelLoadStatus.tone === 'ok'
                ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#059669]'
                : 'border-[#FECACA] bg-[#FEF2F2] text-[#DC2626]'
            }`}
          >
            {modelLoadStatus.tone === 'ok' ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            ) : (
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            )}
            <span>{modelLoadStatus.text}</span>
          </div>
        )}
      </section>

      {/* Architecture & Evaluation Metrics Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
          <div className="text-xs font-medium text-[#64748B]">
            {isExternalActive ? 'Akurasi Uji (Fold-10)' : 'Akurasi Uji (Hold-Out)'}
          </div>
          <div data-testid="eval-accuracy" className="text-3xl font-bold tabular-mono text-[#4F46E5] mt-2">
            {(evaluation.accuracy * 100).toFixed(2)}
            <span className="text-sm font-medium text-[#64748B] ml-1">%</span>
          </div>
          <div className="text-[11px] text-[#64748B] tabular-mono mt-1.5">
            {evaluation.trainCount.toLocaleString('id-ID')} latih · {evaluation.testCount.toLocaleString('id-ID')} uji
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
          <div className="text-xs font-medium text-[#64748B]">Macro Precision</div>
          <div className="text-3xl font-bold tabular-mono text-[#0F172A] mt-2">
            {(evaluation.macroPrecision * 100).toFixed(1)}
            <span className="text-sm font-medium text-[#64748B] ml-1">%</span>
          </div>
          <div className="text-[11px] text-[#64748B] tabular-mono mt-1.5">
            Rata-rata {evalClasses.length} kelas
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
          <div className="text-xs font-medium text-[#64748B]">Macro Recall</div>
          <div className="text-3xl font-bold tabular-mono text-[#0F172A] mt-2">
            {(evaluation.macroRecall * 100).toFixed(1)}
            <span className="text-sm font-medium text-[#64748B] ml-1">%</span>
          </div>
          <div className="text-[11px] text-[#64748B] tabular-mono mt-1.5">Sensitivitas deteksi</div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
          <div className="text-xs font-medium text-[#64748B]">Macro F1-Score</div>
          <div className="text-3xl font-bold tabular-mono text-[#10B981] mt-2">
            {(evaluation.macroF1 * 100).toFixed(1)}
            <span className="text-sm font-medium text-[#64748B] ml-1">%</span>
          </div>
          <div className="text-[11px] text-[#64748B] tabular-mono mt-1.5">
            {evaluation.nTrees} Decision Trees · {FEATURE_48_NAMES.length} Fitur
          </div>
        </div>
      </section>

      {/* Confusion Matrix (Indigo Light Heatmap) + Feature Importance */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <section className="xl:col-span-7 bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#0F172A]">
                Confusion Matrix ({isExternalActive ? 'Fold-10 UrbanSound8K V2' : 'Aktual vs Prediksi'})
              </h2>
              <p className="text-xs text-[#64748B] mt-0.5">
                Evaluasi pada {evaluation.testCount.toLocaleString('id-ID')} sampel uji dari total {evaluation.totalSamples.toLocaleString('id-ID')} sampel ({evalClasses.length} kelas).
              </p>
            </div>
            <div className="tabular-mono text-[11px] text-[#64748B]">
              {hoveredCell ? (
                <span className="text-[#4F46E5] font-semibold">
                  Aktual {evalClasses[hoveredCell.actual]} → Pred {evalClasses[hoveredCell.pred]}: {hoveredCell.count}
                </span>
              ) : (
                <span>Arahkan kursor ke sel matriks</span>
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-xs" data-testid="confusion-matrix-table">
              <thead>
                <tr>
                  <th className="p-2 text-left text-[11px] font-medium text-[#64748B] border-b border-[#E2E8F0]">
                    Aktual \ Prediksi
                  </th>
                  {evalClasses.map((cls) => (
                    <th
                      key={cls}
                      className="p-2 text-center text-[10px] font-semibold tabular-mono text-[#0F172A] border-b border-[#E2E8F0]"
                    >
                      {cls.replace(/_/g, ' ')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {evalClasses.map((actualCls, rIdx) => (
                  <tr key={actualCls} className="border-b border-[#E2E8F0] last:border-b-0">
                    <td className="p-2 text-[11px] font-semibold tabular-mono text-[#0F172A] whitespace-nowrap">
                      {actualCls}
                    </td>
                    {evalClasses.map((predCls, cIdx) => {
                      const val = evaluation.confusionMatrix[rIdx]?.[cIdx] ?? 0;
                      const isDiag = rIdx === cIdx;
                      const intensity = val / maxMatrixVal;
                      const bgStyle =
                        val === 0
                          ? '#F8FAFC'
                          : isDiag
                            ? `rgba(79, 70, 229, ${0.14 + intensity * 0.78})`
                            : `rgba(245, 158, 11, ${0.18 + intensity * 0.65})`;
                      const textColor = val > 0 && intensity > 0.5 ? '#FFFFFF' : '#0F172A';

                      return (
                        <td key={predCls} className="p-1">
                          <div
                            onMouseEnter={() => setHoveredCell({ actual: rIdx, pred: cIdx, count: val })}
                            onMouseLeave={() => setHoveredCell(null)}
                            style={{ backgroundColor: bgStyle, color: textColor }}
                            className="h-11 rounded-lg border border-[#E2E8F0]/80 flex items-center justify-center tabular-mono font-semibold text-sm transition-colors"
                          >
                            {val}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Per-class Precision / Recall / F1 */}
          <div className="pt-3 border-t border-[#E2E8F0]">
            <h3 className="text-xs font-semibold text-[#0F172A] mb-2">Metrik Evaluasi per Kelas</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B] text-[11px]">
                    <th className="py-1.5 text-left font-medium">Kelas</th>
                    <th className="py-1.5 text-right font-medium">Support</th>
                    <th className="py-1.5 text-right font-medium">Precision</th>
                    <th className="py-1.5 text-right font-medium">Recall</th>
                    <th className="py-1.5 text-right font-medium">F1-Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {evaluation.perClassMetrics.map((m) => (
                    <tr key={m.className}>
                      <td className="py-1.5 tabular-mono font-medium text-[#0F172A]">{m.className}</td>
                      <td className="py-1.5 text-right tabular-mono text-[#64748B]">{m.support}</td>
                      <td className="py-1.5 text-right tabular-mono text-[#0F172A]">{(m.precision * 100).toFixed(1)}%</td>
                      <td className="py-1.5 text-right tabular-mono text-[#0F172A]">{(m.recall * 100).toFixed(1)}%</td>
                      <td className="py-1.5 text-right tabular-mono font-semibold text-[#4F46E5]">{(m.f1 * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Feature Importance + Architecture */}
        <section className="xl:col-span-5 bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">Top 10 Fitur Terpenting (dari 48 Fitur)</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Kontribusi 12 pita Log-dB FFT, Rolloff 50%/85%/95%, Centroid, Bandwidth, Dominant Freq, Flatness, Flux, Crest Factor, RMS, ZCR (Mean &amp; Std), RMS CV, dan RMS P90/P50.
            </p>
          </div>

          <div className="space-y-2.5">
            {topImportances.map((item, idx) => (
              <div key={item.feature} className="space-y-1">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="text-[#0F172A] truncate" title={`[${item.featureIndex}] ${item.label}`}>
                    <span className="tabular-mono text-[#64748B] mr-1.5">[{String(item.featureIndex).padStart(2, '0')}]</span>
                    {item.label}
                  </span>
                  <span className="tabular-mono font-semibold text-[#0F172A] shrink-0">
                    {(item.importance * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${(item.importance / maxImp) * 100}%`,
                      backgroundColor: idx < 3 ? '#4F46E5' : '#94A3B8',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-[#E2E8F0] space-y-2 text-xs">
            <h3 className="font-semibold text-[#0F172A]">Spesifikasi Pipeline DSP V2 &amp; Model</h3>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
              <div>
                <dt className="text-[#64748B] text-[11px]">Preprocessing</dt>
                <dd className="tabular-mono font-medium text-[#0F172A]">22.050 Hz Mono · 4s Max-RMS</dd>
              </div>
              <div>
                <dt className="text-[#64748B] text-[11px]">Framing &amp; Window</dt>
                <dd className="tabular-mono font-medium text-[#0F172A]">N_FFT 2048 · Hop 1024</dd>
              </div>
              <div>
                <dt className="text-[#64748B] text-[11px]">Vektor Fitur</dt>
                <dd className="tabular-mono font-medium text-[#0F172A]">48 Fitur (23M+23S+CV+P90/50)</dd>
              </div>
              <div>
                <dt className="text-[#64748B] text-[11px]">Sampel Kalibrasi Lokal</dt>
                <dd data-testid="custom-sample-count" className="tabular-mono font-semibold text-[#4F46E5]">
                  {customSamples.length} sampel
                </dd>
              </div>
            </dl>
          </div>
        </section>
      </div>

      {/* Real Model & Parameter Comparison Experiment Section */}
      <section
        data-testid="model-benchmark-section"
        className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5 print-break-inside-avoid"
      >
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 border-b border-[#E2E8F0] pb-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-[#4F46E5]" />
              <h2 className="text-base font-semibold text-[#0F172A]">
                Perbandingan Model &amp; Parameter (Eksperimen Nyata)
              </h2>
            </div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Membandingkan metrik nyata model <strong>UrbanSound8K V2 (Cloud/JSON, 100 trees, Fold-10)</strong> dengan hasil pelatihan langsung <span className="tabular-mono">RandomForestClassifier</span> pada dataset lokal 48 Fitur ({100 + customSamples.length} sampel) beserta durasi latih riil (<span className="tabular-mono">ms</span>).
            </p>
          </div>

          <button
            type="button"
            data-testid="run-parameter-benchmark-btn"
            disabled={isBenchmarkRunning}
            onClick={onRunParameterBenchmark}
            className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 no-print"
          >
            {isBenchmarkRunning ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            {isBenchmarkRunning
              ? 'Menjalankan Benchmark...'
              : 'Jalankan Benchmark Parameter (15 / 25 / 45 Trees)'}
          </button>
        </div>

        {/* Real Benchmark Comparison Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse" data-testid="benchmark-comparison-table">
            <thead>
              <tr className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-[11px] text-[#64748B]">
                <th className="py-2.5 px-3 text-left font-medium">Konfigurasi Model</th>
                <th className="py-2.5 px-3 text-left font-medium">Fitur &amp; Split</th>
                <th className="py-2.5 px-3 text-right font-medium">Trees</th>
                <th className="py-2.5 px-3 text-right font-medium">Train / Test</th>
                <th className="py-2.5 px-3 text-right font-medium">Accuracy</th>
                <th className="py-2.5 px-3 text-right font-medium">Macro Precision</th>
                <th className="py-2.5 px-3 text-right font-medium">Macro Recall</th>
                <th className="py-2.5 px-3 text-right font-medium">Macro F1</th>
                <th className="py-2.5 px-3 text-right font-medium">Durasi</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {comparisonRows.map((row) => {
                const isCloud = row.source === 'cloud_v2';
                const isManual = row.source === 'manual_local';
                return (
                  <tr
                    key={row.id}
                    className={isCloud ? 'bg-[#EEF2FF]/35' : 'hover:bg-[#F8FAFC]'}
                  >
                    <td className="py-2.5 px-3 font-medium text-[#0F172A] whitespace-nowrap">
                      <div className="inline-flex items-center gap-2">
                        <span>{row.label}</span>
                        {isCloud && (
                          <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-[#ECFDF5] text-[#059669] border border-[#A7F3D0]">
                            Cloud V2
                          </span>
                        )}
                        {isManual && (
                          <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-[#EEF2FF] text-[#4F46E5] border border-[#C7D2FE]">
                            Lokal
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-3 tabular-mono text-[#64748B] whitespace-nowrap">
                      {row.featureCount}F · {row.splitLabel}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono font-medium text-[#0F172A]">
                      {row.nTrees}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono text-[#64748B] whitespace-nowrap">
                      {row.trainCount.toLocaleString('id-ID')} / {row.testCount.toLocaleString('id-ID')}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono font-bold text-[#4F46E5]">
                      {(row.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono text-[#0F172A]">
                      {(row.macroPrecision * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono text-[#0F172A]">
                      {(row.macroRecall * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono font-semibold text-[#10B981]">
                      {(row.macroF1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-mono text-[#64748B] whitespace-nowrap">
                      {row.durationMs !== null ? `${row.durationMs.toFixed(1)} ms` : 'Pre-trained'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Visual Comparison Bar Chart (Accuracy vs Macro F1) */}
        <div className="pt-3 border-t border-[#E2E8F0] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[#0F172A]">Grafik Perbandingan Accuracy &amp; Macro F1</span>
            <div className="flex items-center gap-4 text-[11px] text-[#64748B]">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#4F46E5]" />
                Accuracy (%)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#10B981]" />
                Macro F1 (%)
              </span>
            </div>
          </div>

          <div className="space-y-3">
            {comparisonRows.map((row) => {
              const accPct = Math.max(0, Math.min(100, row.accuracy * 100));
              const f1Pct = Math.max(0, Math.min(100, row.macroF1 * 100));
              return (
                <div key={`bar-${row.id}`} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-medium text-[#0F172A] truncate">
                      {row.label} <span className="tabular-mono text-[#64748B]">({row.splitLabel})</span>
                    </span>
                    <span className="tabular-mono text-[#64748B] shrink-0">
                      Acc <strong className="text-[#4F46E5]">{accPct.toFixed(2)}%</strong> · F1{' '}
                      <strong className="text-[#10B981]">{f1Pct.toFixed(1)}%</strong>
                      {row.durationMs !== null ? ` · ${row.durationMs.toFixed(1)} ms` : ''}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-1">
                    <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-[#4F46E5] transition-all duration-300"
                        style={{ width: `${accPct}%` }}
                      />
                    </div>
                    <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-[#10B981] transition-all duration-300"
                        style={{ width: `${f1Pct}%` }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <p className="text-[11px] text-[#64748B] leading-relaxed">
            Catatan metodologi: UrbanSound8K V2 dievaluasi pada 489 klip lapangan resmi (Fold-10), sedangkan konfigurasi RF Lokal dievaluasi pada dataset kalibrasi lokal 48 Fitur ({100 + customSamples.length} sampel). Perbedaan akurasi mencerminkan kompleksitas akustik lapangan vs korpus sintetis/kalibrasi lokal.
          </p>
        </div>
      </section>

      {/* Add Custom Calibration Samples & Retrain Local Model Panel */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5 print-break-inside-avoid">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 border-b border-[#E2E8F0] pb-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Tambah Sampel Kalibrasi / Rekaman Sendiri
              </h2>
              {pendingRetrainCount > 0 && (
                <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-semibold bg-[#FEF2F2] text-[#DC2626] border border-[#FECACA] tabular-mono">
                  {pendingRetrainCount} sampel belum di-retrain
                </span>
              )}
            </div>
            <p className="text-xs text-[#64748B] mt-0.5">
              Tambahkan audio rekaman lapangan atau berkas WAV Anda ke dataset kalibrasi lokal 48 Fitur, lalu latih ulang Random Forest lokal.
            </p>
          </div>
          <button
            type="button"
            disabled={isRetraining}
            onClick={onRetrainModel}
            className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap shrink-0 no-print"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isRetraining ? 'animate-spin' : ''}`} />
            Latih Ulang Model Lokal
          </button>
        </div>

        {/* Active Inference Mode Clarity Banner */}
        {externalModel && isExternalActive && (
          <div
            data-testid="active-model-clarity-notice"
            className={`flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 rounded-lg border px-3.5 py-3 text-xs ${
              hasRetrainedLocalWhileExternal
                ? 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]'
                : 'border-[#C7D2FE] bg-[#EEF2FF]/60 text-[#3730A3]'
            }`}
          >
            <div className="flex items-start gap-2">
              <Info className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="leading-relaxed">
                {hasRetrainedLocalWhileExternal ? (
                  <>
                    <strong>Model Lokal selesai dilatih ulang</strong> ({localEvaluation.nTrees} trees · Akurasi{' '}
                    <span className="tabular-mono font-semibold">{(localEvaluation.accuracy * 100).toFixed(2)}%</span>), tetapi{' '}
                    <strong>model inferensi aktif saat ini masih UrbanSound8K V2 (Cloud)</strong> agar model Cloud tidak hilang.
                  </>
                ) : (
                  <>
                    Model inferensi aktif saat ini adalah <strong>UrbanSound8K V2 (Cloud)</strong>. Menekan{' '}
                    <em>Latih Ulang Model Lokal</em> akan memperbarui model lokal tanpa menghapus model Cloud V2.
                  </>
                )}
              </div>
            </div>
            <button
              type="button"
              data-testid="activate-local-retrained-btn"
              onClick={() => onSwitchInferenceMode('local')}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap shrink-0 no-print"
            >
              Aktifkan Model Lokal Hasil Latih
            </button>
          </div>
        )}

        {externalModel && !isExternalActive && (
          <div
            data-testid="local-mode-active-notice"
            className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-3 text-xs text-[#065F46]"
          >
            <div className="flex items-start gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-[#059669]" />
              <div className="leading-relaxed">
                Inferensi saat ini menggunakan <strong>Model Lokal Hasil Latih</strong> ({localEvaluation.nTrees} trees · 48 Fitur). Model <strong>UrbanSound8K V2 (Cloud)</strong> tetap tersimpan di IndexedDB dan dapat diaktifkan kembali kapan saja.
              </div>
            </div>
            <button
              type="button"
              onClick={() => onSwitchInferenceMode('external')}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-[#059669] bg-white hover:bg-[#F8FAFC] border border-[#A7F3D0] rounded-lg transition-colors whitespace-nowrap shrink-0 no-print"
            >
              Kembali ke UrbanSound8K V2 (Cloud)
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-7 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor="target-class-select" className="block text-xs font-medium text-[#0F172A] mb-1">
                  Label Kelas Target Sampel
                </label>
                <select
                  id="target-class-select"
                  value={selectedLabel}
                  onChange={(e) => setSelectedLabel(e.target.value as MachineClass)}
                  className="w-full rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#0F172A] tabular-mono focus:outline-none focus:border-[#4F46E5]"
                >
                  {MACHINE_CLASSES.map((cls) => (
                    <option key={cls} value={cls}>
                      {cls} — {MACHINE_CLASS_META[cls].labelId}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label htmlFor="ntrees-select" className="block text-xs font-medium text-[#0F172A] mb-1">
                    Jumlah Trees
                  </label>
                  <select
                    id="ntrees-select"
                    value={nTrees}
                    onChange={(e) => onChangeNTrees(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E2E8F0] bg-white px-2.5 py-2 text-xs tabular-mono text-[#0F172A] focus:outline-none focus:border-[#4F46E5]"
                  >
                    <option value={15}>15 trees</option>
                    <option value={25}>25 trees</option>
                    <option value={45}>45 trees</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="split-ratio-select" className="block text-xs font-medium text-[#0F172A] mb-1">
                    Train/Test Split
                  </label>
                  <select
                    id="split-ratio-select"
                    value={trainRatio}
                    onChange={(e) => onChangeTrainRatio(Number(e.target.value))}
                    className="w-full rounded-lg border border-[#E2E8F0] bg-white px-2.5 py-2 text-xs tabular-mono text-[#0F172A] focus:outline-none focus:border-[#4F46E5]"
                  >
                    <option value={0.7}>70% / 30%</option>
                    <option value={0.75}>75% / 25%</option>
                    <option value={0.8}>80% / 20%</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={!currentAudio || currentAudio.dsp.isSilent}
                onClick={() => {
                  if (!currentAudio || currentAudio.dsp.isSilent) return;
                  onAddCurrentSample(selectedLabel);
                  setUploadStatus(
                    `Sampel aktif "${currentAudio.sourceName}" ditambahkan ke kelas ${selectedLabel}. Klik "Latih Ulang Model Lokal" untuk menerapkan.`,
                  );
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] disabled:opacity-45 rounded-lg transition-colors whitespace-nowrap"
              >
                <Plus className="w-3.5 h-3.5" />
                Gunakan Audio Aktif Saat Ini
              </button>

              <input
                ref={fileRef}
                type="file"
                accept=".wav,audio/wav,audio/*"
                onChange={handleTrainFileChange}
                className="hidden"
                aria-label="Unggah file audio untuk dataset latih"
              />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
              >
                <Upload className="w-3.5 h-3.5 text-[#64748B]" />
                Unggah WAV Baru ke Dataset
              </button>
            </div>

            {currentAudio && !currentAudio.dsp.isSilent ? (
              <div className="text-[11px] text-[#64748B] tabular-mono">
                Audio aktif siap ditambahkan: <span className="text-[#0F172A] font-medium">{currentAudio.sourceName}</span> (Rolloff 85%{' '}
                {currentAudio.dsp.features.rolloff85Mean.toFixed(0)} Hz · Dominan{' '}
                {currentAudio.dsp.features.dominantFreqMean.toFixed(0)} Hz)
              </div>
            ) : (
              <div className="flex items-center gap-1.5 text-[11px] text-[#64748B]">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                Belum ada audio aktif yang lolos Silence Gate — Anda tetap bisa mengunggah berkas WAV langsung di atas.
              </div>
            )}

            {uploadStatus && (
              <div className="flex items-center gap-2 rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-3 py-2 text-xs text-[#059669]">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span>{uploadStatus}</span>
              </div>
            )}
          </div>

          <div className="lg:col-span-5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-[#0F172A]">Daftar Sampel Kalibrasi ({customSamples.length})</span>
              <span className="text-[11px] text-[#64748B] tabular-mono">+ 100 baseline</span>
            </div>

            {customSamples.length === 0 ? (
              <p className="text-xs text-[#64748B] py-4 text-center">
                Belum ada sampel kalibrasi tambahan. Model lokal menggunakan 100 sampel referensi 48 Fitur (20 per kelas).
              </p>
            ) : (
              <ul className="divide-y divide-[#E2E8F0] max-h-44 overflow-y-auto">
                {customSamples.map((s) => (
                  <li key={s.id} className="py-2 flex items-center justify-between gap-2 text-xs">
                    <div className="min-w-0">
                      <div className="tabular-mono font-medium text-[#0F172A] truncate">{s.sourceName}</div>
                      <div className="text-[11px] text-[#64748B] tabular-mono">
                        Label: <span className="text-[#4F46E5] font-semibold">{s.label}</span> · R85{' '}
                        {s.rolloff85Mean.toFixed(0)} Hz
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onDeleteCustomSample(s.id)}
                      aria-label={`Hapus sampel kalibrasi ${s.sourceName}`}
                      className="p-1.5 text-[#64748B] hover:text-[#DC2626] rounded-md transition-colors shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </section>

      {/* UrbanSound8K Dataset Reference & Subset Verification */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3 border-b border-[#E2E8F0] pb-4">
          <div className="space-y-1 max-w-3xl">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Referensi Dataset UrbanSound8K V2 &amp; Verifikasi 5 Kelas Target
            </h2>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Dataset <strong>UrbanSound8K</strong> (Salamon, Jacoby, &amp; Bello, 2014) mencakup 8.732 klip audio perkotaan (&le; 4 detik) dalam 10 kelas. Pipeline DSP V2 AcousticLab menyeragamkan sinyal ke <span className="tabular-mono">22.050 Hz Mono</span>, mengekstrak 48 Fitur spektral &amp; temporal identik dengan skrip training Python Colab <span className="tabular-mono">urbansound8k-rf-v2-48feat</span>.
            </p>
          </div>
          <a
            href="https://urbansounddataset.weebly.com/urbansound8k.html"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-lg transition-colors whitespace-nowrap shrink-0 self-start"
          >
            Portal UrbanSound8K
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-[11px] text-[#64748B]">
                <th className="py-2.5 px-3 text-left font-medium">Label Kelas</th>
                <th className="py-2.5 px-3 text-center font-medium">Class ID UrbanSound8K</th>
                <th className="py-2.5 px-3 text-left font-medium">Sumber Mesin</th>
                <th className="py-2.5 px-3 text-left font-medium">Profil Frekuensi &amp; Rolloff</th>
                <th className="py-2.5 px-3 text-left font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {referenceClasses.map((cls) => {
                const meta = getClassMeta(cls);
                return (
                  <tr key={cls}>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span className="inline-flex items-center gap-2 tabular-mono font-semibold text-[#0F172A]">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: meta.accentColor }} />
                        {cls}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-center tabular-mono text-[#0F172A]">
                      {meta.urbanSound8kId !== null ? `ID-${meta.urbanSound8kId}` : 'Non-Mesin'}
                    </td>
                    <td className="py-2.5 px-3 text-[#0F172A]">{meta.labelId}</td>
                    <td className="py-2.5 px-3 text-[#64748B]">
                      <div>{meta.shortDesc}</div>
                      <div className="tabular-mono text-[11px] text-[#4F46E5] mt-0.5">{meta.freqProfile}</div>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      {meta.urbanSound8kId !== null ? (
                        <span className="text-[#10B981] font-medium">Terverifikasi UrbanSound8K</span>
                      ) : (
                        <span className="text-[#64748B]">Kelas Pembanding V2</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Matematika 3 Concepts & UrbanSound8K Dataset Documentation */}
      <section
        data-testid="math3-dataset-doc-section"
        className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4 print-break-inside-avoid"
      >
        <div className="flex items-center gap-2 border-b border-[#E2E8F0] pb-3.5">
          <BookOpen className="w-4 h-4 text-[#4F46E5]" />
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">
              Konsep Matematika 3 &amp; Dokumentasi Dataset
            </h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Landasan matematis pemrosesan sinyal digital (DSP), pemodelan Random Forest 48 Fitur, serta protokol evaluasi UrbanSound8K.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
          {/* Card 1: Konsep Matematika 3 */}
          <div className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-4 space-y-3">
            <h3 className="font-semibold text-[#0F172A]">1. Ringkasan Konsep Matematika 3</h3>
            <ul className="space-y-2.5 text-[#475569] leading-relaxed">
              <li>
                <strong className="text-[#0F172A]">Sampling / ADC &amp; Teorema Nyquist:</strong> Sinyal akustik diseragamkan pada laju cuplik{' '}
                <span className="tabular-mono text-[#0F172A]">f_s = 22.050 Hz</span> mono dengan batas frekuensi Nyquist{' '}
                <span className="tabular-mono text-[#0F172A]">f_N = 11.025 Hz</span>. Klip berdurasi &gt; 4,0 detik dipotong pada jendela 4,0 detik berenergi RMS tertinggi (langkah 0,25 dtk), dilanjutkan penghapusan DC offset dan normalisasi peak.
              </li>
              <li>
                <strong className="text-[#0F172A]">DFT / FFT Cooley-Tukey Radix-2:</strong> Framing dengan{' '}
                <span className="tabular-mono text-[#0F172A]">N_FFT = 2048</span>,{' '}
                <span className="tabular-mono text-[#0F172A]">HOP = 1024</span> (overlap 50%), serta fungsi jendela Hann{' '}
                <span className="tabular-mono text-[#0F172A]">w[n] = 0,5(1 − cos(2πn/(N−1)))</span> untuk meredam kebocoran spektral. Hanya frame aktif (<span className="tabular-mono">frameRms ≥ 0,05 × maxFrameRms</span>) yang dianalisis.
              </li>
              <li>
                <strong className="text-[#0F172A]">48 Fitur Spektral &amp; Statistik:</strong> 23 fitur per frame aktif — 12 pita energi Log-dB FFT (20 Hz–11.025 Hz), Spectral Rolloff 50% / 85% / 95%, Centroid, Bandwidth, Dominant Frequency, Flatness, Flux, Crest Factor, Frame RMS, dan Zero-Crossing Rate (ZCR) — diagregasi menjadi 23 Mean (<span className="tabular-mono">[0..22]</span>) + 23 Standar Deviasi Populasi <span className="tabular-mono">ddof=0</span> (<span className="tabular-mono">[23..45]</span>), ditambah <span className="tabular-mono">rms_cv</span> (<span className="tabular-mono">[46]</span>) dan <span className="tabular-mono">rms_p90_p50</span> (<span className="tabular-mono">[47]</span>).
              </li>
              <li>
                <strong className="text-[#0F172A]">Random Forest (CART Gini Impurity) &amp; Confusion Matrix:</strong> Ensemble 100 pohon keputusan (CART) memisahkan fitur berdasarkan penurunan Gini Impurity (<span className="tabular-mono">G = 1 − Σ p_k²</span>). Kinerja dievaluasi menggunakan Confusion Matrix 5×5 untuk menghitung Accuracy, Precision, Recall, dan Macro F1-Score.
              </li>
            </ul>
          </div>

          {/* Card 2: Dokumentasi & Lisensi UrbanSound8K */}
          <div className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-4 space-y-3">
            <h3 className="font-semibold text-[#0F172A]">2. Dokumentasi, Lisensi &amp; Protokol Split Dataset</h3>
            <ul className="space-y-2.5 text-[#475569] leading-relaxed">
              <li>
                <strong className="text-[#0F172A]">Sitasi Resmi:</strong> Salamon, J., Jacoby, C., &amp; Bello, J. P. (2014).{' '}
                <em>A Dataset and Taxonomy for Urban Sound Research</em>. Proceedings of the 22nd ACM International Conference on Multimedia (ACM-MM), hlm. 1041–1044.
              </li>
              <li>
                <strong className="text-[#0F172A]">Lisensi Penggunaan:</strong> Dataset UrbanSound8K didistribusikan untuk keperluan riset dan akademik non-komersial di bawah lisensi{' '}
                <strong className="text-[#0F172A]">Creative Commons Attribution-NonCommercial (CC BY-NC)</strong>.
              </li>
              <li>
                <strong className="text-[#0F172A]">Protokol Split Fold-10 (Bebas Data Leakage):</strong> Evaluasi model V2 mengikuti partisi 10-fold resmi UrbanSound8K — Fold 1–9 (<span className="tabular-mono font-medium text-[#0F172A]">4.511 sampel latih</span>) dan Fold 10 (<span className="tabular-mono font-medium text-[#0F172A]">489 sampel uji</span>). Klip dari rekaman sumber yang sama dikunci dalam satu fold agar tidak terjadi <em>data leakage</em> antara latih dan uji.
              </li>
              <li>
                <strong className="text-[#0F172A]">Rasionalisasi 5 Kelas Target:</strong> Tiga kelas merepresentasikan mesin berputar/kontinu (<span className="tabular-mono">engine_idling</span>, <span className="tabular-mono">drilling</span>, <span className="tabular-mono">air_conditioner</span>), kelas{' '}
                <span className="tabular-mono font-semibold text-[#0F172A]">jackhammer</span> disertakan sebagai pembanding mesin konstruksi impulsif/perkusif terhadap pola harmonik mesin berputar, dan{' '}
                <span className="tabular-mono font-semibold text-[#0F172A]">non_mesin</span> berfungsi sebagai kelas latar non-mesin perkotaan.
              </li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
