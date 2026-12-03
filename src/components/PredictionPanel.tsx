import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  CloudUpload,
  Database,
  Loader2,
  AlertCircle,
  PlusCircle,
  Printer,
  VolumeX,
  Sliders,
  Trash2,
  HelpCircle,
} from 'lucide-react';
import {
  getClassMeta,
  MACHINE_CLASSES,
  type DspAnalysisResult,
  type HistoryRecord,
  type PredictionResult,
} from '../types/acoustic';
import { getPredictionInsight } from '../ml/randomForest';

interface PredictionPanelProps {
  dsp: DspAnalysisResult | null;
  prediction: PredictionResult | null;
  activeRecord: HistoryRecord | null;
  activeClasses: string[];
  activeModelBadge: string;
  micCalibrationCount: number;
  sheetsConfigured: boolean;
  isSyncing: boolean;
  onSaveMicCalibration: (verifiedLabel: string) => void;
  onClearMicCalibration: () => void;
  onSaveToSheets: () => void;
  onOpenSheetsConfig: () => void;
  onJumpToAddSample: () => void;
}

export function PredictionPanel({
  dsp,
  prediction,
  activeRecord,
  activeClasses,
  activeModelBadge,
  micCalibrationCount,
  sheetsConfigured,
  isSyncing,
  onSaveMicCalibration,
  onClearMicCalibration,
  onSaveToSheets,
  onOpenSheetsConfig,
  onJumpToAddSample,
}: PredictionPanelProps) {
  const displayClasses = activeClasses.length > 0 ? activeClasses : [...MACHINE_CLASSES];
  const [selectedCalLabel, setSelectedCalLabel] = useState<string>(
    prediction?.predictedClass ?? displayClasses[0] ?? 'engine_idling',
  );

  useEffect(() => {
    if (prediction?.predictedClass) {
      setSelectedCalLabel(prediction.predictedClass);
    }
  }, [activeRecord?.test_id, prediction?.predictedClass]);

  // Explicit Silence Gate warning state (never force classification as machine sound)
  if (dsp && dsp.isSilent) {
    return (
      <aside
        data-testid="silence-gate-panel"
        className="bg-white border border-[#FECACA] rounded-xl p-5 space-y-4"
      >
        <div className="rounded-lg bg-[#FEF2F2] border border-[#FECACA] p-4 space-y-2.5">
          <div className="flex items-start gap-2.5">
            <span className="w-8 h-8 rounded-lg bg-[#FEE2E2] text-[#DC2626] flex items-center justify-center shrink-0">
              <VolumeX className="w-4 h-4" />
            </span>
            <div>
              <h2 data-testid="silence-gate-title" className="text-sm font-bold text-[#DC2626]">
                Sinyal terlalu lemah / hening
              </h2>
              <p className="text-xs text-[#991B1B] mt-1 leading-relaxed">
                Audio tidak memenuhi ambang energi minimum (peak &lt; 0,005) sehingga sistem menolak klasifikasi paksa sebagai suara mesin.
              </p>
            </div>
          </div>
        </div>

        <div className="space-y-2 text-xs">
          <div className="font-semibold text-[#0F172A]">Diagnostik Silence Gate (Pra-Normalisasi)</div>
          <table className="w-full text-xs border-collapse">
            <tbody className="divide-y divide-[#E2E8F0]">
              <tr>
                <td className="py-1.5 text-[#64748B]">Amplitudo Peak (DC-removed)</td>
                <td className="py-1.5 text-right tabular-mono font-semibold text-[#DC2626]">
                  {dsp.peakAmplitude.toFixed(5)} <span className="text-[#64748B] font-normal">(min 0.005)</span>
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">RMS Mentah (rawRms)</td>
                <td className="py-1.5 text-right tabular-mono text-[#0F172A]">
                  {dsp.rawRms.toFixed(5)}
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Sample Rate Target</td>
                <td className="py-1.5 text-right tabular-mono text-[#0F172A]">
                  {dsp.sampleRate.toLocaleString('id-ID')} Hz Mono
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <p className="text-[11px] text-[#64748B] leading-relaxed pt-2 border-t border-[#E2E8F0]">
          Dekatkan mikrofon ke sumber mesin berputar atau unggah berkas <span className="tabular-mono">.wav</span> dengan sinyal akustik yang jelas agar ekstraksi 48 Fitur dapat dijalankan.
        </p>
      </aside>
    );
  }

  if (!dsp || !prediction) {
    return (
      <aside className="bg-white border border-[#E2E8F0] rounded-xl p-5 h-full flex flex-col justify-between">
        <div className="space-y-3">
          <div className="space-y-1.5">
            <h2 className="text-base font-semibold text-[#0F172A]">Hasil Prediksi Klasifikasi</h2>
            <div className="tabular-mono text-[10px] font-semibold px-2 py-1 rounded-md bg-[#EEF2FF] text-[#4F46E5] inline-block">
              {activeModelBadge}
            </div>
          </div>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Muat sampel simulasi, unggah berkas <span className="tabular-mono">.wav</span>, atau rekam suara mesin dari mikrofon. Audio otomatis diresample ke <span className="tabular-mono">22.050 Hz Mono</span> (segmen 4 dtk RMS tertinggi), melewati Silence Gate, lalu diekstrak 48 Fitur FFT (V2).
          </p>
        </div>

        <div className="mt-6 pt-4 border-t border-[#E2E8F0] space-y-2 text-xs text-[#64748B]">
          <div className="font-semibold text-[#0F172A]">Kelas Target Model Aktif ({displayClasses.length}):</div>
          <ul className="space-y-1.5 tabular-mono text-[11px]">
            {displayClasses.map((cls) => {
              const m = getClassMeta(cls);
              return (
                <li key={cls} className="flex items-center gap-2">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: m.accentColor }}
                  />
                  <span>
                    {cls} ({m.urbanSound8kId !== null ? `ID ${m.urbanSound8kId}` : 'Non-Mesin / Pembanding'})
                  </span>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="mt-4 pt-3 border-t border-[#E2E8F0]">
          <div
            data-testid="validity-note-box"
            className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3 space-y-1"
          >
            <div className="text-[11px] font-semibold text-[#0F172A]">Catatan Validitas</div>
            <p className="text-[11px] text-[#64748B] leading-relaxed">
              Prototipe indikatif untuk keperluan akademik (Matematika 3) berbasis subset kelas UrbanSound8K (evaluasi Fold-10). Bukan sertifikasi alat ukur dan tidak mengklaim diagnosis kerusakan fisik mesin.
            </p>
          </div>
        </div>
      </aside>
    );
  }

  const meta = getClassMeta(prediction.predictedClass);
  const syncStatus = activeRecord?.syncStatus ?? 'local';
  const insight = getPredictionInsight(prediction, displayClasses);
  const probClassesForCal = insight.ranked.map((r) => r.className);

  return (
    <aside className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5 print-break-inside-avoid">
      {/* Primary Prediction Result */}
      <div className="border-b border-[#E2E8F0] pb-4">
        <div className="flex items-center justify-between gap-2 text-xs text-[#64748B]">
          <span className="inline-flex items-center gap-1.5 min-w-0">
            <span className="whitespace-nowrap">Kelas Terdeteksi</span>
            <span className="tabular-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-[#EEF2FF] text-[#4F46E5] whitespace-nowrap shrink-0">
              {prediction.modelSource === 'urbansound8k_json' ? 'V2 · 48 Fitur' : 'RF Lokal · 48F'}
            </span>
          </span>
          {activeRecord && (
            <span className="tabular-mono text-[11px] text-[#64748B] whitespace-nowrap shrink-0">
              {activeRecord.test_id}
            </span>
          )}
        </div>

        <div className="mt-2 flex items-baseline justify-between gap-3">
          <div>
            <div
              data-testid="predicted-class-name"
              className="text-xl font-bold tracking-tight text-[#0F172A] tabular-mono"
            >
              {prediction.predictedClass}
            </div>
            <div className="text-xs font-medium text-[#64748B] mt-0.5">{meta.labelId}</div>
          </div>
          <div className="text-right shrink-0">
            <div
              data-testid="predicted-confidence"
              className={`text-2xl font-bold tabular-mono ${
                insight.isAmbiguous ? 'text-[#D97706]' : 'text-[#4F46E5]'
              }`}
            >
              {prediction.confidencePct.toFixed(1)}
              <span className="text-xs font-medium text-[#64748B] ml-0.5">%</span>
            </div>
            <div className="text-[10px] text-[#64748B]">Confidence</div>
          </div>
        </div>

        <p className="text-xs text-[#64748B] mt-2.5 leading-relaxed">{meta.shortDesc}</p>

        {/* Subtle Ambiguity Notice when top confidence < 45%, highlighting Top 2 Candidates */}
        {insight.isAmbiguous && insight.topTwo.length >= 2 && (
          <div
            data-testid="ambiguous-signal-notice"
            className="mt-3 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2.5 space-y-1.5"
          >
            <div className="flex items-start gap-2 text-xs text-[#92400E]">
              <HelpCircle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#D97706]" />
              <div className="leading-relaxed">
                <span className="font-semibold">Sinyal terdeteksi ambigu</span>{' '}
                <span className="text-[#B45309]">(confidence teratas &lt; 45%).</span>{' '}
                Pertimbangkan 2 kandidat kelas teratas berikut:
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 pl-5">
              {insight.topTwo.map((cand, idx) => (
                <span
                  key={cand.className}
                  data-testid={`top-candidate-${idx + 1}`}
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold tabular-mono border ${
                    idx === 0
                      ? 'bg-white border-[#C7D2FE] text-[#4F46E5]'
                      : 'bg-white border-[#FCD34D] text-[#B45309]'
                  }`}
                >
                  <span>#{cand.rank}</span>
                  <span>{cand.className}</span>
                  <span>({cand.probability.toFixed(1)}%)</span>
                </span>
              ))}
            </div>
          </div>
        )}

        {prediction.calibrationApplied && (
          <div
            data-testid="calibration-fusion-badge"
            className="mt-2.5 flex items-center justify-between gap-2 rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-2.5 py-1.5 text-[11px] text-[#059669]"
          >
            <span className="font-medium">Fusi RF + Kalibrasi Mic aktif</span>
            <span className="tabular-mono font-semibold">
              Cos {prediction.bestCalibrationSimilarity?.toFixed(1)}% · bobot {prediction.calibrationWeightPct?.toFixed(0)}%
            </span>
          </div>
        )}
      </div>

      {/* Ranked Class Probability Bars (Always All 5 Classes, Sorted Descending) */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-[#0F172A]">
            Urutan Probabilitas ({insight.ranked.length} Kelas)
          </span>
          <span className="text-[11px] text-[#64748B] tabular-mono">
            {prediction.calibrationApplied ? 'RF + Cosine' : 'Tertinggi → Terendah'}
          </span>
        </div>

        <div data-testid="ranked-probabilities-list" className="space-y-1.5">
          {insight.ranked.map((item) => {
            const isTop1 = item.rank === 1;
            const isTop2Ambiguous = insight.isAmbiguous && item.rank === 2;
            const isHighlighted = isTop1 || isTop2Ambiguous;
            const barColor = isTop1
              ? '#4F46E5'
              : isTop2Ambiguous
                ? '#F59E0B'
                : '#CBD5E1';

            return (
              <div
                key={item.className}
                data-testid={`prob-row-rank-${item.rank}`}
                className={`rounded-lg px-2 py-1.5 space-y-1 transition-colors ${
                  isTop2Ambiguous
                    ? 'bg-[#FFFBEB]/80 border border-[#FDE68A]/70'
                    : isTop1 && insight.isAmbiguous
                      ? 'bg-[#EEF2FF]/70 border border-[#C7D2FE]/70'
                      : ''
                }`}
              >
                <div className="flex items-center justify-between text-xs gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 tabular-mono min-w-0 ${
                      isHighlighted ? 'font-semibold text-[#0F172A]' : 'text-[#64748B]'
                    }`}
                  >
                    <span
                      className={`text-[10px] w-4 text-left shrink-0 ${
                        isTop1
                          ? 'text-[#4F46E5] font-bold'
                          : isTop2Ambiguous
                            ? 'text-[#D97706] font-bold'
                            : 'text-[#94A3B8]'
                      }`}
                    >
                      #{item.rank}
                    </span>
                    <span className="truncate">{item.className}</span>
                    {isTop2Ambiguous && (
                      <span className="text-[9px] font-sans font-semibold px-1 py-0.2 rounded bg-[#FEF3C7] text-[#B45309] shrink-0">
                        Kandidat #2
                      </span>
                    )}
                  </span>
                  <span
                    className={`tabular-mono shrink-0 ${
                      isTop1
                        ? 'font-semibold text-[#4F46E5]'
                        : isTop2Ambiguous
                          ? 'font-semibold text-[#D97706]'
                          : 'text-[#64748B]'
                    }`}
                  >
                    {item.probability.toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{
                      width: `${Math.max(0, Math.min(100, item.probability))}%`,
                      backgroundColor: barColor,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Save as Microphone Calibration Sample (Cosine Similarity Fusion) */}
      <div className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5 space-y-2.5 no-print">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#0F172A]">
            <Sliders className="w-3.5 h-3.5 text-[#4F46E5]" />
            Kalibrasi Mikrofon Ruangan
          </span>
          <div className="flex items-center gap-1.5">
            <span
              data-testid="mic-calibration-count"
              className="tabular-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-white border border-[#E2E8F0] text-[#4F46E5]"
            >
              {micCalibrationCount} sampel
            </span>
            {micCalibrationCount > 0 && (
              <button
                type="button"
                onClick={onClearMicCalibration}
                title="Hapus semua sampel kalibrasi mikrofon"
                aria-label="Hapus semua sampel kalibrasi mikrofon"
                className="p-1 text-[#64748B] hover:text-[#DC2626] rounded transition-colors"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>

        <p className="text-[11px] text-[#64748B] leading-relaxed">
          Pilih label mesin sebenarnya untuk menggabungkan skor Random Forest V2 (48 Fitur) dengan kemiripan kosinus sampel mikrofon ruangan Anda.
        </p>

        <div className="space-y-2">
          <select
            aria-label="Pilih label sebenarnya untuk kalibrasi mikrofon"
            data-testid="mic-calibration-label-select"
            value={selectedCalLabel}
            onChange={(e) => setSelectedCalLabel(e.target.value)}
            className="w-full rounded-lg border border-[#E2E8F0] bg-white px-2.5 py-1.5 text-xs tabular-mono text-[#0F172A] focus:outline-none focus:border-[#4F46E5]"
          >
            {probClassesForCal.map((cls) => (
              <option key={cls} value={cls}>
                {cls}
              </option>
            ))}
          </select>
          <button
            type="button"
            data-testid="save-mic-calibration-btn"
            onClick={() => onSaveMicCalibration(selectedCalLabel)}
            className="w-full px-3 py-2 text-xs font-semibold text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-lg transition-colors whitespace-nowrap"
          >
            Simpan sebagai Sampel Kalibrasi Mikrofon
          </button>
        </div>
      </div>

      {/* DSP Feature Table (48-Feature V2 Pipeline Summary) */}
      <div className="space-y-2 pt-3 border-t border-[#E2E8F0]">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-[#0F172A]">Ringkasan Fitur DSP (48 Fitur)</span>
          <span className="text-[11px] text-[#64748B] tabular-mono">Mean ± Std</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <tbody className="divide-y divide-[#E2E8F0]">
              <tr>
                <td className="py-1.5 text-[#64748B]">Dominant Frequency</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.dominantFreqMean.toFixed(1)} ± {dsp.features.dominantFreqStd.toFixed(0)} Hz
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Spectral Rolloff (50%)</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.rolloff50Mean.toFixed(1)} ± {dsp.features.rolloff50Std.toFixed(0)} Hz
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Spectral Rolloff (85%)</td>
                <td className="py-1.5 text-right tabular-mono font-semibold text-[#D97706]">
                  {dsp.features.rolloff85Mean.toFixed(1)} ± {dsp.features.rolloff85Std.toFixed(0)} Hz
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Spectral Rolloff (95%)</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.rolloff95Mean.toFixed(1)} ± {dsp.features.rolloff95Std.toFixed(0)} Hz
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Centroid / Bandwidth</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.centroidMean.toFixed(0)} · {dsp.features.bandwidthMean.toFixed(0)} Hz
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Flatness / Flux / Crest</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.flatnessMean.toFixed(3)} · {dsp.features.fluxMean.toFixed(3)} · {dsp.features.crestFactorMean.toFixed(2)}
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Frame RMS / ZCR</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.rmsMean.toFixed(4)} · {dsp.features.zcrMean.toFixed(4)}
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">RMS CV / P90:P50</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.features.rmsCv.toFixed(3)} · {dsp.features.rmsP90P50.toFixed(2)}×
                </td>
              </tr>
              <tr>
                <td className="py-1.5 text-[#64748B]">Frame Aktif</td>
                <td className="py-1.5 text-right tabular-mono font-medium text-[#0F172A]">
                  {dsp.activeFrames} / {dsp.totalFrames} ({dsp.frameSize} smp)
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Catatan Validitas Akademik */}
      <div
        data-testid="validity-note-box"
        className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3 space-y-1 print-break-inside-avoid"
      >
        <div className="text-[11px] font-semibold text-[#0F172A]">Catatan Validitas</div>
        <p className="text-[11px] text-[#64748B] leading-relaxed">
          Prototipe indikatif untuk keperluan akademik (Matematika 3) berbasis subset kelas UrbanSound8K (evaluasi Fold-10). Bukan sertifikasi alat ukur dan tidak mengklaim diagnosis kerusakan fisik mesin.
        </p>
      </div>

      {/* Actions: Save to Google Sheets + Print PDF + Add to Training */}
      <div className="space-y-2.5 pt-3 border-t border-[#E2E8F0] no-print">
        <div className="flex items-center justify-between text-xs">
          <span className="text-[#64748B]">Status Spreadsheet</span>
          {syncStatus === 'synced' ? (
            <span className="inline-flex items-center gap-1 font-medium text-[#10B981]">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Tercatat di Sheets
            </span>
          ) : syncStatus === 'failed' ? (
            <span className="inline-flex items-center gap-1 font-medium text-[#DC2626]">
              <AlertCircle className="w-3.5 h-3.5" />
              Gagal Sync
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 font-medium text-[#D97706]">
              <Database className="w-3.5 h-3.5" />
              Tersimpan Lokal
            </span>
          )}
        </div>

        <button
          type="button"
          data-testid="save-to-sheets-btn"
          disabled={isSyncing || syncStatus === 'synced'}
          onClick={sheetsConfigured ? onSaveToSheets : onOpenSheetsConfig}
          className={`w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap ${
            syncStatus === 'synced'
              ? 'bg-[#ECFDF5] text-[#059669] border border-[#A7F3D0]'
              : 'bg-[#4F46E5] hover:bg-[#4338CA] text-white'
          }`}
        >
          {isSyncing ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Mengirim ke Google Sheets...
            </>
          ) : syncStatus === 'synced' ? (
            <>
              <CheckCircle2 className="w-3.5 h-3.5" />
              Sudah Tercatat di Google Sheets
            </>
          ) : (
            <>
              <CloudUpload className="w-3.5 h-3.5" />
              Simpan ke Google Sheets
            </>
          )}
        </button>

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
          >
            <Printer className="w-3.5 h-3.5 text-[#64748B]" />
            Cetak Laporan PDF
          </button>
          <button
            type="button"
            onClick={onJumpToAddSample}
            className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-lg transition-colors whitespace-nowrap"
          >
            <PlusCircle className="w-3.5 h-3.5" />
            Ke Dataset Latih
          </button>
        </div>
      </div>
    </aside>
  );
}
