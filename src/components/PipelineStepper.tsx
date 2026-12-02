import { Check } from 'lucide-react';
import type { PipelineStageIndex } from '../types/acoustic';

interface PipelineStepperProps {
  activeStage: PipelineStageIndex;
  totalFrames?: number;
  processingTimeMs?: number;
}

const STAGES = [
  { id: 1, title: '1. Input Audio' },
  { id: 2, title: '2. Validasi Format & Sampling' },
  { id: 3, title: '3. Framing & Windowing' },
  { id: 4, title: '4. Ekstraksi FFT & Rolloff' },
  { id: 5, title: '5. Prediksi Random Forest' },
  { id: 6, title: '6. Simpan ke Sheets' },
] as const;

export function PipelineStepper({
  activeStage,
  totalFrames,
  processingTimeMs,
}: PipelineStepperProps) {
  const mappedStage = Math.min(6, activeStage);

  return (
    <section
      aria-label="Tahapan Pipeline DSP dan Machine Learning"
      className="bg-white border border-[#E2E8F0] rounded-xl px-5 py-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2 text-xs text-[#64748B]">
          <span className="font-semibold text-[#0F172A]">Alur Pipeline Sinyal &amp; Klasifikasi</span>
          <span aria-hidden="true">·</span>
          <span className="tabular-mono">
            {activeStage === 0
              ? 'Menunggu sinyal audio'
              : activeStage >= 6
                ? `Selesai (${totalFrames ?? 0} frame · ${(processingTimeMs ?? 0).toFixed(1)} ms)`
                : `Tahap ${mappedStage} dari 6`}
          </span>
        </div>
        <div className="text-[11px] text-[#64748B] tabular-mono">
          Hann Window · 2048 smp · Hop 1024 · 48 Fitur (V2) · Rolloff 50/85/95%
        </div>
      </div>

      <ol className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        {STAGES.map((stage) => {
          const isCompleted = mappedStage >= stage.id;
          const isCurrent = mappedStage === stage.id && activeStage > 0;
          return (
            <li
              key={stage.id}
              className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 transition-colors ${
                isCurrent
                  ? 'border-[#4F46E5] bg-[#EEF2FF]'
                  : isCompleted
                    ? 'border-[#10B981]/35 bg-[#ECFDF5]/60'
                    : 'border-[#E2E8F0] bg-[#F8FAFC]'
              }`}
            >
              <span
                className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold tabular-mono ${
                  isCurrent
                    ? 'bg-[#4F46E5] text-white'
                    : isCompleted
                      ? 'bg-[#10B981] text-white'
                      : 'bg-[#E2E8F0] text-[#64748B]'
                }`}
              >
                {isCompleted && !isCurrent ? <Check className="h-2.5 w-2.5" /> : stage.id}
              </span>
              <span
                className={`text-[11px] leading-tight font-medium ${
                  isCurrent ? 'text-[#4F46E5]' : isCompleted ? 'text-[#0F172A]' : 'text-[#64748B]'
                }`}
              >
                {stage.title}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
