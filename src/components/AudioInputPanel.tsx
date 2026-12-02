import React, { useEffect, useRef, useState } from 'react';
import {
  Download,
  FileAudio,
  Mic,
  Pause,
  Play,
  Square,
  Upload,
  Waves,
  AlertTriangle,
  CheckCircle2,
} from 'lucide-react';
import {
  MACHINE_CLASS_META,
  type MachineClass,
  type WavValidationInfo,
} from '../types/acoustic';
import { encodeWav16Bit, formatBytes } from '../dsp/audioUtils';

interface AudioInputPanelProps {
  onFileSelected: (file: File) => void;
  onMicRecorded: (wavBuffer: ArrayBuffer, samples: Float32Array, sampleRate: number, sourceName: string) => void;
  onSimulateSample: (machineClass: MachineClass) => void;
  validation: WavValidationInfo | null;
  sourceName: string | null;
  totalFrames: number | null;
  activeFrames: number | null;
  audioUrl: string | null;
  notes: string;
  onNotesChange: (notes: string) => void;
  isProcessing: boolean;
  onPlaybackTimeUpdate: (currentTimeSec: number, durationSec: number) => void;
}

type InputTab = 'upload' | 'mic' | 'simulate';

const SIMULATION_BUTTONS: Array<{ id: MachineClass; shortLabel: string; tag: string }> = [
  { id: 'engine_idling', shortLabel: 'Engine Idling', tag: 'ID-5 · 55–350 Hz' },
  { id: 'drilling', shortLabel: 'Drilling', tag: 'ID-4 · 1.0–5.5 kHz' },
  { id: 'air_conditioner', shortLabel: 'Air Conditioner', tag: 'ID-0 · Broadband' },
  { id: 'jackhammer', shortLabel: 'Jackhammer', tag: 'ID-7 · Impulsif' },
];

export function AudioInputPanel({
  onFileSelected,
  onMicRecorded,
  onSimulateSample,
  validation,
  sourceName,
  totalFrames,
  activeFrames,
  audioUrl,
  notes,
  onNotesChange,
  isProcessing,
  onPlaybackTimeUpdate,
}: AudioInputPanelProps) {
  const [activeTab, setActiveTab] = useState<InputTab>('simulate');
  const [isDragging, setIsDragging] = useState(false);

  const [isRecording, setIsRecording] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [recordElapsedMs, setRecordElapsedMs] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const oscCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [audioDuration, setAudioDuration] = useState(0);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const rafRef = useRef<number | null>(null);
  const recStartRef = useRef<number>(0);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setAudioDuration(validation?.durationSec ?? 0);
  }, [audioUrl, validation?.durationSec]);

  useEffect(() => {
    return () => {
      cleanupRecordingResources();
    };
  }, []);

  function cleanupRecordingResources() {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (processorRef.current) {
      try {
        processorRef.current.disconnect();
      } catch {
        // ignore
      }
      processorRef.current = null;
    }
    if (analyserRef.current) {
      try {
        analyserRef.current.disconnect();
      } catch {
        // ignore
      }
      analyserRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
  }

  function drawLiveOscilloscope() {
    const canvas = oscCanvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(200, Math.floor(rect.width));
    const height = Math.max(88, Math.floor(rect.height));

    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const timeData = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(timeData);

    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.moveTo(0, height * 0.25);
    ctx.lineTo(width, height * 0.25);
    ctx.moveTo(0, height * 0.75);
    ctx.lineTo(width, height * 0.75);
    ctx.stroke();

    ctx.strokeStyle = '#4F46E5';
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    const step = width / timeData.length;
    for (let i = 0; i < timeData.length; i++) {
      const x = i * step;
      const y = height / 2 - timeData[i] * (height * 0.44);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.restore();

    setRecordElapsedMs(performance.now() - recStartRef.current);
    rafRef.current = requestAnimationFrame(drawLiveOscilloscope);
  }

  async function startRecording() {
    setMicError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMicError('Browser ini tidak mendukung perekaman mikrofon (MediaDevices API tidak tersedia).');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;

      const processor = ctx.createScriptProcessor(4096, 1, 1);
      chunksRef.current = [];
      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(input));
      };

      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      mediaStreamRef.current = stream;
      audioCtxRef.current = ctx;
      analyserRef.current = analyser;
      processorRef.current = processor;
      recStartRef.current = performance.now();
      setRecordElapsedMs(0);
      setIsRecording(true);

      rafRef.current = requestAnimationFrame(drawLiveOscilloscope);
    } catch (err) {
      cleanupRecordingResources();
      setMicError(
        err instanceof Error
          ? `Akses mikrofon ditolak atau tidak ditemukan: ${err.message}`
          : 'Gagal mengakses mikrofon perangkat.',
      );
    }
  }

  function stopRecordingAndProcess() {
    const sampleRate = audioCtxRef.current?.sampleRate ?? 44100;
    const chunks = chunksRef.current;
    cleanupRecordingResources();
    setIsRecording(false);

    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalLen < Math.floor(sampleRate * 0.15)) {
      setMicError('Durasi rekaman terlalu singkat (< 0,15 detik). Rekam minimal 1 detik untuk analisis stabil.');
      return;
    }

    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const wavBuffer = encodeWav16Bit(merged, sampleRate);
    const now = new Date();
    const pad = (n: number) => String(n).padStart(2, '0');
    const sourceLabel = `rekaman_mic_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}.wav`;

    onMicRecorded(wavBuffer, merged, sampleRate, sourceLabel);
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFileSelected(file);
  }

  function togglePlayPause() {
    const audio = audioRef.current;
    if (!audio || !audioUrl) return;
    if (isPlaying) audio.pause();
    else audio.play().catch(() => {});
  }

  function handleSeek(e: React.ChangeEvent<HTMLInputElement>) {
    const val = parseFloat(e.target.value);
    const audio = audioRef.current;
    if (audio) {
      audio.currentTime = val;
      setCurrentTime(val);
      onPlaybackTimeUpdate(val, audioDuration || validation?.durationSec || 1);
    }
  }

  function formatTimer(ms: number): string {
    const totalSec = ms / 1000;
    const mins = Math.floor(totalSec / 60);
    const secs = Math.floor(totalSec % 60);
    const centis = Math.floor((ms % 1000) / 10);
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(centis).padStart(2, '0')}`;
  }

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5">
      {/* Header & Input Mode Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-[#E2E8F0] pb-4">
        <div>
          <h2 className="text-base font-semibold text-[#0F172A]">Sumber Sinyal Audio</h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            Pilih unggahan berkas WAV, perekaman mikrofon langsung, atau pembangkit simulasi akustik UrbanSound8K.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Pilih metode input audio"
          className="inline-flex items-center gap-1 p-1 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg self-start sm:self-auto"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'simulate'}
            onClick={() => setActiveTab('simulate')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 flex items-center gap-1.5 ${
              activeTab === 'simulate'
                ? 'bg-[#EEF2FF] text-[#4F46E5]'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Waves className="w-3.5 h-3.5" />
            Sampel Uji
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'upload'}
            onClick={() => setActiveTab('upload')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 flex items-center gap-1.5 ${
              activeTab === 'upload'
                ? 'bg-[#EEF2FF] text-[#4F46E5]'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Upload className="w-3.5 h-3.5" />
            Unggah WAV
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'mic'}
            onClick={() => setActiveTab('mic')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 flex items-center gap-1.5 ${
              activeTab === 'mic'
                ? 'bg-[#EEF2FF] text-[#4F46E5]'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Mic className="w-3.5 h-3.5" />
            Rekam Mic
          </button>
        </div>
      </div>

      {/* Mode Content */}
      {activeTab === 'simulate' && (
        <div className="space-y-3">
          <div className="text-xs text-[#64748B]">
            Sampel Uji Cepat (Built-in Acoustic Synthesizer via Web Audio API — 22.050 Hz · 2,5 dtk)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {SIMULATION_BUTTONS.map((btn) => (
              <button
                key={btn.id}
                type="button"
                disabled={isProcessing}
                onClick={() => onSimulateSample(btn.id)}
                className="group text-left rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#4F46E5] hover:bg-[#EEF2FF]/40 px-3.5 py-3 transition-colors focus-visible:outline-2 focus-visible:outline-[#4F46E5]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#0F172A] group-hover:text-[#4F46E5] transition-colors">
                    Simulasi: {btn.shortLabel}
                  </span>
                </div>
                <div className="text-[11px] text-[#64748B] tabular-mono mt-1">{btn.tag}</div>
                <div className="text-[11px] text-[#64748B] mt-1 line-clamp-1">
                  {MACHINE_CLASS_META[btn.id].labelId}
                </div>
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <span className="text-[11px] text-[#64748B]">
              Atau uji kelas pembanding kebisingan latar tanpa sumber mesin dominan:
            </span>
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => onSimulateSample('ambient_urban')}
              className="text-xs font-semibold text-[#4F46E5] hover:text-[#4338CA] hover:underline whitespace-nowrap shrink-0"
            >
              Muat Sampel Pembanding (ambient_urban)
            </button>
          </div>
        </div>
      )}

      {activeTab === 'upload' && (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`rounded-lg border border-dashed p-6 text-center transition-colors ${
            isDragging
              ? 'border-[#4F46E5] bg-[#EEF2FF]/60'
              : 'border-[#CBD5E1] bg-[#F8FAFC] hover:border-[#4F46E5]'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,audio/wav,audio/x-wav,audio/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onFileSelected(f);
              e.target.value = '';
            }}
            className="hidden"
            aria-label="Pilih file audio WAV"
          />
          <FileAudio className="w-7 h-7 mx-auto text-[#4F46E5] mb-2" />
          <p className="text-sm font-semibold text-[#0F172A]">
            Seret dan lepas berkas <span className="tabular-mono">.wav</span> di sini
          </p>
          <p className="text-xs text-[#64748B] mt-1">
            Validasi otomatis sample rate (Hz), jumlah channel, bit depth, dan durasi audio
          </p>
          <button
            type="button"
            disabled={isProcessing}
            onClick={() => fileInputRef.current?.click()}
            className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" />
            Pilih Berkas Audio (.wav)
          </button>
        </div>
      )}

      {activeTab === 'mic' && (
        <div className="space-y-3">
          <div className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-semibold text-[#0F172A]">Osiloskop Mikrofon Real-Time</span>
                <span aria-hidden="true" className="text-[#64748B]">·</span>
                <span className={`tabular-mono text-xs ${isRecording ? 'text-[#DC2626] font-semibold' : 'text-[#64748B]'}`}>
                  {isRecording ? 'MEREKAM' : 'SIAGA'}
                </span>
                <span
                  data-testid="raw-mic-indicator"
                  className={`inline-flex items-center px-2 py-0.5 rounded-md text-[10px] font-medium border ${
                    isRecording
                      ? 'bg-[#ECFDF5] text-[#059669] border-[#A7F3D0]'
                      : 'bg-white text-[#64748B] border-[#E2E8F0]'
                  }`}
                >
                  Mode Akustik Mentah (Noise Suppression: OFF)
                </span>
              </div>
              <div className="tabular-mono text-sm font-semibold text-[#0F172A]">
                {formatTimer(recordElapsedMs)}
              </div>
            </div>

            <div className="h-[96px] w-full border border-[#E2E8F0] rounded-lg bg-white overflow-hidden">
              <canvas
                ref={oscCanvasRef}
                data-testid="live-mic-oscilloscope"
                className="w-full h-full block"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 mt-3">
              <p className="text-[11px] text-[#64748B]">
                Hasil rekaman otomatis dikemas sebagai <span className="tabular-mono">WAV PCM 16-bit</span> dan langsung dianalisis.
              </p>
              {!isRecording ? (
                <button
                  type="button"
                  disabled={isProcessing}
                  onClick={startRecording}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  <Mic className="w-3.5 h-3.5" />
                  Mulai Rekam
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopRecordingAndProcess}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#DC2626] hover:bg-[#B91C1C] rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Hentikan &amp; Analisis
                </button>
              )}
            </div>
          </div>

          {micError && (
            <div role="alert" className="flex items-start gap-2 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-xs text-[#DC2626]">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{micError}</span>
            </div>
          )}
        </div>
      )}

      {/* Notes + Validation & Audio Player */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-3 border-t border-[#E2E8F0]">
        <div className="lg:col-span-5 space-y-1.5">
          <label htmlFor="analysis-notes-input" className="block text-xs font-medium text-[#0F172A]">
            Catatan / Lokasi Pengujian <span className="text-[#64748B] font-normal">(opsional)</span>
          </label>
          <input
            id="analysis-notes-input"
            type="text"
            value={notes}
            onChange={(e) => onNotesChange(e.target.value)}
            placeholder="Area Generator Gedung D4, Ruang Pompa, atau Jarak 2m"
            className="w-full rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#0F172A] placeholder:text-[#64748B] focus:outline-none focus:border-[#4F46E5]"
          />
          {audioUrl && (
            <div className="flex items-center gap-2.5 pt-2">
              <audio
                ref={audioRef}
                src={audioUrl}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                onEnded={() => {
                  setIsPlaying(false);
                  setCurrentTime(0);
                  onPlaybackTimeUpdate(0, audioDuration || validation?.durationSec || 1);
                }}
                onLoadedMetadata={(e) => {
                  const dur = e.currentTarget.duration;
                  if (Number.isFinite(dur) && dur > 0) setAudioDuration(dur);
                }}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  const dur = e.currentTarget.duration || audioDuration || 1;
                  setCurrentTime(t);
                  onPlaybackTimeUpdate(t, dur);
                }}
              />
              <button
                type="button"
                onClick={togglePlayPause}
                aria-label={isPlaying ? 'Jeda pemutaran audio' : 'Putar audio'}
                className="inline-flex items-center justify-center w-8 h-8 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#4F46E5] text-[#0F172A] shrink-0 transition-colors"
              >
                {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              </button>
              <input
                type="range"
                min={0}
                max={audioDuration || validation?.durationSec || 1}
                step={0.01}
                value={currentTime}
                onChange={handleSeek}
                aria-label="Posisi pemutaran audio"
                className="flex-1 accent-[#4F46E5] h-1.5 cursor-pointer"
              />
              <span className="tabular-mono text-[11px] text-[#64748B] whitespace-nowrap">
                {currentTime.toFixed(2)}s / {(audioDuration || validation?.durationSec || 0).toFixed(2)}s
              </span>
              <a
                href={audioUrl}
                download={sourceName || 'sinyal_akustik.wav'}
                aria-label="Unduh berkas WAV"
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] text-[11px] font-medium text-[#0F172A] hover:bg-[#F8FAFC] whitespace-nowrap shrink-0"
              >
                <Download className="w-3 h-3" />
                WAV
              </a>
            </div>
          )}
        </div>

        {/* Format & Sampling Validation Card */}
        <div className="lg:col-span-7 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5">
          <div className="flex items-center justify-between gap-2 mb-2">
            <span className="text-xs font-semibold text-[#0F172A]">Validasi Format &amp; Sampling</span>
            {validation ? (
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                  validation.isValid ? 'text-[#10B981]' : 'text-[#DC2626]'
                }`}
              >
                {validation.isValid ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Tervalidasi
                  </>
                ) : (
                  <>
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Format Bermasalah
                  </>
                )}
              </span>
            ) : (
              <span className="text-[11px] text-[#64748B]">Belum ada berkas dimuat</span>
            )}
          </div>

          {validation ? (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-12 gap-2.5 text-xs">
                <div className="md:col-span-3">
                  <div className="text-[10px] text-[#64748B]">Format</div>
                  <div className="tabular-mono font-medium text-[#0F172A] whitespace-nowrap" title={validation.formatLabel}>
                    {validation.formatLabel}
                  </div>
                </div>
                <div className="md:col-span-2">
                  <div className="text-[10px] text-[#64748B]">Sample Rate</div>
                  <div className="tabular-mono font-medium text-[#0F172A] whitespace-nowrap">
                    {validation.sampleRate.toLocaleString('id-ID')} Hz
                  </div>
                </div>
                <div className="md:col-span-2">
                  <div className="text-[10px] text-[#64748B]">Channel</div>
                  <div className="tabular-mono font-medium text-[#0F172A] whitespace-nowrap">
                    {validation.channels === 1 ? '1 (Mono)' : `${validation.channels} (Stereo)`}
                  </div>
                </div>
                <div className="md:col-span-1">
                  <div className="text-[10px] text-[#64748B]">Bit</div>
                  <div className="tabular-mono font-medium text-[#0F172A] whitespace-nowrap">
                    {validation.bitDepth > 0 ? `${validation.bitDepth}b` : 'F32'}
                  </div>
                </div>
                <div className="md:col-span-2">
                  <div className="text-[10px] text-[#64748B]">Durasi</div>
                  <div className="tabular-mono font-medium text-[#0F172A] whitespace-nowrap">
                    {validation.durationSec.toFixed(2)} dtk
                  </div>
                </div>
                <div className="md:col-span-2">
                  <div className="text-[10px] text-[#64748B]">Frame Aktif</div>
                  <div className="tabular-mono font-semibold text-[#4F46E5] whitespace-nowrap">
                    {activeFrames ?? 0}/{totalFrames ?? 0}
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 mt-2 pt-2 border-t border-[#E2E8F0] text-[11px] text-[#64748B]">
                <span className="tabular-mono truncate max-w-[280px]" title={sourceName ?? ''}>
                  Sumber: {sourceName ?? '-'} ({formatBytes(validation.fileSizeBytes)})
                </span>
                <span className="tabular-mono whitespace-nowrap shrink-0 text-[#4F46E5] font-medium">
                  DSP 22.050 Hz Mono
                </span>
                {validation.warnings.length > 0 && (
                  <span className="text-[#D97706] w-full">{validation.warnings[0]}</span>
                )}
              </div>
            </>
          ) : (
            <p className="text-xs text-[#64748B] py-2">
              Muat sampel simulasi, unggah berkas <span className="tabular-mono">.wav</span>, atau rekam suara dari mikrofon untuk menjalankan validasi header, segmentasi frame, FFT, dan klasifikasi Random Forest.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
