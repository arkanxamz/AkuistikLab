import React, { useEffect, useRef, useState } from 'react';
import type { DspAnalysisResult } from '../types/acoustic';

interface SignalChartsProps {
  dsp: DspAnalysisResult | null;
  playbackRatio: number;
}

type ColormapName = 'inferno' | 'viridis';

function buildColormapLUT(name: ColormapName): Uint8ClampedArray {
  const stops: Array<[number, [number, number, number]]> =
    name === 'inferno'
      ? [
          [0.0, [4, 3, 18]],
          [0.2, [58, 15, 111]],
          [0.4, [139, 34, 106]],
          [0.6, [206, 68, 70]],
          [0.8, [249, 142, 9]],
          [1.0, [252, 255, 164]],
        ]
      : [
          [0.0, [68, 1, 84]],
          [0.2, [59, 82, 139]],
          [0.4, [33, 145, 140]],
          [0.6, [94, 201, 98]],
          [0.8, [189, 223, 38]],
          [1.0, [253, 231, 37]],
        ];

  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const f = (t - s0[0]) / span;
    lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
    lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
    lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
  }
  return lut;
}

const LUT_CACHE: Record<ColormapName, Uint8ClampedArray> = {
  inferno: buildColormapLUT('inferno'),
  viridis: buildColormapLUT('viridis'),
};

function setupHiDpiCanvas(canvas: HTMLCanvasElement): {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
} | null {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(240, Math.floor(rect.width));
  const height = Math.max(140, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.floor(width * dpr);
  const targetH = Math.floor(height * dpr);

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

export function SignalCharts({ dsp, playbackRatio }: SignalChartsProps) {
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const specCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [colormap, setColormap] = useState<ColormapName>('viridis');
  const [resizeTick, setResizeTick] = useState(0);

  const [waveProbe, setWaveProbe] = useState<{ t: number; amp: number } | null>(null);
  const [fftProbe, setFftProbe] = useState<{ freq: number; db: number } | null>(null);
  const [specProbe, setSpecProbe] = useState<{ t: number; freq: number; db: number } | null>(null);

  useEffect(() => {
    const observer = new ResizeObserver(() => {
      setResizeTick((n) => n + 1);
    });
    if (waveCanvasRef.current) observer.observe(waveCanvasRef.current);
    return () => observer.disconnect();
  }, []);

  // 1. Waveform Canvas (Indigo #4F46E5)
  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const setup = setupHiDpiCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    const pad = { left: 48, right: 16, top: 14, bottom: 26 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    const yTicks = [1.0, 0.5, 0, -0.5, -1.0];
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    for (const val of yTicks) {
      const y = pad.top + ((1 - val) / 2) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), pad.left - 6, y);
    }

    const duration = dsp?.durationSec ?? 2.5;
    const xSteps = 5;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= xSteps; i++) {
      const x = pad.left + (i / xSteps) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(((i / xSteps) * duration).toFixed(2) + 's', x, pad.top + plotH + 6);
    }

    ctx.strokeStyle = '#CBD5E1';
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    if (!dsp || dsp.waveformPreview.length === 0) {
      ctx.fillStyle = '#64748B';
      ctx.font = '12px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Belum ada sinyal audio untuk ditampilkan', pad.left + plotW / 2, pad.top + plotH / 2);
      return;
    }

    const data = dsp.waveformPreview;
    ctx.strokeStyle = '#4F46E5';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let i = 0; i < data.length; i++) {
      const x = pad.left + (i / (data.length - 1)) * plotW;
      const y = pad.top + ((1 - data[i]) / 2) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    if (playbackRatio > 0 && playbackRatio <= 1) {
      const px = pad.left + playbackRatio * plotW;
      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
    }
  }, [dsp, playbackRatio, resizeTick]);

  // 2. FFT Spectrum Canvas (Indigo curve + Orange dashed #F59E0B Spectral Rolloff 85% marker)
  useEffect(() => {
    const canvas = fftCanvasRef.current;
    if (!canvas) return;
    const setup = setupHiDpiCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    const pad = { left: 48, right: 16, top: 18, bottom: 26 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    const maxFreq = dsp ? Math.min(8000, dsp.sampleRate / 2) : 8000;
    const minDb = -80;
    const maxDb = 0;

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const dbTicks = [0, -20, -40, -60, -80];
    for (const db of dbTicks) {
      const y = pad.top + ((maxDb - db) / (maxDb - minDb)) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(`${db}`, pad.left - 6, y);
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const freqSteps = 8;
    for (let i = 0; i <= freqSteps; i++) {
      const f = (i / freqSteps) * maxFreq;
      const x = pad.left + (i / freqSteps) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      const label = f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${Math.round(f)}`;
      ctx.fillText(label, x, pad.top + plotH + 6);
    }

    ctx.strokeStyle = '#CBD5E1';
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    if (!dsp || dsp.isSilent) {
      ctx.fillStyle = dsp?.isSilent ? '#DC2626' : '#64748B';
      ctx.font = '12px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        dsp?.isSilent
          ? 'Sinyal terlalu lemah / hening — spektrum FFT tidak diklasifikasikan'
          : 'Spektrum FFT & penanda Rolloff 85% akan tampil di sini',
        pad.left + plotW / 2,
        pad.top + plotH / 2,
      );
      return;
    }

    const freqs = dsp.avgSpectrumFreqs;
    const dbs = dsp.avgSpectrumDb;

    // Soft Indigo fill
    ctx.beginPath();
    let started = false;
    let lastX = pad.left;
    for (let k = 1; k < freqs.length; k++) {
      if (freqs[k] > maxFreq) break;
      const x = pad.left + (freqs[k] / maxFreq) * plotW;
      const clampedDb = Math.max(minDb, Math.min(maxDb, dbs[k]));
      const y = pad.top + ((maxDb - clampedDb) / (maxDb - minDb)) * plotH;
      if (!started) {
        ctx.moveTo(x, pad.top + plotH);
        ctx.lineTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastX = x;
    }
    ctx.lineTo(lastX, pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(79, 70, 229, 0.12)';
    ctx.fill();

    // Indigo curve stroke
    ctx.beginPath();
    started = false;
    for (let k = 1; k < freqs.length; k++) {
      if (freqs[k] > maxFreq) break;
      const x = pad.left + (freqs[k] / maxFreq) * plotW;
      const clampedDb = Math.max(minDb, Math.min(maxDb, dbs[k]));
      const y = pad.top + ((maxDb - clampedDb) / (maxDb - minDb)) * plotH;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = '#4F46E5';
    ctx.lineWidth = 1.65;
    ctx.stroke();

    // Dominant Frequency marker
    const peakHz = dsp.features.dominantFreqMean;
    if (peakHz > 0 && peakHz <= maxFreq) {
      const px = pad.left + (peakHz / maxFreq) * plotW;
      ctx.save();
      ctx.strokeStyle = '#0F172A';
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Spectral Rolloff 85% vertical dashed Orange marker (#F59E0B)
    const rolloffHz = dsp.features.rolloff85Mean;
    if (rolloffHz > 0 && rolloffHz <= maxFreq) {
      const rx = pad.left + (rolloffHz / maxFreq) * plotW;
      ctx.save();
      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(rx, pad.top);
      ctx.lineTo(rx, pad.top + plotH);
      ctx.stroke();
      ctx.restore();

      const label = `Rolloff 85%: ${Math.round(rolloffHz)} Hz`;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const tw = ctx.measureText(label).width + 12;
      const lx = rx + tw + 6 > pad.left + plotW ? rx - tw - 4 : rx + 4;
      ctx.fillStyle = '#F59E0B';
      ctx.beginPath();
      ctx.roundRect(lx, pad.top + 4, tw, 18, 4);
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, lx + 6, pad.top + 13);
    }
  }, [dsp, resizeTick]);

  // 3. Spectrogram Canvas
  useEffect(() => {
    const canvas = specCanvasRef.current;
    if (!canvas) return;
    const setup = setupHiDpiCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    const pad = { left: 48, right: 54, top: 14, bottom: 26 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    const maxFreq = dsp?.spectrogramMaxFreqHz ?? 8000;
    const duration = dsp?.durationSec ?? 2.5;
    const lut = LUT_CACHE[colormap];

    if (dsp && dsp.spectrogramDb.length > 0) {
      const cols = dsp.spectrogramDb.length;
      const rows = dsp.spectrogramDb[0].length;
      const minDb = -75;
      const maxDb = -5;

      const off = document.createElement('canvas');
      off.width = cols;
      off.height = rows;
      const offCtx = off.getContext('2d');
      if (offCtx) {
        const imgData = offCtx.createImageData(cols, rows);
        const pixels = imgData.data;

        for (let c = 0; c < cols; c++) {
          const colData = dsp.spectrogramDb[c];
          for (let r = 0; r < rows; r++) {
            const db = colData[r];
            const norm = Math.max(0, Math.min(1, (db - minDb) / (maxDb - minDb)));
            const lutIdx = Math.floor(norm * 255) * 3;
            const py = rows - 1 - r;
            const pIdx = (py * cols + c) * 4;
            pixels[pIdx] = lut[lutIdx];
            pixels[pIdx + 1] = lut[lutIdx + 1];
            pixels[pIdx + 2] = lut[lutIdx + 2];
            pixels[pIdx + 3] = 255;
          }
        }
        offCtx.putImageData(imgData, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, pad.left, pad.top, plotW, plotH);
      }

      const rollY = pad.top + (1 - Math.min(1, dsp.features.rolloff85Mean / maxFreq)) * plotH;
      ctx.save();
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pad.left, rollY);
      ctx.lineTo(pad.left + plotW, rollY);
      ctx.stroke();
      ctx.restore();
    } else {
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(pad.left, pad.top, plotW, plotH);
      ctx.fillStyle = dsp?.isSilent ? '#DC2626' : '#64748B';
      ctx.font = '12px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        dsp?.isSilent
          ? 'Sinyal terlalu lemah / hening — spektrogram tidak aktif'
          : 'Spektrogram Waktu vs Frekuensi antar frame akan tampil di sini',
        pad.left + plotW / 2,
        pad.top + plotH / 2,
      );
    }

    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i++) {
      const f = (i / ySteps) * maxFreq;
      const y = pad.top + (1 - i / ySteps) * plotH;
      const label = f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${Math.round(f)}`;
      ctx.fillText(label, pad.left - 6, y);
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xSteps = 5;
    for (let i = 0; i <= xSteps; i++) {
      const x = pad.left + (i / xSteps) * plotW;
      ctx.fillText(((i / xSteps) * duration).toFixed(2) + 's', x, pad.top + plotH + 6);
    }

    const cbX = pad.left + plotW + 10;
    const cbW = 10;
    for (let y = 0; y < plotH; y++) {
      const norm = 1 - y / Math.max(1, plotH - 1);
      const idx = Math.floor(norm * 255) * 3;
      ctx.fillStyle = `rgb(${lut[idx]}, ${lut[idx + 1]}, ${lut[idx + 2]})`;
      ctx.fillRect(cbX, pad.top + y, cbW, 1.5);
    }
    ctx.strokeStyle = '#CBD5E1';
    ctx.strokeRect(cbX, pad.top, cbW, plotH);

    ctx.fillStyle = '#64748B';
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('-5', cbX + cbW + 4, pad.top);
    ctx.textBaseline = 'middle';
    ctx.fillText('-40', cbX + cbW + 4, pad.top + plotH / 2);
    ctx.textBaseline = 'bottom';
    ctx.fillText('-75', cbX + cbW + 4, pad.top + plotH);
  }, [dsp, colormap, resizeTick]);

  function handleWaveMove(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!dsp) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padL = 48;
    const padR = 16;
    const plotW = rect.width - padL - padR;
    if (x < padL || x > padL + plotW) {
      setWaveProbe(null);
      return;
    }
    const ratio = (x - padL) / plotW;
    const idx = Math.min(dsp.waveformPreview.length - 1, Math.max(0, Math.floor(ratio * dsp.waveformPreview.length)));
    setWaveProbe({ t: ratio * dsp.durationSec, amp: dsp.waveformPreview[idx] });
  }

  function handleFftMove(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!dsp) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padL = 48;
    const padR = 16;
    const plotW = rect.width - padL - padR;
    if (x < padL || x > padL + plotW) {
      setFftProbe(null);
      return;
    }
    const maxFreq = Math.min(8000, dsp.sampleRate / 2);
    const freq = ((x - padL) / plotW) * maxFreq;
    const binHz = dsp.sampleRate / dsp.frameSize;
    const k = Math.min(dsp.avgSpectrumDb.length - 1, Math.max(1, Math.round(freq / binHz)));
    setFftProbe({ freq, db: dsp.avgSpectrumDb[k] });
  }

  function handleSpecMove(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!dsp || dsp.spectrogramDb.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const padL = 48;
    const padR = 54;
    const padT = 14;
    const padB = 26;
    const plotW = rect.width - padL - padR;
    const plotH = rect.height - padT - padB;
    if (x < padL || x > padL + plotW || y < padT || y > padT + plotH) {
      setSpecProbe(null);
      return;
    }
    const xRatio = (x - padL) / plotW;
    const yRatio = 1 - (y - padT) / plotH;
    const colIdx = Math.min(dsp.spectrogramDb.length - 1, Math.floor(xRatio * dsp.spectrogramDb.length));
    const col = dsp.spectrogramDb[colIdx];
    const rowIdx = Math.min(col.length - 1, Math.floor(yRatio * col.length));
    setSpecProbe({
      t: xRatio * dsp.durationSec,
      freq: yRatio * dsp.spectrogramMaxFreqHz,
      db: col[rowIdx],
    });
  }

  return (
    <div className="space-y-4">
      {/* 1. Waveform */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div>
            <h3 className="text-sm font-semibold text-[#0F172A]">Waveform Domain Waktu</h3>
            <p className="text-[11px] text-[#64748B]">Amplitudo Ternormalisasi (-1,0 s.d. +1,0) vs Waktu (detik)</p>
          </div>
          <div className="tabular-mono text-[11px] text-[#64748B]">
            {waveProbe ? (
              <span className="text-[#4F46E5] font-medium">
                t = {waveProbe.t.toFixed(3)} s · amp = {waveProbe.amp >= 0 ? '+' : ''}
                {waveProbe.amp.toFixed(3)}
              </span>
            ) : (
              <span>Arahkan kursor untuk inspeksi titik</span>
            )}
          </div>
        </div>
        <div className="h-[175px] w-full">
          <canvas
            ref={waveCanvasRef}
            data-testid="waveform-canvas"
            onMouseMove={handleWaveMove}
            onMouseLeave={() => setWaveProbe(null)}
            className="w-full h-full block cursor-crosshair"
          />
        </div>
      </section>

      {/* 2. FFT Spectrum + Spectral Rolloff 85% */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div>
            <h3 className="text-sm font-semibold text-[#0F172A]">Spektrum FFT &amp; Ambang Spectral Rolloff 85%</h3>
            <p className="text-[11px] text-[#64748B]">
              Magnitudo (dB) vs Frekuensi (Hz) · Garis putus oranye menandai Spectral Rolloff 85%
            </p>
          </div>
          <div className="tabular-mono text-[11px] text-[#64748B]">
            {fftProbe && !dsp?.isSilent ? (
              <span className="text-[#4F46E5] font-medium">
                f = {Math.round(fftProbe.freq)} Hz · {fftProbe.db.toFixed(1)} dB
              </span>
            ) : dsp && !dsp.isSilent ? (
              <span>
                Dominan: <strong className="text-[#0F172A]">{Math.round(dsp.features.dominantFreqMean)} Hz</strong> · R85:{' '}
                <strong className="text-[#D97706]">{Math.round(dsp.features.rolloff85Mean)} Hz</strong> · R95:{' '}
                <strong className="text-[#0F172A]">{Math.round(dsp.features.rolloff95Mean)} Hz</strong>
              </span>
            ) : dsp?.isSilent ? (
              <span className="text-[#DC2626] font-medium">Silence Gate aktif</span>
            ) : (
              <span>Menunggu spektrum</span>
            )}
          </div>
        </div>
        <div className="h-[205px] w-full">
          <canvas
            ref={fftCanvasRef}
            data-testid="fft-canvas"
            onMouseMove={handleFftMove}
            onMouseLeave={() => setFftProbe(null)}
            className="w-full h-full block cursor-crosshair"
          />
        </div>
      </section>

      {/* 3. Spectrogram */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div>
            <h3 className="text-sm font-semibold text-[#0F172A]">Spektrogram (Waktu × Frekuensi)</h3>
            <p className="text-[11px] text-[#64748B]">
              Frame 2048 sampel · Overlap 50% · Hann window · Garis putih menandai rata-rata Rolloff 85%
            </p>
          </div>
          <div className="flex items-center gap-3">
            <div className="tabular-mono text-[11px] text-[#64748B]">
              {specProbe ? (
                <span className="text-[#0F172A]">
                  {specProbe.t.toFixed(2)}s · {Math.round(specProbe.freq)} Hz · {specProbe.db.toFixed(1)} dB
                </span>
              ) : (
                <span>Skala dB</span>
              )}
            </div>
            <div className="inline-flex items-center rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-0.5">
              <button
                type="button"
                onClick={() => setColormap('viridis')}
                className={`px-2 py-0.5 text-[11px] rounded-md font-medium transition-colors ${
                  colormap === 'viridis' ? 'bg-[#EEF2FF] text-[#4F46E5]' : 'text-[#64748B] hover:text-[#0F172A]'
                }`}
              >
                Viridis
              </button>
              <button
                type="button"
                onClick={() => setColormap('inferno')}
                className={`px-2 py-0.5 text-[11px] rounded-md font-medium transition-colors ${
                  colormap === 'inferno' ? 'bg-[#EEF2FF] text-[#4F46E5]' : 'text-[#64748B] hover:text-[#0F172A]'
                }`}
              >
                Inferno
              </button>
            </div>
          </div>
        </div>
        <div className="h-[205px] w-full">
          <canvas
            ref={specCanvasRef}
            data-testid="spectrogram-canvas"
            onMouseMove={handleSpecMove}
            onMouseLeave={() => setSpecProbe(null)}
            className="w-full h-full block cursor-crosshair"
          />
        </div>
      </section>
    </div>
  );
}
