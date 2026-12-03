import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  CloudUpload,
  Cpu,
  Eye,
  ShieldCheck,
  AlertCircle,
  Clock,
} from 'lucide-react';
import {
  getClassMeta,
  normalizeMachineClass,
  type HistoryRecord,
  type ModelEvaluation,
} from '../types/acoustic';
import { computeDashboardSummary } from '../utils/dashboardMetrics';

interface DashboardTabProps {
  records: HistoryRecord[];
  evaluation: ModelEvaluation;
  sheetsConfigured: boolean;
  syncingIds: Set<string>;
  onNavigateHistory: () => void;
  onNavigateNewAnalysis: () => void;
  onSyncSingle: (record: HistoryRecord) => void;
  onOpenConfig: () => void;
  onInspectRecord: (record: HistoryRecord) => void;
}

export function DashboardTab({
  records,
  evaluation,
  sheetsConfigured,
  syncingIds,
  onNavigateHistory,
  onNavigateNewAnalysis,
  onSyncSingle,
  onOpenConfig,
  onInspectRecord,
}: DashboardTabProps) {
  const summary = useMemo(
    () => computeDashboardSummary(records, evaluation.classes),
    [records, evaluation.classes],
  );
  const [hoveredBarIdx, setHoveredBarIdx] = useState<number | null>(null);
  const [hoveredSlice, setHoveredSlice] = useState<string | null>(null);

  const recentRecords = records.slice(0, 6);

  // Combo chart geometry (SVG responsive viewBox)
  const chartW = 640;
  const chartH = 260;
  const pad = { top: 20, right: 44, bottom: 34, left: 54 };
  const plotW = chartW - pad.left - pad.right;
  const plotH = chartH - pad.top - pad.bottom;

  const maxRolloff = Math.max(
    4000,
    Math.ceil((Math.max(...summary.dailySeries.map((d) => d.avgRolloffHz), 1000) * 1.15) / 1000) * 1000,
  );
  const maxTests = Math.max(4, Math.ceil(Math.max(...summary.dailySeries.map((d) => d.testCount), 1) * 1.25));

  const barCount = Math.max(1, summary.dailySeries.length);
  const slotW = plotW / barCount;
  const barW = Math.min(44, Math.max(18, slotW * 0.42));

  const linePoints = summary.dailySeries.map((d, i) => {
    const cx = pad.left + slotW * i + slotW / 2;
    const cy = pad.top + plotH - (d.testCount / maxTests) * plotH;
    return { x: cx, y: cy, ...d };
  });

  // Smooth Catmull-Rom / quadratic spline SVG path for the orange test-count line
  const smoothLinePath = useMemo(() => {
    if (linePoints.length === 0) return '';
    if (linePoints.length === 1) return `M ${linePoints[0].x} ${linePoints[0].y}`;
    let d = `M ${linePoints[0].x.toFixed(1)} ${linePoints[0].y.toFixed(1)}`;
    for (let i = 0; i < linePoints.length - 1; i++) {
      const p0 = linePoints[i];
      const p1 = linePoints[i + 1];
      const midX = (p0.x + p1.x) / 2;
      d += ` C ${midX.toFixed(1)} ${p0.y.toFixed(1)}, ${midX.toFixed(1)} ${p1.y.toFixed(1)}, ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
    }
    return d;
  }, [linePoints]);

  // Donut geometry
  const donutSize = 184;
  const donutRadius = 68;
  const donutStroke = 24;
  const circumference = 2 * Math.PI * donutRadius;

  let cumulativeOffset = 0;
  const donutSegments = summary.classDistribution
    .filter((d) => d.count > 0)
    .map((item) => {
      const frac = summary.totalTests > 0 ? item.count / summary.totalTests : 0;
      const dashLen = Math.max(0, frac * circumference);
      const offset = cumulativeOffset;
      cumulativeOffset += dashLen;
      return {
        ...item,
        dashLen,
        offset,
      };
    });

  return (
    <div className="space-y-5">
      {/* Row 1: 4 KPI Cards */}
      <section aria-label="Ringkasan KPI Analisis Akustik" className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* KPI 1: Total Pengujian */}
        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <span className="text-xs font-medium text-[#64748B]">Total Pengujian</span>
            <span className="w-8 h-8 rounded-lg bg-[#EEF2FF] text-[#4F46E5] flex items-center justify-center shrink-0">
              <Activity className="w-4 h-4" />
            </span>
          </div>
          <div className="mt-3">
            <div data-testid="kpi-total-tests" className="text-3xl font-bold tabular-mono text-[#0F172A]">
              {summary.totalTests}
            </div>
            <p className="text-xs text-[#64748B] mt-1.5">Dari total rekaman &amp; unggahan WAV</p>
          </div>
        </div>

        {/* KPI 2: Rata-rata Confidence */}
        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <span className="text-xs font-medium text-[#64748B]">Rata-rata Confidence</span>
            <span className="w-8 h-8 rounded-lg bg-[#ECFDF5] text-[#10B981] flex items-center justify-center shrink-0">
              <ShieldCheck className="w-4 h-4" />
            </span>
          </div>
          <div className="mt-3">
            <div data-testid="kpi-avg-confidence" className="text-3xl font-bold tabular-mono text-[#0F172A]">
              {summary.avgConfidencePct.toFixed(1)}
              <span className="text-base font-semibold text-[#64748B] ml-0.5">%</span>
            </div>
            <p className="text-xs text-[#64748B] mt-1.5">
              Rata-rata rolloff:{' '}
              <span className="tabular-mono font-medium text-[#0F172A]">
                {summary.avgRolloffHz.toLocaleString('id-ID')} Hz
              </span>
            </p>
          </div>
        </div>

        {/* KPI 3: Akurasi Model RF */}
        <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <span className="text-xs font-medium text-[#64748B]">Akurasi Model RF</span>
            <span className="w-8 h-8 rounded-lg bg-[#EEF2FF] text-[#4F46E5] flex items-center justify-center shrink-0">
              <Cpu className="w-4 h-4" />
            </span>
          </div>
          <div className="mt-3">
            <div data-testid="kpi-model-accuracy" className="text-3xl font-bold tabular-mono text-[#0F172A]">
              {(evaluation.accuracy * 100).toFixed(2)}
              <span className="text-base font-semibold text-[#64748B] ml-0.5">%</span>
            </div>
            <p className="text-xs text-[#64748B] mt-1.5">
              {evaluation.modelSource === 'urbansound8k_json' ? 'UrbanSound8K V2' : 'RF Lokal'} · {evaluation.featureCount} Fitur · {evaluation.nTrees} trees
            </p>
          </div>
        </div>

        {/* KPI 4: Perlu Perhatian (Soft Red Alert Card) */}
        <button
          type="button"
          onClick={onNavigateHistory}
          className="text-left bg-[#FEF2F2] border border-[#FECACA] hover:border-[#FCA5A5] rounded-xl p-5 flex flex-col justify-between transition-colors focus-visible:outline-2 focus-visible:outline-[#DC2626]"
        >
          <div className="flex items-start justify-between gap-2 w-full">
            <span className="text-xs font-semibold text-[#DC2626]">Perlu Perhatian</span>
            <span className="w-8 h-8 rounded-lg bg-[#FEE2E2] text-[#DC2626] flex items-center justify-center shrink-0">
              <AlertTriangle className="w-4 h-4" />
            </span>
          </div>
          <div className="mt-3">
            <div data-testid="kpi-attention-count" className="text-3xl font-bold tabular-mono text-[#DC2626]">
              {summary.attentionCount}
            </div>
            <p className="text-xs font-medium text-[#DC2626]/90 mt-1.5">
              Klik untuk cek &amp; sinkronkan data
            </p>
          </div>
        </button>
      </section>

      {/* Row 2: 2-Column Charts Grid (7 cols Combo Chart + 5 cols Donut Chart) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        {/* Left Card (7 cols): Combo Bar + Smooth Line Chart */}
        <div className="lg:col-span-7 bg-white border border-[#E2E8F0] rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-[#0F172A]">
                  Pengujian &amp; Rata-rata Rolloff per Tanggal
                </h2>
                <p className="text-xs text-[#64748B] mt-0.5">
                  Perbandingan jumlah pengujian harian dan rata-rata Spectral Rolloff (Hz)
                </p>
              </div>
              {hoveredBarIdx !== null && summary.dailySeries[hoveredBarIdx] && (
                <div className="tabular-mono text-[11px] bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg px-2.5 py-1 text-[#0F172A]">
                  {summary.dailySeries[hoveredBarIdx].dateKey} ·{' '}
                  <span className="text-[#4F46E5] font-semibold">
                    {summary.dailySeries[hoveredBarIdx].avgRolloffHz} Hz
                  </span>{' '}
                  ·{' '}
                  <span className="text-[#F59E0B] font-semibold">
                    {summary.dailySeries[hoveredBarIdx].testCount} uji
                  </span>
                </div>
              )}
            </div>

            {/* Clean Top-Left Legend */}
            <div className="flex flex-wrap items-center gap-5 mt-4 mb-2 text-xs">
              <div className="flex items-center gap-2 text-[#64748B]">
                <span className="w-3 h-3 rounded-sm bg-[#4F46E5] inline-block" />
                <span>Rata-rata Rolloff (Hz)</span>
              </div>
              <div className="flex items-center gap-2 text-[#64748B]">
                <span className="w-3 h-3 rounded-full bg-[#F59E0B] ring-2 ring-[#FEF3C7] inline-block" />
                <span>Jumlah Pengujian Harian</span>
              </div>
            </div>
          </div>

          {summary.dailySeries.length === 0 ? (
            <div className="h-[240px] flex flex-col items-center justify-center text-center text-xs text-[#64748B] gap-2">
              <p>Belum ada data pengujian untuk ditampilkan pada grafik harian.</p>
              <button
                type="button"
                onClick={onNavigateNewAnalysis}
                className="px-3 py-1.5 text-xs font-medium text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg"
              >
                Mulai Analisis Audio Baru
              </button>
            </div>
          ) : (
            <div className="w-full overflow-x-auto">
              <svg
                viewBox={`0 0 ${chartW} ${chartH}`}
                className="w-full h-auto min-w-[420px] block"
                role="img"
                aria-label="Grafik kombinasi rata-rata Spectral Rolloff dan jumlah pengujian harian"
                data-testid="dashboard-combo-chart"
              >
                {/* Horizontal gridlines + Dual Y-Axis labels */}
                {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
                  const y = pad.top + plotH * (1 - frac);
                  const hzLabel = Math.round(maxRolloff * frac);
                  const countLabel = Math.round(maxTests * frac);
                  return (
                    <g key={idx}>
                      <line
                        x1={pad.left}
                        y1={y}
                        x2={pad.left + plotW}
                        y2={y}
                        stroke="#E2E8F0"
                        strokeDasharray={frac === 0 ? undefined : '3 3'}
                        strokeWidth={1}
                      />
                      <text
                        x={pad.left - 8}
                        y={y + 3.5}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {hzLabel >= 1000 ? `${(hzLabel / 1000).toFixed(1)}k` : hzLabel}
                      </text>
                      <text
                        x={pad.left + plotW + 8}
                        y={y + 3.5}
                        textAnchor="start"
                        fill="#F59E0B"
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {countLabel}
                      </text>
                    </g>
                  );
                })}

                {/* Axis unit headers */}
                <text
                  x={pad.left - 8}
                  y={11}
                  textAnchor="end"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="JetBrains Mono, monospace"
                >
                  Hz
                </text>
                <text
                  x={pad.left + plotW + 8}
                  y={11}
                  textAnchor="start"
                  fill="#F59E0B"
                  fontSize="9"
                  fontFamily="JetBrains Mono, monospace"
                >
                  Uji
                </text>

                {/* Rounded-top Vertical Indigo Bars (Avg Rolloff Hz) */}
                {summary.dailySeries.map((d, i) => {
                  const barH = Math.max(4, (d.avgRolloffHz / maxRolloff) * plotH);
                  const x = pad.left + slotW * i + (slotW - barW) / 2;
                  const y = pad.top + plotH - barH;
                  const r = Math.min(6, barW / 2, barH);
                  const isHovered = hoveredBarIdx === i;

                  // Path with rounded top corners only
                  const barPath = `M ${x} ${y + barH} L ${x} ${y + r} Q ${x} ${y} ${x + r} ${y} L ${x + barW - r} ${y} Q ${x + barW} ${y} ${x + barW} ${y + r} L ${x + barW} ${y + barH} Z`;

                  return (
                    <g
                      key={d.dateKey}
                      onMouseEnter={() => setHoveredBarIdx(i)}
                      onMouseLeave={() => setHoveredBarIdx(null)}
                      className="cursor-pointer"
                    >
                      <path
                        d={barPath}
                        fill={isHovered ? '#4338CA' : '#4F46E5'}
                        fillOpacity={isHovered ? 1 : 0.9}
                      />
                      <text
                        x={pad.left + slotW * i + slotW / 2}
                        y={pad.top + plotH + 18}
                        textAnchor="middle"
                        fill="#64748B"
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {d.label}
                      </text>
                    </g>
                  );
                })}

                {/* Smooth Orange Line (Daily Test Count) */}
                {smoothLinePath && (
                  <path
                    d={smoothLinePath}
                    fill="none"
                    stroke="#F59E0B"
                    strokeWidth={2.5}
                    strokeLinecap="round"
                  />
                )}

                {/* White-bordered circular data points */}
                {linePoints.map((pt, i) => (
                  <circle
                    key={pt.dateKey}
                    cx={pt.x}
                    cy={pt.y}
                    r={hoveredBarIdx === i ? 6 : 4.5}
                    fill="#F59E0B"
                    stroke="#FFFFFF"
                    strokeWidth={2}
                    onMouseEnter={() => setHoveredBarIdx(i)}
                    onMouseLeave={() => setHoveredBarIdx(null)}
                    className="cursor-pointer"
                  />
                ))}
              </svg>
            </div>
          )}
        </div>

        {/* Right Card (5 cols): Donut Chart Machine Class Distribution */}
        <div className="lg:col-span-5 bg-white border border-[#E2E8F0] rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">Distribusi Kelas Suara Mesin</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Proporsi hasil klasifikasi dari total seluruh pengujian
            </p>
          </div>

          <div className="flex flex-col sm:flex-row items-center justify-between gap-6 my-auto py-4">
            {/* Donut SVG */}
            <div className="relative shrink-0" style={{ width: donutSize, height: donutSize }}>
              <svg
                width={donutSize}
                height={donutSize}
                viewBox={`0 0 ${donutSize} ${donutSize}`}
                role="img"
                aria-label="Diagram donat distribusi kelas suara mesin"
                data-testid="dashboard-donut-chart"
              >
                {/* Background ring */}
                <circle
                  cx={donutSize / 2}
                  cy={donutSize / 2}
                  r={donutRadius}
                  fill="none"
                  stroke="#F1F5F9"
                  strokeWidth={donutStroke}
                />
                {donutSegments.map((seg) => (
                  <circle
                    key={seg.className}
                    cx={donutSize / 2}
                    cy={donutSize / 2}
                    r={donutRadius}
                    fill="none"
                    stroke={seg.color}
                    strokeWidth={hoveredSlice === seg.className ? donutStroke + 3 : donutStroke}
                    strokeDasharray={`${Math.max(0, seg.dashLen - 2)} ${circumference}`}
                    strokeDashoffset={-seg.offset}
                    transform={`rotate(-90 ${donutSize / 2} ${donutSize / 2})`}
                    onMouseEnter={() => setHoveredSlice(seg.className)}
                    onMouseLeave={() => setHoveredSlice(null)}
                    className="transition-all duration-150 cursor-pointer"
                  />
                ))}
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                <span className="text-2xl font-bold tabular-mono text-[#0F172A]">{summary.totalTests}</span>
                <span className="text-[11px] text-[#64748B]">Total Uji</span>
              </div>
            </div>

            {/* Right-side Legend */}
            <ul className="flex-1 w-full space-y-2.5">
              {summary.classDistribution.map((item) => (
                <li
                  key={item.className}
                  onMouseEnter={() => setHoveredSlice(item.className)}
                  onMouseLeave={() => setHoveredSlice(null)}
                  className={`flex items-center justify-between gap-2 text-xs rounded-lg px-2 py-1 transition-colors ${
                    hoveredSlice === item.className ? 'bg-[#F8FAFC]' : ''
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: item.color }}
                    />
                    <span className="tabular-mono font-medium text-[#0F172A] truncate">{item.className}</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 tabular-mono">
                    <span className="font-semibold text-[#0F172A]">{item.count}</span>
                    <span className="text-[#64748B] w-12 text-right">({item.percentage.toFixed(1)}%)</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      {/* Row 3: Full-Width Recent Tests Table Card */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl overflow-hidden">
        <div className="p-5 border-b border-[#E2E8F0] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">Riwayat Pengujian Terbaru</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Daftar pengujian audio terakhir — klik aksi untuk melihat spektrum atau kirim ke Spreadsheet
            </p>
          </div>
          <button
            type="button"
            onClick={onNavigateHistory}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#4F46E5] hover:text-[#4338CA] whitespace-nowrap shrink-0 self-start sm:self-auto"
          >
            Lihat semua riwayat
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {recentRecords.length === 0 ? (
          <div className="p-8 text-center space-y-2">
            <p className="text-sm font-medium text-[#0F172A]">Belum ada riwayat pengujian</p>
            <p className="text-xs text-[#64748B]">
              Mulai dengan mengunggah berkas WAV, merekam mikrofon, atau memuat sampel simulasi akustik.
            </p>
            <button
              type="button"
              onClick={onNavigateNewAnalysis}
              className="mt-2 inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg"
            >
              Buka Analisis Audio Baru
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse" data-testid="dashboard-recent-table">
              <thead>
                <tr className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-[11px] text-[#64748B]">
                  <th className="py-3 px-4 text-left font-medium">Sumber &amp; ID</th>
                  <th className="py-3 px-4 text-left font-medium">Metode &amp; Format</th>
                  <th className="py-3 px-4 text-right font-medium">Rolloff (Hz)</th>
                  <th className="py-3 px-4 text-left font-medium">Prediksi Kelas</th>
                  <th className="py-3 px-4 text-left font-medium">Status Sheets</th>
                  <th className="py-3 px-4 text-right font-medium">Aksi Cepat</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {recentRecords.map((rec) => {
                  const normalizedClass = normalizeMachineClass(rec.predicted_class);
                  const classColor = getClassMeta(normalizedClass).accentColor;
                  const isRowSyncing = syncingIds.has(rec.test_id);
                  return (
                    <tr key={rec.test_id} className="hover:bg-[#F8FAFC] transition-colors">
                      <td className="py-3 px-4">
                        <div className="font-medium text-[#0F172A] max-w-[220px] truncate" title={rec.source_name}>
                          {rec.source_name}
                        </div>
                        <div className="tabular-mono text-[11px] text-[#64748B] mt-0.5">
                          {rec.test_id} · {rec.timestamp}
                        </div>
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        <div className="text-[#0F172A] font-medium">{rec.input_method}</div>
                        <div className="tabular-mono text-[11px] text-[#64748B] mt-0.5">
                          {rec.sample_rate_hz.toLocaleString('id-ID')} Hz · {rec.duration_sec.toFixed(1)}s · {rec.channels}ch
                        </div>
                      </td>
                      <td className="py-3 px-4 text-right tabular-mono font-semibold text-[#0F172A] whitespace-nowrap">
                        {rec.spectral_rolloff_hz.toLocaleString('id-ID', { maximumFractionDigits: 0 })} Hz
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2 h-2 rounded-full shrink-0"
                            style={{ backgroundColor: classColor }}
                          />
                          <span className="tabular-mono font-semibold text-[#0F172A]">{normalizedClass}</span>
                          <span className="tabular-mono text-[11px] text-[#64748B]">
                            ({rec.confidence_pct.toFixed(1)}%)
                          </span>
                        </div>
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        {rec.syncStatus === 'synced' ? (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#ECFDF5] text-[#059669]">
                            <CheckCircle2 className="w-3 h-3" />
                            Tercatat di Sheets
                          </span>
                        ) : rec.syncStatus === 'failed' ? (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#FEF2F2] text-[#DC2626]">
                            <AlertCircle className="w-3 h-3" />
                            Gagal Sync
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#FFFBEB] text-[#D97706]">
                            <Clock className="w-3 h-3" />
                            Lokal
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => onInspectRecord(rec)}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-[11px] font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors"
                          >
                            <Eye className="w-3 h-3 text-[#64748B]" />
                            Detail
                          </button>
                          {rec.syncStatus !== 'synced' && (
                            <button
                              type="button"
                              disabled={isRowSyncing}
                              onClick={() => (sheetsConfigured ? onSyncSingle(rec) : onOpenConfig())}
                              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-[11px] font-medium text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-lg transition-colors"
                            >
                              <CloudUpload className="w-3 h-3" />
                              {isRowSyncing ? '...' : 'Kirim'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
