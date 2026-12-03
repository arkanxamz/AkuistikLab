import { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  CloudDownload,
  CloudUpload,
  FileSpreadsheet,
  Printer,
  Settings,
  Trash2,
  X,
  AlertCircle,
  Clock,
  Search,
  Download,
} from 'lucide-react';
import {
  getClassMeta,
  MACHINE_CLASSES,
  normalizeMachineClass,
  type HistoryRecord,
  type SheetsConfig,
} from '../types/acoustic';
import { downloadCsvFile, downloadXlsxFile, isValidAppsScriptUrl } from '../services/sheetsService';

interface HistorySyncTabProps {
  records: HistoryRecord[];
  sheetsConfig: SheetsConfig;
  syncingIds: Set<string>;
  isBatchSyncing: boolean;
  isPulling: boolean;
  initialSelectedTestId?: string | null;
  onOpenConfig: () => void;
  onSyncSingle: (record: HistoryRecord) => void;
  onSyncAllPending: () => void;
  onPullFromSheets: () => void;
  onDeleteRecord: (testId: string) => void;
  onClearAllRecords: () => void;
}

export function HistorySyncTab({
  records,
  sheetsConfig,
  syncingIds,
  isBatchSyncing,
  isPulling,
  initialSelectedTestId,
  onOpenConfig,
  onSyncSingle,
  onSyncAllPending,
  onPullFromSheets,
  onDeleteRecord,
  onClearAllRecords,
}: HistorySyncTabProps) {
  const [classFilter, setClassFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedTestId, setSelectedTestId] = useState<string | null>(initialSelectedTestId ?? null);

  const availableClasses = useMemo(() => {
    const set = new Set<string>(MACHINE_CLASSES);
    for (const r of records) {
      if (r.predicted_class) set.add(normalizeMachineClass(r.predicted_class));
    }
    return Array.from(set);
  }, [records]);

  useEffect(() => {
    if (initialSelectedTestId) {
      setSelectedTestId(initialSelectedTestId);
    }
  }, [initialSelectedTestId]);

  const selectedRecord = useMemo(
    () => (selectedTestId ? records.find((r) => r.test_id === selectedTestId) ?? null : null),
    [records, selectedTestId],
  );

  const isConnected = isValidAppsScriptUrl(sheetsConfig.webAppUrl);
  const pendingCount = records.filter((r) => r.syncStatus !== 'synced').length;

  const filteredRecords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return records.filter((r) => {
      const normClass = normalizeMachineClass(r.predicted_class);
      if (classFilter !== 'all' && normClass !== classFilter) return false;
      if (!q) return true;
      return (
        r.test_id.toLowerCase().includes(q) ||
        r.source_name.toLowerCase().includes(q) ||
        normClass.toLowerCase().includes(q) ||
        r.notes.toLowerCase().includes(q)
      );
    });
  }, [records, classFilter, searchQuery]);

  return (
    <div className="space-y-4">
      {/* Top Control & Sync Status Card */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4">
        <div className="flex flex-col xl:flex-row xl:items-center xl:justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-[#0F172A]">Status Sinkronisasi Google Sheets</span>
              <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
              {isConnected ? (
                <span className="inline-flex items-center gap-1 font-medium text-[#10B981]">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Google Sheets Aktif ({sheetsConfig.autoSync ? 'Auto-Sync' : 'Manual'})
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 font-medium text-[#D97706]">
                  <Clock className="w-3.5 h-3.5" />
                  Mode Lokal (URL Apps Script belum diatur)
                </span>
              )}
            </div>
            <p className="text-[11px] text-[#64748B] tabular-mono">
              Total log: {records.length} pengujian · Tertunda: {pendingCount} baris · Penyimpanan lokal + Google Sheets (17 kolom)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 no-print">
            <button
              type="button"
              disabled={!isConnected || pendingCount === 0 || isBatchSyncing}
              onClick={onSyncAllPending}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] disabled:opacity-45 rounded-lg transition-colors whitespace-nowrap"
            >
              <CloudUpload className="w-3.5 h-3.5" />
              {isBatchSyncing ? 'Menyinkronkan...' : `Sync Semua Data Tertunda (${pendingCount})`}
            </button>

            <button
              type="button"
              disabled={!isConnected || isPulling}
              onClick={onPullFromSheets}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] disabled:opacity-45 border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
            >
              <CloudDownload className="w-3.5 h-3.5 text-[#64748B]" />
              {isPulling ? 'Memuat...' : 'Tarik dari Google Sheets'}
            </button>

            <button
              type="button"
              disabled={records.length === 0}
              onClick={() => downloadXlsxFile(filteredRecords)}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] disabled:opacity-45 border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-[#10B981]" />
              Unduh .XLSX
            </button>

            <button
              type="button"
              disabled={records.length === 0}
              onClick={() => downloadCsvFile(filteredRecords)}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] disabled:opacity-45 border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5 text-[#64748B]" />
              .CSV
            </button>

            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-white hover:bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
            >
              <Printer className="w-3.5 h-3.5 text-[#64748B]" />
              PDF
            </button>

            {!isConnected && (
              <button
                type="button"
                onClick={onOpenConfig}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-lg transition-colors whitespace-nowrap"
              >
                <Settings className="w-3.5 h-3.5" />
                Atur API
              </button>
            )}
          </div>
        </div>

        {/* Search & Class Filter Bar */}
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3 pt-3 border-t border-[#E2E8F0] no-print">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg">
            <button
              type="button"
              onClick={() => setClassFilter('all')}
              className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                classFilter === 'all' ? 'bg-[#EEF2FF] text-[#4F46E5]' : 'text-[#64748B] hover:text-[#0F172A]'
              }`}
            >
              Semua ({records.length})
            </button>
            {availableClasses.map((cls) => {
              const count = records.filter((r) => normalizeMachineClass(r.predicted_class) === cls).length;
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() => setClassFilter(cls)}
                  className={`px-2.5 py-1.5 text-xs font-medium tabular-mono rounded-md transition-colors whitespace-nowrap ${
                    classFilter === cls ? 'bg-[#EEF2FF] text-[#4F46E5]' : 'text-[#64748B] hover:text-[#0F172A]'
                  }`}
                >
                  {cls} ({count})
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <div className="relative flex-1 lg:w-64">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Cari ID, sumber, atau catatan..."
                aria-label="Cari riwayat pengujian"
                className="w-full rounded-lg border border-[#E2E8F0] bg-white pl-8 pr-3 py-1.5 text-xs text-[#0F172A] placeholder:text-[#64748B] focus:outline-none focus:border-[#4F46E5]"
              />
            </div>
            {records.length > 0 && (
              <button
                type="button"
                onClick={onClearAllRecords}
                className="px-3 py-1.5 text-xs font-medium text-[#DC2626] bg-[#FEF2F2] hover:bg-[#FEE2E2] border border-[#FECACA] rounded-lg transition-colors whitespace-nowrap"
              >
                Bersihkan
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Main Full-Width History Table */}
      <section className="bg-white border border-[#E2E8F0] rounded-xl overflow-hidden">
        {filteredRecords.length === 0 ? (
          <div className="p-10 text-center space-y-2">
            <p className="text-sm font-semibold text-[#0F172A]">Belum ada data pengujian yang cocok</p>
            <p className="text-xs text-[#64748B]">
              Jalankan analisis pada menu <strong>Analisis Audio Baru</strong> atau tarik log dari Google Sheets.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse" data-testid="history-table">
              <thead>
                <tr className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-[11px] text-[#64748B]">
                  <th className="py-3 px-3.5 text-left font-medium">ID Pengujian</th>
                  <th className="py-3 px-3.5 text-left font-medium">Waktu</th>
                  <th className="py-3 px-3.5 text-left font-medium">Sumber</th>
                  <th className="py-3 px-3.5 text-left font-medium">Metode</th>
                  <th className="py-3 px-3.5 text-right font-medium">Rolloff (Hz)</th>
                  <th className="py-3 px-3.5 text-left font-medium">Prediksi</th>
                  <th className="py-3 px-3.5 text-right font-medium">Confidence</th>
                  <th className="py-3 px-3.5 text-left font-medium">Status Sheets</th>
                  <th className="py-3 px-3.5 text-right font-medium no-print">Aksi</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {filteredRecords.map((rec) => {
                  const isRowSelected = selectedRecord?.test_id === rec.test_id;
                  const isRowSyncing = syncingIds.has(rec.test_id);
                  const normalizedClass = normalizeMachineClass(rec.predicted_class);
                  const clsColor = getClassMeta(normalizedClass).accentColor;
                  return (
                    <tr
                      key={rec.test_id}
                      onClick={() => setSelectedTestId(rec.test_id)}
                      className={`cursor-pointer transition-colors ${
                        isRowSelected ? 'bg-[#EEF2FF]/60' : 'hover:bg-[#F8FAFC]'
                      }`}
                    >
                      <td className="py-3 px-3.5 tabular-mono font-semibold text-[#0F172A] whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <span>{rec.test_id}</span>
                          {rec.isSeed && (
                            <span
                              data-testid="seed-record-badge"
                              title="Data contoh awal (seed) untuk simulasi tampilan awal laboratorium"
                              className="font-sans text-[10px] font-medium px-1.5 py-0.5 rounded bg-[#F1F5F9] text-[#64748B] border border-[#E2E8F0]"
                            >
                              Contoh/Seed
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-3.5 tabular-mono text-[#64748B] whitespace-nowrap">
                        {rec.timestamp}
                      </td>
                      <td className="py-3 px-3.5 max-w-[180px] truncate text-[#0F172A] font-medium" title={rec.source_name}>
                        {rec.source_name}
                      </td>
                      <td className="py-3 px-3.5 text-[#64748B] whitespace-nowrap">{rec.input_method}</td>
                      <td className="py-3 px-3.5 text-right tabular-mono font-semibold text-[#0F172A] whitespace-nowrap">
                        {rec.spectral_rolloff_hz.toFixed(0)} Hz
                      </td>
                      <td className="py-3 px-3.5 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5 tabular-mono font-semibold text-[#0F172A]">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: clsColor }} />
                          {normalizedClass}
                        </span>
                      </td>
                      <td className="py-3 px-3.5 text-right tabular-mono font-semibold text-[#4F46E5] whitespace-nowrap">
                        {rec.confidence_pct.toFixed(1)}%
                      </td>
                      <td className="py-3 px-3.5 whitespace-nowrap">
                        {rec.syncStatus === 'synced' ? (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#ECFDF5] text-[#059669]">
                            <CheckCircle2 className="w-3 h-3" />
                            Tercatat di Sheets
                          </span>
                        ) : rec.syncStatus === 'failed' ? (
                          <span
                            title={rec.syncError}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#FEF2F2] text-[#DC2626]"
                          >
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
                      <td
                        className="py-3 px-3.5 text-right whitespace-nowrap no-print"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-1.5">
                          {rec.syncStatus !== 'synced' && (
                            <button
                              type="button"
                              disabled={isRowSyncing}
                              onClick={() => (isConnected ? onSyncSingle(rec) : onOpenConfig())}
                              aria-label={`Kirim ${rec.test_id} ke Google Sheets`}
                              className="px-2.5 py-1 text-[11px] font-medium text-[#4F46E5] bg-[#EEF2FF] hover:bg-[#E0E7FF] rounded-md transition-colors"
                            >
                              {isRowSyncing ? '...' : 'Kirim'}
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => {
                              if (selectedTestId === rec.test_id) setSelectedTestId(null);
                              onDeleteRecord(rec.test_id);
                            }}
                            aria-label={`Hapus riwayat ${rec.test_id}`}
                            className="p-1.5 text-[#64748B] hover:text-[#DC2626] rounded-md transition-colors"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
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

      {/* Full-Width Row Detail Inspector Panel */}
      {selectedRecord && (
        <section
          aria-label={`Detail pengujian ${selectedRecord.test_id}`}
          className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-4 print-break-inside-avoid"
        >
          <div className="flex items-start justify-between gap-3 border-b border-[#E2E8F0] pb-3">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="tabular-mono text-sm font-bold text-[#0F172A]">{selectedRecord.test_id}</span>
                {selectedRecord.isSeed && (
                  <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-[#F1F5F9] text-[#64748B] border border-[#E2E8F0]">
                    Contoh/Seed
                  </span>
                )}
                <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
                <span className="tabular-mono text-xs text-[#64748B]">{selectedRecord.timestamp}</span>
                <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
                <span className="text-xs font-medium text-[#4F46E5]">{selectedRecord.input_method}</span>
              </div>
              <div className="text-xs tabular-mono text-[#64748B] mt-0.5">{selectedRecord.source_name}</div>
            </div>
            <button
              type="button"
              onClick={() => setSelectedTestId(null)}
              aria-label="Tutup panel detail pengujian"
              className="p-1.5 text-[#64748B] hover:text-[#0F172A] rounded-lg no-print"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <dl className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-x-4 gap-y-3 text-xs">
            <div>
              <dt className="text-[10px] text-[#64748B]">Prediksi Kelas</dt>
              <dd className="tabular-mono font-semibold text-[#0F172A] mt-0.5">
                {normalizeMachineClass(selectedRecord.predicted_class)}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] text-[#64748B]">Confidence</dt>
              <dd className="tabular-mono font-semibold text-[#4F46E5] mt-0.5">{selectedRecord.confidence_pct.toFixed(2)}%</dd>
            </div>
            <div>
              <dt className="text-[10px] text-[#64748B]">Sample Rate / Channel</dt>
              <dd className="tabular-mono text-[#0F172A] mt-0.5">
                {selectedRecord.sample_rate_hz} Hz · {selectedRecord.channels}ch
              </dd>
            </div>
            <div>
              <dt className="text-[10px] text-[#64748B]">Durasi / Total Frame</dt>
              <dd className="tabular-mono text-[#0F172A] mt-0.5">
                {selectedRecord.duration_sec}s · {selectedRecord.total_frames} frm
              </dd>
            </div>
            <div>
              <dt className="text-[10px] text-[#64748B]">Peak Freq / Rolloff 85%</dt>
              <dd className="tabular-mono text-[#0F172A] mt-0.5">
                {selectedRecord.peak_freq_hz} Hz · <span className="text-[#D97706] font-semibold">{selectedRecord.spectral_rolloff_hz} Hz</span>
              </dd>
            </div>
            <div>
              <dt className="text-[10px] text-[#64748B]">Centroid / RMS / ZCR</dt>
              <dd className="tabular-mono text-[#0F172A] mt-0.5">
                {selectedRecord.spectral_centroid_hz} Hz · {selectedRecord.rms_energy} · {selectedRecord.zcr}
              </dd>
            </div>
            <div className="col-span-2 sm:col-span-3 lg:col-span-4 pt-2 border-t border-[#E2E8F0]">
              <dt className="text-[10px] text-[#64748B]">Ringkasan Probabilitas Semua Kelas</dt>
              <dd className="tabular-mono text-[11px] text-[#0F172A] mt-0.5">{selectedRecord.class_probabilities}</dd>
            </div>
            <div className="col-span-2 sm:col-span-3 lg:col-span-2 pt-2 border-t border-[#E2E8F0]">
              <dt className="text-[10px] text-[#64748B]">Catatan / Lokasi Pengujian</dt>
              <dd className="text-[#0F172A] mt-0.5">{selectedRecord.notes || '—'}</dd>
            </div>
            {selectedRecord.syncError && (
              <div className="col-span-2 sm:col-span-3 lg:col-span-6 rounded-lg border border-[#FECACA] bg-[#FEF2F2] p-2.5 text-[11px] text-[#DC2626]">
                Error sinkronisasi: {selectedRecord.syncError}
              </div>
            )}
          </dl>
        </section>
      )}
    </div>
  );
}
