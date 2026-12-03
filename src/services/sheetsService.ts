import * as XLSX from 'xlsx';
import {
  MACHINE_CLASSES,
  normalizeMachineClass,
  V2_FEATURE_COUNT,
  type DspAnalysisResult,
  type FlatSheetsPayload,
  type HistoryRecord,
  type InputMethod,
  type MachineClass,
  type PredictionResult,
  type SheetsConfig,
  type SpreadsheetRow,
  type TrainingSample,
} from '../types/acoustic';

const INITIAL_SEED_SIGNATURES = new Set<string>([
  'genset_gedung_d4_01.wav::Area Generator Gedung D4',
  'chiller_rooftop_b.wav::Unit Chiller Lantai Atap B',
  'bengkel_bor_logam.wav::Bengkel Mekanik Jarak 2m',
  'proyek_jalan_utara.wav::Koridor Proyek Jalan Utara',
  'pompa_diesel_parkir.wav::Ruang Pompa Parkiran Timur',
  'outdoor_hvac_lab.wav::Sisi Barat Lab Akustik',
  'sim_drilling_kalibrasi.wav::Kalibrasi Frekuensi Menengah-Tinggi',
  'latar_gerbang_kampus.wav::Pengukuran Latar Pagi Hari',
]);

function isLegacySeedRecord(rec: Pick<HistoryRecord, 'source_name' | 'notes'>): boolean {
  return INITIAL_SEED_SIGNATURES.has(`${rec.source_name || ''}::${(rec.notes || '').trim()}`);
}

function normalizeProbabilitiesMap(
  probs?: Record<string, number>,
): Record<string, number> | undefined {
  if (!probs || typeof probs !== 'object') return probs;
  const next: Record<string, number> = {};
  for (const [k, v] of Object.entries(probs)) {
    const normKey = normalizeMachineClass(k);
    next[normKey] = (next[normKey] ?? 0) + (typeof v === 'number' ? v : 0);
  }
  return next;
}

function normalizeHistoryRecord(rec: HistoryRecord, detectLegacySeed: boolean): HistoryRecord {
  const normalizedPred = normalizeMachineClass(rec.predicted_class || 'non_mesin');
  const normalizedVerified =
    rec.verified_label && rec.verified_label.trim().length > 0
      ? normalizeMachineClass(rec.verified_label)
      : rec.verified_label;
  const normalizedClassProbs =
    typeof rec.class_probabilities === 'string'
      ? rec.class_probabilities.replace(/\bambient_urban:/g, 'non_mesin:')
      : rec.class_probabilities;
  const isSeed =
    typeof rec.isSeed === 'boolean'
      ? rec.isSeed
      : detectLegacySeed && isLegacySeedRecord(rec);

  return {
    ...rec,
    predicted_class: normalizedPred,
    verified_label: normalizedVerified,
    class_probabilities: normalizedClassProbs,
    probabilitiesMap: normalizeProbabilitiesMap(rec.probabilitiesMap),
    ...(isSeed ? { isSeed: true } : {}),
  };
}

export const DEFAULT_SHEETS_API_URL =
  'https://script.google.com/macros/s/AKfycbyi-8iZ5qtIv1dtph4Q-vP74Is8UUe_M7DISQo_3xeTX0pF52fUo_6zxM2SY40sS1gVNA/exec';

const STORAGE_KEYS = {
  CONFIG: 'akustiklab_sheets_config_v1',
  HISTORY: 'akustiklab_history_v1',
  CUSTOM_SAMPLES: 'akustiklab_custom_samples_v2_48feat',
  SEQ_PREFIX: 'akustiklab_seq_',
};

export const SPREADSHEET_COLUMNS: (keyof SpreadsheetRow)[] = [
  'test_id',
  'timestamp',
  'source_name',
  'input_method',
  'sample_rate_hz',
  'duration_sec',
  'channels',
  'total_frames',
  'peak_freq_hz',
  'spectral_rolloff_hz',
  'spectral_centroid_hz',
  'rms_energy',
  'zcr',
  'predicted_class',
  'confidence_pct',
  'class_probabilities',
  'notes',
];

export const DEFAULT_SHEETS_CONFIG: SheetsConfig = {
  webAppUrl: DEFAULT_SHEETS_API_URL,
  autoSync: false,
  defaultNotes: '',
};

export function formatLocalTimestamp(date: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

export function generateTestId(existingRecords: HistoryRecord[], date: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const ymd = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`;
  const prefix = `TST-${ymd}-`;

  let maxNum = 0;
  for (const r of existingRecords) {
    if (r.test_id.startsWith(prefix)) {
      const num = parseInt(r.test_id.slice(prefix.length), 10);
      if (!Number.isNaN(num) && num > maxNum) {
        maxNum = num;
      }
    }
  }

  return `${prefix}${String(maxNum + 1).padStart(3, '0')}`;
}

export function formatProbabilitiesSummary(
  probs: Record<string, number>,
  classesOrder?: string[],
): string {
  const keys = classesOrder && classesOrder.length > 0 ? classesOrder : Object.keys(probs);
  const ordered = keys.length > 0 ? keys : [...MACHINE_CLASSES];
  return ordered.map((cls) => `${cls}:${(probs[cls] ?? 0).toFixed(1)}%`).join(' | ');
}

export function mapInputMethodToSheetsSource(
  method: InputMethod,
): 'Upload WAV' | 'Rekam Mikrofon' | 'Sample Demo' {
  if (method === 'Upload WAV') return 'Upload WAV';
  if (method === 'Live Mic') return 'Rekam Mikrofon';
  return 'Sample Demo';
}

/**
 * Builds the exact FLAT JSON payload expected by the user's Google Apps Script Web App
 * (no nested wrapper object, exact camelCase keys).
 * Ensures:
 * - spectralRolloffHz = mean Rolloff 85% (features[13])
 * - dominantFreqHz    = mean Dominant Frequency (features[17])
 * - rmsEnergy         = mean Frame RMS (features[21])
 */
export function buildFlatSheetsPayload(record: HistoryRecord): FlatSheetsPayload {
  let isoTs = record.isoTimestamp;
  if (!isoTs) {
    const parsed = record.timestamp ? new Date(record.timestamp.replace(' ', 'T')) : new Date();
    isoTs = Number.isNaN(parsed.getTime()) ? new Date().toISOString() : parsed.toISOString();
  }

  return {
    timestamp: isoTs,
    source: mapInputMethodToSheetsSource(record.input_method),
    filename: record.source_name,
    sampleRate: Math.round(record.sample_rate_hz),
    durationSec: Number(record.duration_sec.toFixed(2)),
    spectralRolloffHz: Number(record.spectral_rolloff_hz.toFixed(1)),
    dominantFreqHz: Number(record.peak_freq_hz.toFixed(1)),
    rmsEnergy: Number(record.rms_energy.toFixed(4)),
    predictedClass: record.predicted_class,
    confidence: Number(record.confidence_pct.toFixed(1)),
    verifiedLabel: record.verified_label ?? '',
    notes: record.notes ?? '',
  };
}

export function createHistoryRecord(params: {
  existingRecords: HistoryRecord[];
  sourceName: string;
  inputMethod: InputMethod;
  channels: number;
  originalSampleRate?: number;
  dsp: DspAnalysisResult;
  prediction: PredictionResult;
  notes: string;
  verifiedLabel?: string;
  now?: Date;
}): HistoryRecord {
  const now = params.now ?? new Date();
  const testId = generateTestId(params.existingRecords, now);
  const reportedSampleRate = Math.round(params.originalSampleRate || params.dsp.sampleRate);

  // Explicit 48-feature index mapping per V2 specification:
  // features[13] = Spectral Rolloff 85% mean (Hz)
  // features[17] = Dominant Frequency mean (Hz)
  // features[21] = Frame RMS mean
  const rolloff85Hz = params.dsp.featureVector48[13] ?? params.dsp.features.rolloff85Mean;
  const dominantFreqHz = params.dsp.featureVector48[17] ?? params.dsp.features.dominantFreqMean;
  const rmsEnergy = params.dsp.featureVector48[21] ?? params.dsp.features.rmsMean;
  const centroidHz = params.dsp.featureVector48[15] ?? params.dsp.features.centroidMean;
  const zcrVal = params.dsp.featureVector48[22] ?? params.dsp.features.zcrMean;

  return {
    test_id: testId,
    timestamp: formatLocalTimestamp(now),
    isoTimestamp: now.toISOString(),
    source_name: params.sourceName,
    input_method: params.inputMethod,
    sample_rate_hz: reportedSampleRate,
    duration_sec: Number(params.dsp.durationSec.toFixed(2)),
    channels: params.channels,
    total_frames: params.dsp.activeFrames,
    peak_freq_hz: Number(dominantFreqHz.toFixed(1)),
    spectral_rolloff_hz: Number(rolloff85Hz.toFixed(1)),
    spectral_centroid_hz: Number(centroidHz.toFixed(1)),
    rms_energy: Number(rmsEnergy.toFixed(4)),
    zcr: Number(zcrVal.toFixed(5)),
    predicted_class: params.prediction.predictedClass,
    confidence_pct: Number(params.prediction.confidencePct.toFixed(1)),
    class_probabilities: formatProbabilitiesSummary(
      params.prediction.probabilities,
      params.prediction.classesOrder,
    ),
    verified_label: params.verifiedLabel?.trim() ?? '',
    notes: params.notes.trim(),
    syncStatus: 'local',
    probabilitiesMap: { ...params.prediction.probabilities },
  };
}

export function extractSpreadsheetRow(record: HistoryRecord): SpreadsheetRow {
  return {
    test_id: record.test_id,
    timestamp: record.timestamp,
    source_name: record.source_name,
    input_method: record.input_method,
    sample_rate_hz: record.sample_rate_hz,
    duration_sec: record.duration_sec,
    channels: record.channels,
    total_frames: record.total_frames,
    peak_freq_hz: record.peak_freq_hz,
    spectral_rolloff_hz: record.spectral_rolloff_hz,
    spectral_centroid_hz: record.spectral_centroid_hz,
    rms_energy: record.rms_energy,
    zcr: record.zcr,
    predicted_class: record.predicted_class,
    confidence_pct: record.confidence_pct,
    class_probabilities: record.class_probabilities,
    notes: record.notes,
  };
}

// LocalStorage Persistence
export function loadSheetsConfig(): SheetsConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CONFIG);
    if (!raw) return { ...DEFAULT_SHEETS_CONFIG };
    const parsed = JSON.parse(raw);
    const savedUrl = typeof parsed.webAppUrl === 'string' ? parsed.webAppUrl.trim() : '';
    return {
      webAppUrl: savedUrl || DEFAULT_SHEETS_API_URL,
      autoSync: Boolean(parsed.autoSync),
      defaultNotes: typeof parsed.defaultNotes === 'string' ? parsed.defaultNotes : '',
      lastTestedAt: parsed.lastTestedAt,
      lastTestOk: parsed.lastTestOk,
    };
  } catch {
    return { ...DEFAULT_SHEETS_CONFIG };
  }
}

export function saveSheetsConfig(config: SheetsConfig): void {
  try {
    localStorage.setItem(STORAGE_KEYS.CONFIG, JSON.stringify(config));
  } catch {
    // Ignore storage quota issues
  }
}

export function loadHistoryRecords(): HistoryRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.HISTORY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.map((rec) => normalizeHistoryRecord(rec as HistoryRecord, true));
  } catch {
    return [];
  }
}

export function saveHistoryRecords(records: HistoryRecord[]): void {
  try {
    localStorage.setItem(STORAGE_KEYS.HISTORY, JSON.stringify(records));
  } catch {
    // Ignore storage quota issues
  }
}

export function loadCustomSamples(): TrainingSample[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CUSTOM_SAMPLES);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const validClassSet = new Set<string>(MACHINE_CLASSES);
    return parsed
      .filter(
        (s): s is TrainingSample =>
          Boolean(s) &&
          Array.isArray(s.featureVector48) &&
          s.featureVector48.length === V2_FEATURE_COUNT &&
          typeof s.label === 'string',
      )
      .map((s) => {
        const normalizedLabel = normalizeMachineClass(s.label);
        return {
          ...s,
          label: (validClassSet.has(normalizedLabel) ? normalizedLabel : 'non_mesin') as MachineClass,
        };
      });
  } catch {
    return [];
  }
}

export function saveCustomSamples(samples: TrainingSample[]): void {
  try {
    localStorage.setItem(STORAGE_KEYS.CUSTOM_SAMPLES, JSON.stringify(samples));
  } catch {
    // Ignore storage quota issues
  }
}

// Validate Google Apps Script Web App URL
export function isValidAppsScriptUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed) return false;
  try {
    const u = new URL(trimmed);
    return u.protocol === 'https:' || u.protocol === 'http:';
  } catch {
    return false;
  }
}

/**
 * Sends a CORS-safe FLAT JSON POST request (`Content-Type: text/plain;charset=utf-8`)
 * directly to the Google Apps Script Web App URL without nested wrappers.
 */
async function postFlatToAppsScript<T = unknown>(
  webAppUrl: string,
  flatPayload: FlatSheetsPayload,
): Promise<{ ok: boolean; data?: T; error?: string }> {
  if (!isValidAppsScriptUrl(webAppUrl)) {
    return { ok: false, error: 'URL Google Apps Script belum diatur atau format URL tidak valid.' };
  }

  try {
    const response = await fetch(webAppUrl.trim(), {
      method: 'POST',
      headers: {
        'Content-Type': 'text/plain;charset=utf-8',
      },
      body: JSON.stringify(flatPayload),
    });

    if (!response.ok) {
      return { ok: false, error: `Server merespons HTTP ${response.status} ${response.statusText}.` };
    }

    const text = await response.text();
    try {
      const json = JSON.parse(text);
      if (json && (json.status === 'error' || json.ok === false)) {
        return { ok: false, error: json.message || json.error || 'Apps Script mengembalikan error.' };
      }
      return { ok: true, data: json as T };
    } catch {
      if (text.includes('accounts.google.com') || text.includes('Sign in')) {
        return {
          ok: false,
          error: 'Akses ditolak Google. Pastikan deploy Web App menggunakan "Who has access: Anyone".',
        };
      }
      return { ok: true };
    }
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? `Gagal menghubungi Apps Script: ${err.message}` : 'Gagal mengirim data ke Spreadsheet.',
    };
  }
}

/**
 * Tests the Google Apps Script endpoint via read-only GET so it NEVER appends an empty/0 row to the sheet.
 */
export async function testSheetsConnection(
  webAppUrl: string,
): Promise<{ ok: boolean; message: string; sheetName?: string; rowCount?: number }> {
  if (!isValidAppsScriptUrl(webAppUrl)) {
    return { ok: false, message: 'URL Google Apps Script belum diatur atau format URL tidak valid.' };
  }

  try {
    const response = await fetch(webAppUrl.trim(), { method: 'GET' });
    if (!response.ok) {
      return { ok: false, message: `Server merespons HTTP ${response.status} ${response.statusText}.` };
    }
    const text = await response.text();
    if (text.includes('accounts.google.com') || text.includes('Sign in')) {
      return {
        ok: false,
        message: 'Akses ditolak Google. Pastikan deploy Web App menggunakan "Who has access: Anyone".',
      };
    }
    try {
      const json = JSON.parse(text);
      if (json && json.status === 'error') {
        return { ok: false, message: json.message || 'Apps Script mengembalikan error.' };
      }
      const rowCount = Array.isArray(json?.rows)
        ? json.rows.length
        : Array.isArray(json?.data)
          ? json.data.length
          : typeof json?.rowCount === 'number'
            ? json.rowCount
            : undefined;
      return {
        ok: true,
        sheetName: json?.sheetName,
        rowCount,
        message:
          rowCount !== undefined
            ? `Koneksi Google Sheets aktif (${rowCount} baris tercatat).`
            : 'Koneksi Google Sheets berhasil diverifikasi.',
      };
    } catch {
      return { ok: true, message: 'Endpoint Google Apps Script dapat diakses.' };
    }
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? `Gagal menghubungi Apps Script: ${err.message}` : 'Koneksi gagal.',
    };
  }
}

export async function syncSingleRecordToSheets(
  webAppUrl: string,
  record: HistoryRecord,
): Promise<{ ok: boolean; error?: string }> {
  const flatPayload = buildFlatSheetsPayload(record);
  const res = await postFlatToAppsScript(webAppUrl, flatPayload);
  return { ok: res.ok, error: res.error };
}

export async function syncBatchRecordsToSheets(
  webAppUrl: string,
  records: HistoryRecord[],
): Promise<{ ok: boolean; syncedIds: string[]; error?: string }> {
  if (records.length === 0) return { ok: true, syncedIds: [] };

  const syncedIds: string[] = [];
  let lastError: string | undefined;

  for (const record of records) {
    const res = await syncSingleRecordToSheets(webAppUrl, record);
    if (res.ok) {
      syncedIds.push(record.test_id);
    } else {
      lastError = res.error;
    }
  }

  if (syncedIds.length === 0) {
    return { ok: false, syncedIds: [], error: lastError || 'Gagal menyinkronkan data ke Spreadsheet.' };
  }

  return {
    ok: syncedIds.length === records.length,
    syncedIds,
    error: syncedIds.length < records.length ? lastError : undefined,
  };
}

function mapSheetsSourceToInputMethod(rawSource: string): InputMethod {
  const s = rawSource.trim().toLowerCase();
  if (s === 'rekam mikrofon' || s === 'live mic') return 'Live Mic';
  if (s === 'sample demo' || s === 'simulasi') return 'Simulasi';
  return 'Upload WAV';
}

export async function fetchHistoryFromSheets(
  webAppUrl: string,
): Promise<{ ok: boolean; records: HistoryRecord[]; error?: string }> {
  if (!isValidAppsScriptUrl(webAppUrl)) {
    return { ok: false, records: [], error: 'URL Google Apps Script belum diisi.' };
  }

  try {
    const separator = webAppUrl.includes('?') ? '&' : '?';
    const response = await fetch(`${webAppUrl.trim()}${separator}action=list`, {
      method: 'GET',
    });

    if (!response.ok) {
      return { ok: false, records: [], error: `HTTP ${response.status} saat mengambil riwayat.` };
    }

    const text = await response.text();
    let json: { status?: string; rows?: Record<string, unknown>[]; data?: Record<string, unknown>[]; message?: string };
    try {
      json = JSON.parse(text);
    } catch {
      return {
        ok: false,
        records: [],
        error: 'Respons bukan JSON valid. Pastikan fungsi doGet(e) sudah di-deploy dengan akses "Anyone".',
      };
    }

    if (json.status === 'error') {
      return { ok: false, records: [], error: json.message || 'Apps Script mengembalikan error.' };
    }

    const rawRows = Array.isArray(json.rows) ? json.rows : Array.isArray(json.data) ? json.data : [];
    const parsed: HistoryRecord[] = rawRows
      .filter((r) => r && (r.timestamp || r.filename || r.test_id))
      .map((r, idx) => {
        const rawTs = String(r.timestamp || '');
        const parsedDate = rawTs ? new Date(rawTs) : new Date();
        const displayTs = !Number.isNaN(parsedDate.getTime()) ? formatLocalTimestamp(parsedDate) : rawTs;
        const isoTs = !Number.isNaN(parsedDate.getTime()) ? parsedDate.toISOString() : rawTs;

        const sourceRaw = String(r.source || r.input_method || 'Upload WAV');
        const pred = normalizeMachineClass(
          String(r.predictedClass || r.predicted_class || 'non_mesin').trim() || 'non_mesin',
        );
        const rawVerified = String(r.verifiedLabel ?? r.verified_label ?? '').trim();
        const verified = rawVerified ? normalizeMachineClass(rawVerified) : '';
        const rawClassProbs = String(
          r.class_probabilities || `${pred}:${Number(r.confidence ?? r.confidence_pct ?? 0).toFixed(1)}%`,
        ).replace(/\bambient_urban:/g, 'non_mesin:');
        const fileName = String(r.filename || r.source_name || `sheets_row_${idx + 1}.wav`);
        const testId = String(r.test_id || `GS-${String(idx + 1).padStart(4, '0')}`);

        return {
          test_id: testId,
          timestamp: displayTs,
          isoTimestamp: isoTs,
          source_name: fileName,
          input_method: mapSheetsSourceToInputMethod(sourceRaw),
          sample_rate_hz: Number(r.sampleRate ?? r.sample_rate_hz) || 22050,
          duration_sec: Number(r.durationSec ?? r.duration_sec) || 0,
          channels: Number(r.channels) || 1,
          total_frames: Number(r.total_frames) || 0,
          peak_freq_hz: Number(r.dominantFreqHz ?? r.peak_freq_hz) || 0,
          spectral_rolloff_hz: Number(r.spectralRolloffHz ?? r.spectral_rolloff_hz) || 0,
          spectral_centroid_hz: Number(r.spectral_centroid_hz) || 0,
          rms_energy: Number(r.rmsEnergy ?? r.rms_energy) || 0,
          zcr: Number(r.zcr) || 0,
          predicted_class: pred,
          confidence_pct: Number(r.confidence ?? r.confidence_pct) || 0,
          class_probabilities: rawClassProbs,
          verified_label: verified,
          notes: String(r.notes || ''),
          syncStatus: 'synced',
        };
      });

    return { ok: true, records: parsed };
  } catch (err) {
    return {
      ok: false,
      records: [],
      error: err instanceof Error ? `Gagal menarik riwayat: ${err.message}` : 'Gagal memuat riwayat dari Spreadsheet.',
    };
  }
}

/**
 * Builds RFC-4180 CSV with UTF-8 BOM so Indonesian characters and columns open cleanly in Excel & Google Sheets.
 */
export function buildCsvUtf8Bom(records: HistoryRecord[]): string {
  const escapeCell = (value: unknown): string => {
    const str = value === null || value === undefined ? '' : String(value);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const lines: string[] = [SPREADSHEET_COLUMNS.join(',')];
  for (const record of records) {
    const row = extractSpreadsheetRow(record);
    lines.push(SPREADSHEET_COLUMNS.map((col) => escapeCell(row[col])).join(','));
  }

  return '\uFEFF' + lines.join('\r\n');
}

export function downloadCsvFile(records: HistoryRecord[], filename?: string): void {
  const csv = buildCsvUtf8Bom(records);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  const dateTag = new Date().toISOString().slice(0, 10);
  link.href = url;
  link.download = filename || `akustiklab-riwayat-${dateTag}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function downloadXlsxFile(records: HistoryRecord[], filename?: string): void {
  const rows = records.map((r) => buildFlatSheetsPayload(r));
  const headers: (keyof FlatSheetsPayload)[] = [
    'timestamp',
    'source',
    'filename',
    'sampleRate',
    'durationSec',
    'spectralRolloffHz',
    'dominantFreqHz',
    'rmsEnergy',
    'predictedClass',
    'confidence',
    'verifiedLabel',
    'notes',
  ];
  const worksheet = XLSX.utils.json_to_sheet(rows, { header: headers });

  worksheet['!cols'] = [
    { wch: 25 },
    { wch: 16 },
    { wch: 28 },
    { wch: 12 },
    { wch: 12 },
    { wch: 18 },
    { wch: 16 },
    { wch: 12 },
    { wch: 18 },
    { wch: 12 },
    { wch: 18 },
    { wch: 28 },
  ];

  const workbook = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(workbook, worksheet, 'Hasil_Analisis_Akustik');
  const dateTag = new Date().toISOString().slice(0, 10);
  XLSX.writeFile(workbook, filename || `akustiklab-riwayat-${dateTag}.xlsx`);
}

export const APPS_SCRIPT_CODE_GS = `/**
 * AcousticLab — Google Apps Script Web App Bridge (FLAT JSON 12 Kolom)
 * Menerima objek JSON datar langsung dari POST (Content-Type: text/plain;charset=utf-8).
 */

var SHEET_NAME = 'Log_Akustik_Mesin';
var HEADERS = [
  'timestamp',
  'source',
  'filename',
  'sampleRate',
  'durationSec',
  'spectralRolloffHz',
  'dominantFreqHz',
  'rmsEnergy',
  'predictedClass',
  'confidence',
  'verifiedLabel',
  'notes'
];

function getOrCreateSheet_() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sheet = ss.getSheetByName(SHEET_NAME);
  if (!sheet) {
    sheet = ss.insertSheet(SHEET_NAME);
  }
  if (sheet.getLastRow() === 0) {
    sheet.appendRow(HEADERS);
    sheet.getRange(1, 1, 1, HEADERS.length).setFontWeight('bold');
    sheet.setFrozenRows(1);
  }
  return sheet;
}

function jsonResponse_(payload) {
  return ContentService
    .createTextOutput(JSON.stringify(payload))
    .setMimeType(ContentService.MimeType.JSON);
}

function doPost(e) {
  try {
    var sheet = getOrCreateSheet_();
    var data = e && e.postData && e.postData.contents ? JSON.parse(e.postData.contents) : {};
    var values = HEADERS.map(function(key) {
      return data[key] !== undefined && data[key] !== null ? data[key] : '';
    });
    sheet.appendRow(values);
    return jsonResponse_({ status: 'ok', appended: 1, timestamp: data.timestamp || '' });
  } catch (err) {
    return jsonResponse_({ status: 'error', message: String(err) });
  }
}

function doGet(e) {
  try {
    var sheet = getOrCreateSheet_();
    var lastRow = sheet.getLastRow();
    if (lastRow <= 1) {
      return jsonResponse_({ status: 'ok', sheetName: sheet.getName(), rowCount: 0, rows: [] });
    }
    var data = sheet.getRange(2, 1, lastRow - 1, HEADERS.length).getValues();
    var rows = data.map(function(arr) {
      var obj = {};
      for (var i = 0; i < HEADERS.length; i++) {
        obj[HEADERS[i]] = arr[i];
      }
      return obj;
    }).reverse();
    return jsonResponse_({ status: 'ok', sheetName: sheet.getName(), rowCount: rows.length, rows: rows });
  } catch (err) {
    return jsonResponse_({ status: 'error', message: String(err) });
  }
}
`;
