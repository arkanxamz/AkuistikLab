import {
  getClassMeta,
  MACHINE_CLASSES,
  normalizeMachineClass,
  type HistoryRecord,
  type MachineClass,
} from '../types/acoustic';
import { analyzeSignalDSP } from '../dsp/fft';
import { synthesizeMachineSignal } from '../dsp/synthesizer';
import type { RandomForestClassifier } from '../ml/randomForest';
import { createHistoryRecord } from '../services/sheetsService';

export interface DailyMetricPoint {
  dateKey: string; // YYYY-MM-DD
  label: string; // DD/MM
  testCount: number;
  avgRolloffHz: number;
}

export interface ClassDistributionItem {
  className: string;
  labelId: string;
  color: string;
  count: number;
  percentage: number;
}

export interface DashboardSummary {
  totalTests: number;
  avgConfidencePct: number;
  avgRolloffHz: number;
  unsyncedCount: number;
  lowConfidenceCount: number;
  attentionCount: number;
  dailySeries: DailyMetricPoint[];
  classDistribution: ClassDistributionItem[];
}

export function computeDashboardSummary(
  records: HistoryRecord[],
  activeClasses?: string[],
): DashboardSummary {
  const totalTests = records.length;

  let confSum = 0;
  let rolloffSum = 0;
  let unsyncedCount = 0;
  let lowConfidenceCount = 0;
  let attentionCount = 0;

  const dailyMap = new Map<string, { count: number; rolloffSum: number }>();
  const classCounts = new Map<string, number>();

  const seedClasses =
    activeClasses && activeClasses.length > 0
      ? activeClasses.map(normalizeMachineClass)
      : [...MACHINE_CLASSES];
  for (const cls of seedClasses) classCounts.set(cls, 0);

  for (const r of records) {
    confSum += r.confidence_pct;
    rolloffSum += r.spectral_rolloff_hz;
    const isUnsynced = r.syncStatus !== 'synced';
    const isLowConf = r.confidence_pct < 60;
    if (isUnsynced) unsyncedCount++;
    if (isLowConf) lowConfidenceCount++;
    if (isUnsynced || isLowConf) attentionCount++;

    const dateKey = (r.timestamp || '').slice(0, 10) || 'Lainnya';
    const curr = dailyMap.get(dateKey) ?? { count: 0, rolloffSum: 0 };
    curr.count += 1;
    curr.rolloffSum += r.spectral_rolloff_hz;
    dailyMap.set(dateKey, curr);

    const normalizedClass = normalizeMachineClass(r.predicted_class);
    classCounts.set(normalizedClass, (classCounts.get(normalizedClass) ?? 0) + 1);
  }

  const sortedDates = Array.from(dailyMap.keys()).sort((a, b) => a.localeCompare(b)).slice(-7);
  const dailySeries: DailyMetricPoint[] = sortedDates.map((dateKey) => {
    const entry = dailyMap.get(dateKey)!;
    const parts = dateKey.split('-');
    const label = parts.length === 3 ? `${parts[2]}/${parts[1]}` : dateKey;
    return {
      dateKey,
      label,
      testCount: entry.count,
      avgRolloffHz: Math.round(entry.rolloffSum / entry.count),
    };
  });

  const orderedClasses = Array.from(classCounts.keys());
  const classDistribution: ClassDistributionItem[] = orderedClasses.map((cls) => {
    const count = classCounts.get(cls) ?? 0;
    const meta = getClassMeta(cls);
    return {
      className: cls,
      labelId: meta.labelId,
      color: meta.accentColor,
      count,
      percentage: totalTests > 0 ? Number(((count / totalTests) * 100).toFixed(1)) : 0,
    };
  });

  return {
    totalTests,
    avgConfidencePct: totalTests > 0 ? Number((confSum / totalTests).toFixed(1)) : 0,
    avgRolloffHz: totalTests > 0 ? Math.round(rolloffSum / totalTests) : 0,
    unsyncedCount,
    lowConfidenceCount,
    attentionCount,
    dailySeries,
    classDistribution,
  };
}

/**
 * Generates deterministic initial laboratory logs using the real 48-feature DSP + Random Forest pipeline
 * so the Dashboard opens with authentic spectral records ready for inspection and Sheets sync.
 */
export function buildInitialSeedHistory(model: RandomForestClassifier, now: Date = new Date()): HistoryRecord[] {
  const specs: Array<{
    cls: MachineClass;
    daysAgo: number;
    hour: number;
    minute: number;
    sourceName: string;
    method: 'Upload WAV' | 'Live Mic' | 'Simulasi';
    notes: string;
    seed: number;
    synced: boolean;
  }> = [
    {
      cls: 'engine_idling',
      daysAgo: 4,
      hour: 9,
      minute: 15,
      sourceName: 'genset_gedung_d4_01.wav',
      method: 'Upload WAV',
      notes: 'Area Generator Gedung D4',
      seed: 5101,
      synced: true,
    },
    {
      cls: 'air_conditioner',
      daysAgo: 4,
      hour: 13,
      minute: 40,
      sourceName: 'chiller_rooftop_b.wav',
      method: 'Upload WAV',
      notes: 'Unit Chiller Lantai Atap B',
      seed: 5102,
      synced: true,
    },
    {
      cls: 'drilling',
      daysAgo: 3,
      hour: 10,
      minute: 22,
      sourceName: 'bengkel_bor_logam.wav',
      method: 'Live Mic',
      notes: 'Bengkel Mekanik Jarak 2m',
      seed: 5103,
      synced: true,
    },
    {
      cls: 'jackhammer',
      daysAgo: 2,
      hour: 14,
      minute: 5,
      sourceName: 'proyek_jalan_utara.wav',
      method: 'Upload WAV',
      notes: 'Koridor Proyek Jalan Utara',
      seed: 5104,
      synced: true,
    },
    {
      cls: 'engine_idling',
      daysAgo: 2,
      hour: 16,
      minute: 18,
      sourceName: 'pompa_diesel_parkir.wav',
      method: 'Live Mic',
      notes: 'Ruang Pompa Parkiran Timur',
      seed: 5105,
      synced: true,
    },
    {
      cls: 'air_conditioner',
      daysAgo: 1,
      hour: 11,
      minute: 12,
      sourceName: 'outdoor_hvac_lab.wav',
      method: 'Upload WAV',
      notes: 'Sisi Barat Lab Akustik',
      seed: 5106,
      synced: false,
    },
    {
      cls: 'drilling',
      daysAgo: 1,
      hour: 15,
      minute: 30,
      sourceName: 'sim_drilling_kalibrasi.wav',
      method: 'Simulasi',
      notes: 'Kalibrasi Frekuensi Menengah-Tinggi',
      seed: 5107,
      synced: false,
    },
    {
      cls: 'non_mesin',
      daysAgo: 0,
      hour: 8,
      minute: 45,
      sourceName: 'latar_gerbang_kampus.wav',
      method: 'Live Mic',
      notes: 'Pengukuran Latar Pagi Hari',
      seed: 5108,
      synced: false,
    },
  ];

  const records: HistoryRecord[] = [];
  for (const spec of specs) {
    const dt = new Date(now.getTime() - spec.daysAgo * 86400_000);
    dt.setHours(spec.hour, spec.minute, 0, 0);

    const synth = synthesizeMachineSignal(spec.cls, {
      sampleRate: 22050,
      durationSec: 1.2,
      seed: spec.seed,
    });
    const dsp = analyzeSignalDSP(synth.samples, synth.sampleRate);
    const prediction = model.predict(dsp.featureVector48);

    const rec = createHistoryRecord({
      existingRecords: records,
      sourceName: spec.sourceName,
      inputMethod: spec.method,
      channels: 1,
      dsp,
      prediction,
      notes: spec.notes,
      now: dt,
    });
    rec.syncStatus = spec.synced ? 'synced' : 'local';
    rec.isSeed = true;
    records.push(rec);
  }

  return records.sort((a, b) => b.timestamp.localeCompare(a.timestamp));
}
