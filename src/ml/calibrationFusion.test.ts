import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  fusePredictionWithMicCalibration,
  scaledCosineSimilarity,
} from './calibrationFusion';
import {
  buildFlatSheetsPayload,
  createHistoryRecord,
  DEFAULT_SHEETS_API_URL,
  mapInputMethodToSheetsSource,
} from '../services/sheetsService';
import { analyzeSignalDSP } from '../dsp/fft';
import { synthesizeMachineSignal } from '../dsp/synthesizer';
import type { MicCalibrationSample, PredictionResult } from '../types/acoustic';

describe('Mic Calibration Cosine Fusion (48-Feature V2) & Flat Google Sheets Payload', () => {
  it('computes high cosine similarity for matching room signals (48 features) and boosts RF prediction accurately', () => {
    const engine1 = synthesizeMachineSignal('engine_idling', { sampleRate: 22050, durationSec: 1.0, seed: 101 });
    const engine2 = synthesizeMachineSignal('engine_idling', { sampleRate: 22050, durationSec: 1.0, seed: 102 });
    const drill = synthesizeMachineSignal('drilling', { sampleRate: 22050, durationSec: 1.0, seed: 201 });

    const dspEngine1 = analyzeSignalDSP(engine1.samples, 22050);
    const dspEngine2 = analyzeSignalDSP(engine2.samples, 22050);
    const dspDrill = analyzeSignalDSP(drill.samples, 22050);

    const simSame = scaledCosineSimilarity(dspEngine1.featureVector48, dspEngine2.featureVector48);
    const simDiff = scaledCosineSimilarity(dspEngine1.featureVector48, dspDrill.featureVector48);

    assert.ok(simSame > 0.9, `Expected same-class cosine similarity > 0.9, got ${simSame}`);
    assert.ok(simSame > simDiff, `Expected same-class sim (${simSame}) > diff-class sim (${simDiff})`);

    const uncertainRf: PredictionResult = {
      predictedClass: 'air_conditioner',
      confidencePct: 42,
      probabilities: {
        air_conditioner: 42,
        drilling: 8,
        engine_idling: 36,
        jackhammer: 8,
        non_mesin: 6,
      },
      classesOrder: ['air_conditioner', 'drilling', 'engine_idling', 'jackhammer', 'non_mesin'],
      modelSource: 'urbansound8k_json',
    };

    const calibrationSamples: MicCalibrationSample[] = [
      {
        id: 'CAL-1',
        label: 'engine_idling',
        featureVector48: dspEngine1.featureVector48,
        sourceName: 'mic_engine.wav',
        inputMethod: 'Live Mic',
        createdAt: '2026-11-30T05:00:00.000Z',
      },
      {
        id: 'CAL-2',
        label: 'drilling',
        featureVector48: dspDrill.featureVector48,
        sourceName: 'mic_drill.wav',
        inputMethod: 'Live Mic',
        createdAt: '2026-11-30T05:01:00.000Z',
      },
    ];

    const fused = fusePredictionWithMicCalibration(
      uncertainRf,
      dspEngine2.featureVector48,
      calibrationSamples,
    );
    assert.equal(fused.calibrationApplied, true);
    assert.equal(fused.predictedClass, 'engine_idling');
    assert.ok(fused.probabilities.engine_idling > uncertainRf.probabilities.engine_idling);

    const sum = Object.values(fused.probabilities).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 100) < 0.5, `Fused probabilities must sum to ~100%, got ${sum}`);
  });

  it('builds the exact 12-key FLAT JSON payload mapping features[13], features[17], features[21] accurately', () => {
    assert.equal(
      DEFAULT_SHEETS_API_URL,
      'https://script.google.com/macros/s/AKfycbyi-8iZ5qtIv1dtph4Q-vP74Is8UUe_M7DISQo_3xeTX0pF52fUo_6zxM2SY40sS1gVNA/exec',
    );
    assert.equal(mapInputMethodToSheetsSource('Upload WAV'), 'Upload WAV');
    assert.equal(mapInputMethodToSheetsSource('Live Mic'), 'Rekam Mikrofon');
    assert.equal(mapInputMethodToSheetsSource('Simulasi'), 'Sample Demo');

    const synth = synthesizeMachineSignal('engine_idling', { sampleRate: 22050, durationSec: 1.5, seed: 303 });
    const dsp = analyzeSignalDSP(synth.samples, 22050);
    const pred: PredictionResult = {
      predictedClass: 'engine_idling',
      confidencePct: 78.4,
      probabilities: {
        air_conditioner: 6.0,
        drilling: 10.6,
        engine_idling: 78.4,
        jackhammer: 3.0,
        non_mesin: 2.0,
      },
      classesOrder: ['air_conditioner', 'drilling', 'engine_idling', 'jackhammer', 'non_mesin'],
      modelSource: 'urbansound8k_json',
    };

    const rec = createHistoryRecord({
      existingRecords: [],
      sourceName: 'genset_lab.wav',
      inputMethod: 'Live Mic',
      channels: 1,
      originalSampleRate: 48000,
      dsp,
      prediction: pred,
      notes: 'Uji ruang genset',
      verifiedLabel: 'engine_idling',
      now: new Date('2026-11-30T05:15:00.000Z'),
    });

    const payload = buildFlatSheetsPayload(rec);
    assert.deepEqual(Object.keys(payload), [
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
    ]);

    // Verify exact mapping to V2 48-feature indices [13], [17], [21]
    assert.equal(payload.spectralRolloffHz, Number(dsp.featureVector48[13].toFixed(1)));
    assert.equal(payload.dominantFreqHz, Number(dsp.featureVector48[17].toFixed(1)));
    assert.equal(payload.rmsEnergy, Number(dsp.featureVector48[21].toFixed(4)));
    assert.equal(payload.timestamp, '2026-11-30T05:15:00.000Z');
    assert.equal(payload.source, 'Rekam Mikrofon');
    assert.equal(payload.filename, 'genset_lab.wav');
    assert.equal(payload.sampleRate, 48000);
    assert.equal(payload.durationSec, 1.5);
    assert.equal(payload.predictedClass, 'engine_idling');
    assert.equal(payload.confidence, 78.4);
    assert.equal(payload.verifiedLabel, 'engine_idling');
    assert.equal(payload.notes, 'Uji ruang genset');
  });
});
