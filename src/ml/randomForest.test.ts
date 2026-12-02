import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { getBaselineDataset } from './seedDataset';
import {
  buildEvaluationFromExternalModel,
  formatActiveModelBadge,
  getPredictionInsight,
  isValidV2CachedModel,
  predictWithExternalModel,
  trainAndEvaluateRandomForest,
  validateExternalRfModelJson,
} from './randomForest';
import { analyzeSignalDSP } from '../dsp/fft';
import { synthesizeMachineSignal } from '../dsp/synthesizer';
import {
  MACHINE_CLASSES,
  V2_FEATURE_COUNT,
  V2_MODEL_VERSION,
  type ExternalRfModelJson,
  type PredictionResult,
  type StoredExternalModel,
} from '../types/acoustic';

describe('Random Forest Classifier — Local 48-Feature & External UrbanSound8K V2 JSON Model', () => {
  it('achieves >= 85% hold-out test accuracy on the 48-feature baseline acoustic dataset', () => {
    const dataset = getBaselineDataset();
    assert.equal(dataset.length, 100);
    assert.equal(dataset[0].featureVector48.length, 48);

    const { model, evaluation } = trainAndEvaluateRandomForest(dataset, {
      nTrees: 25,
      maxDepth: 8,
      trainRatio: 0.8,
      seed: 2026,
    });

    assert.equal(evaluation.modelSource, 'local_rf');
    assert.equal(evaluation.featureCount, 48);
    assert.equal(evaluation.trainCount + evaluation.testCount, 100);
    assert.ok(
      evaluation.accuracy >= 0.85,
      `Expected baseline accuracy >= 85%, got ${(evaluation.accuracy * 100).toFixed(1)}%`,
    );
    assert.equal(evaluation.confusionMatrix.length, MACHINE_CLASSES.length);
    assert.equal(evaluation.featureImportances.length, 48);

    const testSynth = synthesizeMachineSignal('drilling', {
      sampleRate: 22050,
      durationSec: 0.8,
      seed: 98765,
    });
    const dsp = analyzeSignalDSP(testSynth.samples, 22050);
    const pred = model.predict(dsp.featureVector48);
    assert.equal(pred.predictedClass, 'drilling');
    assert.equal(pred.modelSource, 'local_rf');
    assert.ok(pred.confidencePct >= 50);

    const probSum = Object.values(pred.probabilities).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(probSum - 100) < 1.0, `Probabilities should sum to ~100%, got ${probSum}`);
  });

  it('validates V2 48-feature JSON schema (5 classes incl. non_mesin), traverses trees up to index 47, and formats exact badge', () => {
    const mockModel: ExternalRfModelJson = {
      version: V2_MODEL_VERSION,
      feature_count: V2_FEATURE_COUNT,
      sample_rate: 22050,
      n_fft: 2048,
      hop_length: 1024,
      eval_fold: 10,
      classes: ['air_conditioner', 'drilling', 'engine_idling', 'jackhammer', 'non_mesin'],
      test_accuracy: 76.48,
      confusion_matrix: [
        [66, 1, 4, 22, 7],
        [1, 62, 7, 18, 12],
        [7, 0, 68, 12, 6],
        [0, 8, 0, 88, 0],
        [0, 6, 1, 3, 90],
      ],
      train_samples: 4511,
      test_samples: 489,
      trees: Array.from({ length: 100 }, (_, idx) =>
        idx % 2 === 0
          ? {
              // Splits on feature[13] (rolloff_85_mean)
              f: 13,
              t: 2000,
              l: { p: [0.1, 0.05, 0.75, 0.05, 0.05] },
              r: { p: [0.05, 0.8, 0.05, 0.05, 0.05] },
            }
          : {
              // Splits on feature[47] (rms_p90_p50)
              f: 47,
              t: 1.5,
              l: { p: [0.7, 0.05, 0.1, 0.05, 0.1] },
              r: { p: [0.05, 0.75, 0.05, 0.1, 0.05] },
            },
      ),
    };

    const validated = validateExternalRfModelJson(mockModel);
    assert.equal(validated.ok, true);
    if (!validated.ok) return;

    assert.equal(validated.model.version, 'urbansound8k-rf-v2-48feat');
    assert.equal(validated.model.feature_count, 48);
    assert.ok(Math.abs(validated.model.test_accuracy - 0.7648) < 1e-6);

    const stored: StoredExternalModel = {
      version: V2_MODEL_VERSION,
      feature_count: 48,
      fileName: 'urbansound8k-rf-v2-48feat.json',
      loadedAt: '2026-11-30T01:00:00.000Z',
      source: 'cloud',
      model: validated.model,
    };
    assert.equal(isValidV2CachedModel(stored), true);

    // Stale V1 32-feature cache must fail isValidV2CachedModel
    const staleV1Cache = {
      ...stored,
      version: 'urbansound8k-rf-v1-32feat',
      feature_count: 32,
    } as StoredExternalModel;
    assert.equal(isValidV2CachedModel(staleV1Cache), false);

    // Badge formatting matches user specification exactly
    const dummyLocalEval = buildEvaluationFromExternalModel(stored, 0);
    const badge = formatActiveModelBadge(stored, dummyLocalEval);
    assert.equal(badge, 'Model Aktif: UrbanSound8K V2 · 100 trees · 76.48%');

    // Input with high rolloff85 (3500 Hz) and rms_p90_p50 = 2.1 -> drilling wins
    const highFreqVec = new Array(48).fill(0);
    highFreqVec[13] = 3500;
    highFreqVec[47] = 2.1;
    const predHigh = predictWithExternalModel(validated.model, highFreqVec);
    assert.equal(predHigh.predictedClass, 'drilling');
    assert.equal(predHigh.modelSource, 'urbansound8k_json');
    assert.equal(predHigh.confidencePct, 77.5);
    assert.deepEqual(predHigh.classesOrder, mockModel.classes);

    // Input with low rolloff85 (900 Hz) and rms_p90_p50 = 1.1 -> engine_idling (42.5%) vs air_conditioner (40.0%) -> Ambiguous (< 45%)!
    const ambigVec = new Array(48).fill(0);
    ambigVec[13] = 900;
    ambigVec[47] = 1.1;
    const predAmbig = predictWithExternalModel(validated.model, ambigVec);
    const insight = getPredictionInsight(predAmbig);
    assert.equal(insight.isAmbiguous, true);
    assert.equal(insight.ranked.length, 5);
    assert.equal(insight.topTwo[0].className, 'engine_idling');
    assert.equal(insight.topTwo[1].className, 'air_conditioner');
    // Strictly sorted descending
    for (let i = 1; i < insight.ranked.length; i++) {
      assert.ok(insight.ranked[i - 1].probability >= insight.ranked[i].probability);
    }

    // Evaluation builder from external V2 JSON
    assert.equal(dummyLocalEval.modelSource, 'urbansound8k_json');
    assert.equal(dummyLocalEval.featureCount, 48);
    assert.equal(dummyLocalEval.trainCount, 4511);
    assert.equal(dummyLocalEval.testCount, 489);
    assert.equal(dummyLocalEval.nTrees, 100);
    assert.equal(dummyLocalEval.classes.length, 5);
    assert.equal(dummyLocalEval.featureImportances.length, 48);
    const top2 = dummyLocalEval.featureImportances.slice(0, 2).map((fi) => fi.featureIndex).sort((a, b) => a - b);
    assert.deepEqual(top2, [13, 47]);
  });

  it('rejects malformed or legacy 32-feature external model JSON cleanly', () => {
    assert.equal(validateExternalRfModelJson(null).ok, false);
    assert.equal(
      validateExternalRfModelJson({
        version: 'urbansound8k-rf-v1',
        feature_count: 32,
        classes: ['a', 'b'],
        test_accuracy: 0.9,
        confusion_matrix: [
          [10, 0],
          [0, 10],
        ],
        train_samples: 100,
        test_samples: 20,
        trees: [{ p: [0.5, 0.5] }],
      }).ok,
      false,
    );
    assert.equal(
      validateExternalRfModelJson({
        classes: ['a', 'b'],
        test_accuracy: 0.9,
        confusion_matrix: [
          [10, 0],
          [0, 10],
        ],
        train_samples: 100,
        test_samples: 20,
        trees: [{ f: 48, t: 0.5, l: { p: [1, 0] }, r: { p: [0, 1] } }], // invalid feature index >= 48
      }).ok,
      false,
    );

    // Non-ambiguous prediction (>= 45%)
    const clearPred: PredictionResult = {
      predictedClass: 'jackhammer',
      confidencePct: 68.5,
      probabilities: {
        air_conditioner: 5.5,
        drilling: 14.0,
        engine_idling: 8.0,
        jackhammer: 68.5,
        non_mesin: 4.0,
      },
      classesOrder: ['air_conditioner', 'drilling', 'engine_idling', 'jackhammer', 'non_mesin'],
      modelSource: 'urbansound8k_json',
    };
    const clearInsight = getPredictionInsight(clearPred);
    assert.equal(clearInsight.isAmbiguous, false);
    assert.equal(clearInsight.ranked[0].className, 'jackhammer');
    assert.equal(clearInsight.ranked[4].className, 'non_mesin');
  });
});
