import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { getBaselineDataset } from '../ml/seedDataset';
import { trainAndEvaluateRandomForest } from '../ml/randomForest';
import { buildInitialSeedHistory, computeDashboardSummary } from './dashboardMetrics';
import { getClassMeta, MACHINE_CLASSES, normalizeMachineClass } from '../types/acoustic';

describe('Dashboard Metrics & Initial Seed History', () => {
  it('computes KPI aggregates, attention counts, daily trend series, 5-class normalization, and seed flags', () => {
    assert.deepEqual(MACHINE_CLASSES, [
      'engine_idling',
      'drilling',
      'air_conditioner',
      'jackhammer',
      'non_mesin',
    ]);
    assert.equal(normalizeMachineClass('ambient_urban'), 'non_mesin');
    assert.equal(getClassMeta('ambient_urban').id, 'non_mesin');

    const dataset = getBaselineDataset();
    const { model } = trainAndEvaluateRandomForest(dataset, { nTrees: 20, maxDepth: 8, seed: 2026 });
    const seedRecords = buildInitialSeedHistory(model, new Date('2026-11-29T10:00:00'));

    assert.equal(seedRecords.length, 8);
    assert.ok(seedRecords.every((r) => r.isSeed === true));
    assert.ok(seedRecords.every((r) => r.predicted_class !== 'ambient_urban'));

    // Also test legacy record with ambient_urban normalizes cleanly into non_mesin (5 classes total)
    const legacyMutated = seedRecords.map((r, i) =>
      i === 0 ? { ...r, predicted_class: 'ambient_urban' } : r,
    );
    const summary = computeDashboardSummary(legacyMutated);

    assert.equal(summary.totalTests, 8);
    assert.ok(summary.avgConfidencePct > 50 && summary.avgConfidencePct <= 100);
    assert.ok(summary.avgRolloffHz > 200);
    assert.equal(summary.unsyncedCount, 3);
    assert.ok(summary.attentionCount >= 3);
    assert.ok(summary.dailySeries.length >= 4);

    assert.equal(summary.classDistribution.length, 5);
    assert.ok(summary.classDistribution.every((d) => d.className !== 'ambient_urban'));
    const totalDistCount = summary.classDistribution.reduce((acc, item) => acc + item.count, 0);
    assert.equal(totalDistCount, 8);
  });
});
