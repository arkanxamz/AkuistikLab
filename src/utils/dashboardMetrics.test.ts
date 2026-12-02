import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { getBaselineDataset } from '../ml/seedDataset';
import { trainAndEvaluateRandomForest } from '../ml/randomForest';
import { buildInitialSeedHistory, computeDashboardSummary } from './dashboardMetrics';

describe('Dashboard Metrics & Initial Seed History', () => {
  it('computes KPI aggregates, attention counts, daily trend series, and class distribution', () => {
    const dataset = getBaselineDataset();
    const { model } = trainAndEvaluateRandomForest(dataset, { nTrees: 20, maxDepth: 8, seed: 2026 });
    const seedRecords = buildInitialSeedHistory(model, new Date('2026-11-29T10:00:00'));

    assert.equal(seedRecords.length, 8);
    const summary = computeDashboardSummary(seedRecords);

    assert.equal(summary.totalTests, 8);
    assert.ok(summary.avgConfidencePct > 50 && summary.avgConfidencePct <= 100);
    assert.ok(summary.avgRolloffHz > 200);
    assert.equal(summary.unsyncedCount, 3);
    assert.ok(summary.attentionCount >= 3);
    assert.ok(summary.dailySeries.length >= 4);

    const totalDistCount = summary.classDistribution.reduce((acc, item) => acc + item.count, 0);
    assert.equal(totalDistCount, 8);
  });
});
