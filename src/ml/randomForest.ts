import {
  FEATURE_48_LABELS,
  FEATURE_48_NAMES,
  MACHINE_CLASSES,
  V2_FEATURE_COUNT,
  V2_MODEL_VERSION,
  type ClassMetrics,
  type ExternalRfModelJson,
  type ExternalTreeNode,
  type ModelEvaluation,
  type PredictionResult,
  type StoredExternalModel,
  type TrainingSample,
} from '../types/acoustic';
import { createPrng } from '../dsp/synthesizer';

export const AMBIGUOUS_CONFIDENCE_THRESHOLD = 45;

export interface RankedClassProbability {
  className: string;
  probability: number;
  rank: number;
}

export interface PredictionInsight {
  ranked: RankedClassProbability[];
  isAmbiguous: boolean;
  topTwo: RankedClassProbability[];
}

/**
 * Returns all classes sorted in descending order of probability, plus an ambiguity flag
 * when the top confidence is below 45% (highlighting the top 2 candidate classes).
 */
export function getPredictionInsight(
  prediction: PredictionResult,
  fallbackClasses: string[] = [...MACHINE_CLASSES],
): PredictionInsight {
  const baseClasses =
    prediction.classesOrder.length > 0
      ? prediction.classesOrder
      : Object.keys(prediction.probabilities).length > 0
        ? Object.keys(prediction.probabilities)
        : fallbackClasses;

  const uniqueClasses = Array.from(new Set(baseClasses));
  const sorted = uniqueClasses
    .map((className) => ({
      className,
      probability: Number((prediction.probabilities[className] ?? 0).toFixed(2)),
    }))
    .sort((a, b) => {
      if (b.probability !== a.probability) return b.probability - a.probability;
      return a.className.localeCompare(b.className);
    })
    .map((item, idx) => ({
      ...item,
      rank: idx + 1,
    }));

  const topConfidence = sorted[0]?.probability ?? prediction.confidencePct;
  const isAmbiguous = topConfidence < AMBIGUOUS_CONFIDENCE_THRESHOLD;

  return {
    ranked: sorted,
    isAmbiguous,
    topTwo: sorted.slice(0, 2),
  };
}

/**
 * Verifies whether a cached IndexedDB model strictly matches V2 (48 features).
 */
export function isValidV2CachedModel(stored: StoredExternalModel | null | undefined): stored is StoredExternalModel {
  if (!stored || !stored.model) return false;
  return (
    stored.version === V2_MODEL_VERSION &&
    stored.feature_count === V2_FEATURE_COUNT &&
    stored.model.version === V2_MODEL_VERSION &&
    stored.model.feature_count === V2_FEATURE_COUNT &&
    Array.isArray(stored.model.trees) &&
    stored.model.trees.length > 0
  );
}

/**
 * Formats the standard model status badge string for UI display.
 * For V2 cloud model (100 trees, 76.48%), outputs:
 * `Model Aktif: UrbanSound8K V2 · 100 trees · 76.48%`
 */
export function formatActiveModelBadge(
  externalModel: StoredExternalModel | null,
  localEvaluation: ModelEvaluation,
): string {
  if (externalModel) {
    const nTrees = externalModel.model.trees.length;
    const accPct = (externalModel.model.test_accuracy * 100).toFixed(2);
    return `Model Aktif: UrbanSound8K V2 · ${nTrees} trees · ${accPct}%`;
  }
  const accPct = (localEvaluation.accuracy * 100).toFixed(2);
  return `Model Aktif: RF Lokal 48 Fitur · ${localEvaluation.nTrees} trees · ${accPct}%`;
}

interface TreeNode {
  isLeaf: boolean;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  classCounts: number[];
}

function giniImpurity(counts: number[], total: number): number {
  if (total === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < counts.length; i++) {
    const p = counts[i] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function computeMetricsFromConfusionMatrix(
  classes: string[],
  confusionMatrix: number[][],
): {
  perClassMetrics: ClassMetrics[];
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  computedAccuracy: number;
  totalSupport: number;
} {
  const numClasses = classes.length;
  let totalCorrect = 0;
  let totalSupport = 0;

  const perClassMetrics: ClassMetrics[] = classes.map((className, c) => {
    const row = confusionMatrix[c] ?? [];
    const tp = Number(row[c] ?? 0);
    let fn = 0;
    let fp = 0;
    for (let i = 0; i < numClasses; i++) {
      if (i !== c) {
        fn += Number((confusionMatrix[c] ?? [])[i] ?? 0);
        fp += Number((confusionMatrix[i] ?? [])[c] ?? 0);
      }
    }
    const support = tp + fn;
    totalCorrect += tp;
    totalSupport += support;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { className, precision, recall, f1, support };
  });

  const denom = Math.max(1, numClasses);
  const macroPrecision = perClassMetrics.reduce((acc, m) => acc + m.precision, 0) / denom;
  const macroRecall = perClassMetrics.reduce((acc, m) => acc + m.recall, 0) / denom;
  const macroF1 = perClassMetrics.reduce((acc, m) => acc + m.f1, 0) / denom;
  const computedAccuracy = totalSupport > 0 ? totalCorrect / totalSupport : 0;

  return { perClassMetrics, macroPrecision, macroRecall, macroF1, computedAccuracy, totalSupport };
}

/**
 * Local 48-feature Random Forest Classifier for built-in baseline + user calibration samples.
 */
export class RandomForestClassifier {
  private trees: TreeNode[] = [];
  private featureImportanceScores: number[] = new Array(V2_FEATURE_COUNT).fill(0);
  public readonly nTrees: number;
  public readonly maxDepth: number;
  public readonly minSamplesSplit: number;
  private readonly seed: number;

  constructor(options?: { nTrees?: number; maxDepth?: number; minSamplesSplit?: number; seed?: number }) {
    this.nTrees = options?.nTrees ?? 25;
    this.maxDepth = options?.maxDepth ?? 8;
    this.minSamplesSplit = options?.minSamplesSplit ?? 2;
    this.seed = options?.seed ?? 42;
  }

  public fit(samples: TrainingSample[]): void {
    const numClasses = MACHINE_CLASSES.length;
    const numFeatures = V2_FEATURE_COUNT;
    const maxFeatures = Math.max(6, Math.floor(Math.sqrt(numFeatures)));
    const rand = createPrng(this.seed);

    const validSamples = samples.filter(
      (s) => Array.isArray(s.featureVector48) && s.featureVector48.length === V2_FEATURE_COUNT,
    );
    const X = validSamples.map((s) => s.featureVector48);
    const y = validSamples.map((s) => MACHINE_CLASSES.indexOf(s.label));
    const n = validSamples.length;

    this.trees = [];
    this.featureImportanceScores = new Array(numFeatures).fill(0);

    if (n === 0) return;

    for (let t = 0; t < this.nTrees; t++) {
      const bootIndices: number[] = new Array(n);
      for (let i = 0; i < n; i++) {
        bootIndices[i] = Math.floor(rand() * n);
      }
      const tree = this.buildTree(X, y, bootIndices, 0, numClasses, numFeatures, maxFeatures, rand);
      this.trees.push(tree);
    }

    const totalImp = this.featureImportanceScores.reduce((a, b) => a + b, 0);
    if (totalImp > 0) {
      this.featureImportanceScores = this.featureImportanceScores.map((v) => v / totalImp);
    }
  }

  private buildTree(
    X: number[][],
    y: number[],
    indices: number[],
    depth: number,
    numClasses: number,
    numFeatures: number,
    maxFeatures: number,
    rand: () => number,
  ): TreeNode {
    const counts = new Array(numClasses).fill(0);
    for (let i = 0; i < indices.length; i++) {
      const clsIdx = y[indices[i]];
      if (clsIdx >= 0 && clsIdx < numClasses) counts[clsIdx]++;
    }

    const total = indices.length;
    const parentGini = giniImpurity(counts, total);

    if (depth >= this.maxDepth || total < this.minSamplesSplit || parentGini <= 1e-9) {
      return { isLeaf: true, classCounts: counts };
    }

    const featurePool = Array.from({ length: numFeatures }, (_, i) => i);
    for (let i = featurePool.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = featurePool[i];
      featurePool[i] = featurePool[j];
      featurePool[j] = tmp;
    }
    const candidateFeatures = featurePool.slice(0, maxFeatures);

    let bestGain = 0;
    let bestFeature = -1;
    let bestThreshold = 0;
    let bestLeftIndices: number[] = [];
    let bestRightIndices: number[] = [];

    for (const fIdx of candidateFeatures) {
      const sorted = [...indices].sort((a, b) => X[a][fIdx] - X[b][fIdx]);
      const leftCounts = new Array(numClasses).fill(0);
      const rightCounts = [...counts];

      for (let i = 0; i < sorted.length - 1; i++) {
        const cls = y[sorted[i]];
        leftCounts[cls]++;
        rightCounts[cls]--;

        const currVal = X[sorted[i]][fIdx];
        const nextVal = X[sorted[i + 1]][fIdx];
        if (Math.abs(nextVal - currVal) <= 1e-12) continue;

        const leftTotal = i + 1;
        const rightTotal = total - leftTotal;
        const leftGini = giniImpurity(leftCounts, leftTotal);
        const rightGini = giniImpurity(rightCounts, rightTotal);
        const weightedGini = (leftTotal / total) * leftGini + (rightTotal / total) * rightGini;
        const gain = parentGini - weightedGini;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = fIdx;
          bestThreshold = (currVal + nextVal) * 0.5;
          bestLeftIndices = sorted.slice(0, leftTotal);
          bestRightIndices = sorted.slice(leftTotal);
        }
      }
    }

    if (bestFeature === -1 || bestLeftIndices.length === 0 || bestRightIndices.length === 0) {
      return { isLeaf: true, classCounts: counts };
    }

    this.featureImportanceScores[bestFeature] += bestGain * total;

    return {
      isLeaf: false,
      featureIndex: bestFeature,
      threshold: bestThreshold,
      classCounts: counts,
      left: this.buildTree(X, y, bestLeftIndices, depth + 1, numClasses, numFeatures, maxFeatures, rand),
      right: this.buildTree(X, y, bestRightIndices, depth + 1, numClasses, numFeatures, maxFeatures, rand),
    };
  }

  private predictTreeCounts(node: TreeNode, x: number[]): number[] {
    let curr = node;
    while (!curr.isLeaf && curr.featureIndex !== undefined && curr.threshold !== undefined) {
      curr = x[curr.featureIndex] <= curr.threshold ? curr.left! : curr.right!;
    }
    return curr.classCounts;
  }

  public predict(featureVector48: number[]): PredictionResult {
    const numClasses = MACHINE_CLASSES.length;
    const avgProbs = new Array(numClasses).fill(0);

    if (this.trees.length === 0) {
      const equal = Number((100 / numClasses).toFixed(2));
      const probabilities: Record<string, number> = {};
      for (const cls of MACHINE_CLASSES) probabilities[cls] = equal;
      return {
        predictedClass: MACHINE_CLASSES[0],
        confidencePct: equal,
        probabilities,
        classesOrder: [...MACHINE_CLASSES],
        modelSource: 'local_rf',
      };
    }

    for (const tree of this.trees) {
      const leafCounts = this.predictTreeCounts(tree, featureVector48);
      const leafTotal = leafCounts.reduce((a, b) => a + b, 0) || 1;
      for (let c = 0; c < numClasses; c++) {
        avgProbs[c] += leafCounts[c] / leafTotal;
      }
    }

    const probabilities: Record<string, number> = {};
    let bestIdx = 0;
    let bestProb = -1;

    for (let c = 0; c < numClasses; c++) {
      const pct = (avgProbs[c] / this.trees.length) * 100;
      probabilities[MACHINE_CLASSES[c]] = Number(pct.toFixed(2));
      if (pct > bestProb) {
        bestProb = pct;
        bestIdx = c;
      }
    }

    return {
      predictedClass: MACHINE_CLASSES[bestIdx],
      confidencePct: Number(bestProb.toFixed(2)),
      probabilities,
      classesOrder: [...MACHINE_CLASSES],
      modelSource: 'local_rf',
    };
  }

  public getFeatureImportances(): Array<{
    featureIndex: number;
    feature: string;
    label: string;
    importance: number;
  }> {
    return FEATURE_48_NAMES.map((feature, idx) => ({
      featureIndex: idx,
      feature,
      label: FEATURE_48_LABELS[idx],
      importance: this.featureImportanceScores[idx] ?? 0,
    })).sort((a, b) => b.importance - a.importance);
  }
}

/**
 * Trains & evaluates the local 48-feature Random Forest model on stratified Train/Test splits.
 */
export function trainAndEvaluateRandomForest(
  samples: TrainingSample[],
  options?: {
    nTrees?: number;
    maxDepth?: number;
    trainRatio?: number;
    seed?: number;
  },
): {
  model: RandomForestClassifier;
  evaluation: ModelEvaluation;
} {
  const nTrees = options?.nTrees ?? 25;
  const maxDepth = options?.maxDepth ?? 8;
  const trainRatio = options?.trainRatio ?? 0.8;
  const seed = options?.seed ?? 2026;
  const rand = createPrng(seed);

  const trainSamples: TrainingSample[] = [];
  const testSamples: TrainingSample[] = [];

  for (const cls of MACHINE_CLASSES) {
    const classItems = samples.filter((s) => s.label === cls);
    const shuffled = [...classItems];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = shuffled[i];
      shuffled[i] = shuffled[j];
      shuffled[j] = tmp;
    }

    const splitIdx = Math.max(1, Math.min(shuffled.length - 1, Math.round(shuffled.length * trainRatio)));
    trainSamples.push(...shuffled.slice(0, splitIdx));
    testSamples.push(...shuffled.slice(splitIdx));
  }

  const evalModel = new RandomForestClassifier({ nTrees, maxDepth, seed });
  evalModel.fit(trainSamples);

  const numClasses = MACHINE_CLASSES.length;
  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
    new Array(numClasses).fill(0),
  );

  for (const item of testSamples) {
    const actualIdx = MACHINE_CLASSES.indexOf(item.label);
    const pred = evalModel.predict(item.featureVector48);
    const predIdx = MACHINE_CLASSES.indexOf(pred.predictedClass as (typeof MACHINE_CLASSES)[number]);
    if (actualIdx >= 0 && predIdx >= 0) {
      confusionMatrix[actualIdx][predIdx]++;
    }
  }

  const metrics = computeMetricsFromConfusionMatrix([...MACHINE_CLASSES], confusionMatrix);

  const prodModel = new RandomForestClassifier({ nTrees, maxDepth, seed: seed + 7 });
  prodModel.fit(samples);

  const customSampleCount = samples.filter((s) => s.source === 'custom').length;

  return {
    model: prodModel,
    evaluation: {
      modelSource: 'local_rf',
      modelTitle:
        customSampleCount > 0
          ? `Model Lokal Kalibrasi 48-Fitur (+${customSampleCount} Sampel)`
          : 'Model Bawaan 48-Fitur (Baseline Referensi)',
      featureCount: V2_FEATURE_COUNT,
      classes: [...MACHINE_CLASSES],
      nTrees,
      maxDepth,
      trainRatio,
      totalSamples: samples.length,
      trainCount: trainSamples.length,
      testCount: testSamples.length,
      customSampleCount,
      accuracy: metrics.computedAccuracy,
      macroPrecision: metrics.macroPrecision,
      macroRecall: metrics.macroRecall,
      macroF1: metrics.macroF1,
      confusionMatrix,
      perClassMetrics: metrics.perClassMetrics,
      featureImportances: prodModel.getFeatureImportances(),
      trainedAt: new Date().toISOString(),
    },
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// External UrbanSound8K V2 (48-Feature) Random Forest JSON Loader & Inference
// ─────────────────────────────────────────────────────────────────────────────

function isValidTreeNode(
  node: unknown,
  expectedClasses: number,
  maxFeatures: number = V2_FEATURE_COUNT,
  depth = 0,
): node is ExternalTreeNode {
  if (!node || typeof node !== 'object' || depth > 200) return false;
  const n = node as Record<string, unknown>;

  if ('p' in n) {
    return (
      Array.isArray(n.p) &&
      n.p.length === expectedClasses &&
      n.p.every((v) => typeof v === 'number' && Number.isFinite(v))
    );
  }

  return (
    typeof n.f === 'number' &&
    Number.isInteger(n.f) &&
    n.f >= 0 &&
    n.f < maxFeatures &&
    typeof n.t === 'number' &&
    Number.isFinite(n.t) &&
    isValidTreeNode(n.l, expectedClasses, maxFeatures, depth + 1) &&
    isValidTreeNode(n.r, expectedClasses, maxFeatures, depth + 1)
  );
}

/**
 * Strictly validates an UrbanSound8K V2 (48-feature) Random Forest JSON model:
 * `{ version, feature_count: 48, classes, test_accuracy, confusion_matrix, train_samples, test_samples, trees }`
 */
export function validateExternalRfModelJson(
  raw: unknown,
): { ok: true; model: ExternalRfModelJson } | { ok: false; error: string } {
  if (!raw || typeof raw !== 'object') {
    return { ok: false, error: 'File JSON harus berupa objek model Random Forest yang valid.' };
  }

  const obj = raw as Record<string, unknown>;

  // Reject legacy 32-feature V1 models cleanly so V2 48-feature extractor never feeds mismatched indices
  if (typeof obj.feature_count === 'number' && obj.feature_count !== V2_FEATURE_COUNT) {
    return {
      ok: false,
      error: `Model memiliki ${obj.feature_count} fitur, sedangkan pipeline aktif membutuhkan ${V2_FEATURE_COUNT} fitur (V2).`,
    };
  }
  const featureCount = typeof obj.feature_count === 'number' ? obj.feature_count : V2_FEATURE_COUNT;

  if (
    !Array.isArray(obj.classes) ||
    obj.classes.length < 2 ||
    !obj.classes.every((c) => typeof c === 'string' && c.trim().length > 0)
  ) {
    return { ok: false, error: 'Properti "classes" harus berupa array nama kelas (minimal 2 kelas).' };
  }
  const classes = obj.classes as string[];
  const numClasses = classes.length;

  if (!Array.isArray(obj.trees) || obj.trees.length === 0) {
    return { ok: false, error: 'Properti "trees" tidak ditemukan atau kosong.' };
  }

  for (let i = 0; i < obj.trees.length; i++) {
    const checkTree =
      i < 15
        ? isValidTreeNode(obj.trees[i], numClasses, featureCount)
        : Boolean(obj.trees[i] && typeof obj.trees[i] === 'object');
    if (!checkTree) {
      return {
        ok: false,
        error: `Struktur pohon #${i + 1} tidak valid. Node harus berbentuk { f, t, l, r } (f dalam 0..${featureCount - 1}) atau leaf { p: number[${numClasses}] }.`,
      };
    }
  }

  if (!Array.isArray(obj.confusion_matrix) || obj.confusion_matrix.length !== numClasses) {
    return {
      ok: false,
      error: `Properti "confusion_matrix" harus berupa matriks ${numClasses}x${numClasses}.`,
    };
  }
  for (const row of obj.confusion_matrix) {
    if (
      !Array.isArray(row) ||
      row.length !== numClasses ||
      !row.every((v) => typeof v === 'number' && Number.isFinite(v))
    ) {
      return {
        ok: false,
        error: `Baris pada "confusion_matrix" tidak sesuai dimensi ${numClasses}x${numClasses}.`,
      };
    }
  }

  const rawAcc = Number(obj.test_accuracy);
  if (!Number.isFinite(rawAcc) || rawAcc < 0 || rawAcc > 100) {
    return { ok: false, error: 'Properti "test_accuracy" harus berupa angka valid.' };
  }
  const normalizedAccuracy = rawAcc > 1 ? rawAcc / 100 : rawAcc;

  const trainSamples = Number(obj.train_samples);
  const testSamples = Number(obj.test_samples);
  if (!Number.isFinite(trainSamples) || trainSamples < 0 || !Number.isFinite(testSamples) || testSamples < 0) {
    return { ok: false, error: 'Properti "train_samples" dan "test_samples" harus berupa angka >= 0.' };
  }

  const model: ExternalRfModelJson = {
    version: typeof obj.version === 'string' ? obj.version : V2_MODEL_VERSION,
    feature_count: featureCount,
    sample_rate: typeof obj.sample_rate === 'number' ? obj.sample_rate : 22050,
    n_fft: typeof obj.n_fft === 'number' ? obj.n_fft : 2048,
    hop_length: typeof obj.hop_length === 'number' ? obj.hop_length : 1024,
    eval_fold:
      typeof obj.eval_fold === 'number' || typeof obj.eval_fold === 'string' ? obj.eval_fold : undefined,
    classes,
    test_accuracy: normalizedAccuracy,
    confusion_matrix: (obj.confusion_matrix as number[][]).map((row) => row.map((v) => Number(v))),
    train_samples: Math.round(trainSamples),
    test_samples: Math.round(testSamples),
    trees: obj.trees as ExternalTreeNode[],
    fold:
      typeof obj.fold === 'number' || typeof obj.fold === 'string'
        ? obj.fold
        : typeof obj.eval_fold === 'number' || typeof obj.eval_fold === 'string'
          ? obj.eval_fold
          : undefined,
    model_name: typeof obj.model_name === 'string' ? obj.model_name : undefined,
    feature_importances:
      Array.isArray(obj.feature_importances) && obj.feature_importances.length === V2_FEATURE_COUNT
        ? obj.feature_importances.map((v) => Number(v) || 0)
        : undefined,
  };

  return { ok: true, model };
}

/**
 * Traverses a single external JSON decision tree node using:
 * `features[node.f] <= node.t ? node.l : node.r` until a leaf `{ p: [...] }` is reached.
 */
function traverseExternalTree(root: ExternalTreeNode, features: number[]): number[] {
  let node: ExternalTreeNode = root;
  let guard = 0;
  while (!('p' in node) && guard < 256) {
    const val = features[node.f] ?? 0;
    node = val <= node.t ? node.l : node.r;
    guard++;
  }
  return 'p' in node ? node.p : [];
}

/**
 * Runs real Random Forest inference across all trees in the loaded 48-feature V2 JSON model,
 * averaging leaf probability vectors `node.p` across all trees.
 */
export function predictWithExternalModel(
  model: ExternalRfModelJson,
  featureVector48: number[],
): PredictionResult {
  const classes = model.classes;
  const numClasses = classes.length;
  const sumProbs = new Array<number>(numClasses).fill(0);
  const nTrees = model.trees.length;

  for (let t = 0; t < nTrees; t++) {
    const leafP = traverseExternalTree(model.trees[t], featureVector48);
    let leafSum = 0;
    for (let c = 0; c < numClasses; c++) {
      leafSum += leafP[c] ?? 0;
    }
    const norm = leafSum > 0 ? leafSum : 1;
    for (let c = 0; c < numClasses; c++) {
      sumProbs[c] += (leafP[c] ?? 0) / norm;
    }
  }

  const probabilities: Record<string, number> = {};
  let bestIdx = 0;
  let bestPct = -1;

  for (let c = 0; c < numClasses; c++) {
    const pct = nTrees > 0 ? (sumProbs[c] / nTrees) * 100 : 100 / numClasses;
    probabilities[classes[c]] = Number(pct.toFixed(2));
    if (pct > bestPct) {
      bestPct = pct;
      bestIdx = c;
    }
  }

  return {
    predictedClass: classes[bestIdx],
    confidencePct: Number(bestPct.toFixed(2)),
    probabilities,
    classesOrder: [...classes],
    modelSource: 'urbansound8k_json',
  };
}

/**
 * Computes feature split frequencies across all 48 features from external JSON trees when
 * `feature_importances` is not explicitly embedded in the JSON file.
 */
function estimateSplitImportancesFromExternalTrees(trees: ExternalTreeNode[]): number[] {
  const counts = new Array<number>(V2_FEATURE_COUNT).fill(0);
  const stack: ExternalTreeNode[] = [...trees];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if ('p' in node) continue;
    if (node.f >= 0 && node.f < V2_FEATURE_COUNT) {
      counts[node.f] += 1;
    }
    stack.push(node.l, node.r);
  }
  const total = counts.reduce((a, b) => a + b, 0);
  return total > 0 ? counts.map((c) => c / total) : counts;
}

/**
 * Builds the `ModelEvaluation` object directly from the loaded V2 UrbanSound8K JSON model.
 */
export function buildEvaluationFromExternalModel(
  stored: StoredExternalModel,
  customSampleCount: number = 0,
): ModelEvaluation {
  const { model, fileName, loadedAt } = stored;
  const metrics = computeMetricsFromConfusionMatrix(model.classes, model.confusion_matrix);

  const rawImportances =
    model.feature_importances && model.feature_importances.length === V2_FEATURE_COUNT
      ? model.feature_importances
      : estimateSplitImportancesFromExternalTrees(model.trees);

  const impSum = rawImportances.reduce((a, b) => a + b, 0) || 1;
  const featureImportances = FEATURE_48_NAMES.map((feature, idx) => ({
    featureIndex: idx,
    feature,
    label: FEATURE_48_LABELS[idx],
    importance: (rawImportances[idx] ?? 0) / impSum,
  })).sort((a, b) => b.importance - a.importance);

  return {
    modelSource: 'urbansound8k_json',
    modelTitle: model.model_name || 'UrbanSound8K V2 (48 Fitur · Fold-10)',
    modelVersion: model.version || stored.version || V2_MODEL_VERSION,
    featureCount: model.feature_count || stored.feature_count || V2_FEATURE_COUNT,
    sourceFileName: fileName,
    classes: [...model.classes],
    nTrees: model.trees.length,
    totalSamples: model.train_samples + model.test_samples,
    trainCount: model.train_samples,
    testCount: model.test_samples,
    customSampleCount,
    accuracy: model.test_accuracy,
    macroPrecision: metrics.macroPrecision,
    macroRecall: metrics.macroRecall,
    macroF1: metrics.macroF1,
    confusionMatrix: model.confusion_matrix,
    perClassMetrics: metrics.perClassMetrics,
    featureImportances,
    trainedAt: loadedAt,
  };
}
