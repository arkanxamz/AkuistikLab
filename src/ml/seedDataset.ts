import { MACHINE_CLASSES, type TrainingSample } from '../types/acoustic';
import { analyzeSignalDSP } from '../dsp/fft';
import { synthesizeMachineSignal } from '../dsp/synthesizer';

let cachedBaseline: TrainingSample[] | null = null;

/**
 * Generates a deterministic baseline training dataset (20 samples per class = 100 samples)
 * by running genuinely synthesized UrbanSound8K-profiled acoustic waveforms through the
 * exact same 48-feature V2 DSP pipeline (22,050 Hz mono, N_FFT=2048, HOP=1024, active frame gate).
 */
export function getBaselineDataset(): TrainingSample[] {
  if (cachedBaseline) return cachedBaseline;

  const samples: TrainingSample[] = [];
  const samplesPerClass = 20;
  const sampleRate = 22050;
  const durationSec = 0.65;

  MACHINE_CLASSES.forEach((cls, classIdx) => {
    for (let i = 0; i < samplesPerClass; i++) {
      const seed = 3100 + classIdx * 1000 + i * 37;
      const synth = synthesizeMachineSignal(cls, { sampleRate, durationSec, seed });
      const dsp = analyzeSignalDSP(synth.samples, sampleRate);

      samples.push({
        id: `BASE-${cls.slice(0, 3).toUpperCase()}-${String(i + 1).padStart(2, '0')}`,
        label: cls,
        featureVector48: dsp.featureVector48,
        rolloff85Mean: dsp.features.rolloff85Mean,
        source: 'baseline',
        sourceName: `urbansound8k_ref_${cls}_${String(i + 1).padStart(2, '0')}.wav`,
      });
    }
  });

  cachedBaseline = samples;
  return samples;
}
