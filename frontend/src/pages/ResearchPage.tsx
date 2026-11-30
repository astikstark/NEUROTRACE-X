import React, { useEffect, useState } from 'react';
import { BookOpen, Cpu, Database, ShieldAlert } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { api } from '../services/api';
import type { ModelsStatusResponse } from '../types/api';

const DATASETS = [
  {
    name: "UCI Parkinson's Dataset (ID 174)",
    modality: 'Voice (Tabular Acoustic)',
    license: 'CC BY 4.0',
    subjects: '31-32 participants (195 sustained vowel phonations)',
    limitations: 'Small subject count; pre-extracted features only (never raw audio).',
  },
  {
    name: "UCI Parkinson's Classification (ID 470)",
    modality: 'Voice (754 Acoustic/Wavelet Features)',
    license: 'CC BY 4.0',
    subjects: '252 participants (756 samples, 3 reps each)',
    limitations: 'Pre-extracted tabular vectors; class imbalance (188 PD vs 64 HC).',
  },
  {
    name: 'Figshare Voice Samples (23849127)',
    modality: 'Voice (Raw .wav Audio)',
    license: 'CC BY 4.0',
    subjects: '81 raw vowel /a/ WAV recordings (40 PD, 41 HC)',
    limitations: 'Telephone/controlled capture; modest cohort size for deep audio generalization.',
  },
  {
    name: 'UCI Spiral Drawings (ID 395)',
    modality: 'Handwriting (Digitized Tablet)',
    license: 'CC BY 4.0',
    subjects: '77 participants (62 PD, 15 HC)',
    limitations: 'Imbalanced HC cohort; clinical tablet hardware differs from consumer touchscreens.',
  },
  {
    name: 'PhysioNet Gait in PD (gaitpdb v1.0.0)',
    modality: 'Gait (16-Sensor VGRF Insole Force)',
    license: 'ODC-By v1.0',
    subjects: '166 participants (93 PD, 73 HC; 306 walks)',
    limitations: 'Plantar force sensor signals, NOT 2D video camera pose keypoints.',
  },
];

export const ResearchPage: React.FC = () => {
  const [statusData, setStatusData] = useState<ModelsStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelsStatus()
      .then(setStatusData)
      .catch((err) => setError(err instanceof Error ? err.message : 'Unable to fetch models status.'));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <BookOpen className="w-7 h-7 text-blue-400" />
          <span>Research Methodology &amp; Model Cards</span>
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Transparent evaluation metrics, participant-grouped splitting, calibration status, and dataset provenance
        </p>
      </div>

      <DisclaimerBanner compact />

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Registered Models */}
      <div className="glass-card rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2 text-base font-semibold text-white">
          <Cpu className="w-5 h-5 text-cyan-400" />
          <span>Trained ML Artifacts &amp; Held-Out Test Performance</span>
        </div>

        {statusData && statusData.models.length > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {statusData.models.map((m) => (
              <div key={`${m.workflow_name}-${m.model_version}`} className="glass-card-subtle rounded-xl p-4 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-mono text-cyan-300 uppercase">
                      {m.workflow_name} • {m.model_version}
                    </div>
                    <div className="text-base font-semibold text-white">{m.model_name}</div>
                    <div className="text-[11px] text-slate-400">
                      {m.dataset_source} ({m.dataset_version || 'v1.0'})
                    </div>
                  </div>
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[11px] border ${
                      m.is_calibrated
                        ? 'bg-emerald-500/15 border-emerald-400/30 text-emerald-300'
                        : 'bg-amber-500/15 border-amber-400/30 text-amber-300'
                    }`}
                  >
                    {m.is_calibrated ? 'Calibrated' : 'Uncalibrated'}
                  </span>
                </div>

                <div className="grid grid-cols-4 gap-2 text-xs">
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">Accuracy</div>
                    <div className="font-mono text-slate-100">{m.metrics.accuracy ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">F1</div>
                    <div className="font-mono text-slate-100">{m.metrics.f1_score ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">ROC-AUC</div>
                    <div className="font-mono text-cyan-300">{m.metrics.roc_auc ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">PR-AUC</div>
                    <div className="font-mono text-blue-300">{m.metrics.pr_auc ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">Sens.</div>
                    <div className="font-mono text-slate-200">{m.metrics.sensitivity ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">Spec.</div>
                    <div className="font-mono text-slate-200">{m.metrics.specificity ?? '—'}</div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">Brier</div>
                    <div className="font-mono text-slate-200">
                      {m.metrics.calibration?.brier_score ?? '—'}
                    </div>
                  </div>
                  <div className="bg-slate-950/70 rounded-lg p-2">
                    <div className="text-slate-500 text-[10px]">Features</div>
                    <div className="font-mono text-slate-200">{m.feature_count}</div>
                  </div>
                </div>

                {m.notes && <p className="text-[11px] text-slate-400 leading-relaxed">{m.notes}</p>}
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-400">
            No trained model artifacts registered yet. Execute <code>scripts/train_all.py</code> to train.
          </div>
        )}
      </div>

      {/* Dataset Provenance */}
      <div className="glass-card rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2 text-base font-semibold text-white">
          <Database className="w-5 h-5 text-purple-400" />
          <span>Public Research Dataset Provenance</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Dataset</th>
                <th className="py-2 pr-4">Modality</th>
                <th className="py-2 pr-4">License</th>
                <th className="py-2 pr-4">Cohort</th>
                <th className="py-2 pr-4">Key Limitations</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {DATASETS.map((d) => (
                <tr key={d.name}>
                  <td className="py-2.5 pr-4 font-semibold text-slate-200">{d.name}</td>
                  <td className="py-2.5 pr-4 text-cyan-300">{d.modality}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">{d.license}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{d.subjects}</td>
                  <td className="py-2.5 pr-4 text-slate-400">{d.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Fusion Policy */}
      {statusData && (
        <div className="glass-card rounded-2xl p-5 flex items-start gap-3 text-xs text-slate-300">
          <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-white mb-1">Multimodal Fusion &amp; Leakage Prevention Policy</div>
            <p className="text-slate-400 leading-relaxed">{statusData.fusion_policy}</p>
          </div>
        </div>
      )}
    </div>
  );
};
