import React, { useCallback, useEffect, useState } from 'react';
import { AlertCircle, Cpu, Info, Layers, ShieldAlert } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { PredictionCard } from '../components/PredictionCard';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { AssessmentSummaryItem, FusionAnalyzeResponse } from '../types/api';

export const FusionPage: React.FC = () => {
  const { subjectCode } = useSubject();
  const [voiceList, setVoiceList] = useState<AssessmentSummaryItem[]>([]);
  const [hwList, setHwList] = useState<AssessmentSummaryItem[]>([]);
  const [gaitList, setGaitList] = useState<AssessmentSummaryItem[]>([]);

  const [voiceId, setVoiceId] = useState('');
  const [hwId, setHwId] = useState('');
  const [gaitId, setGaitId] = useState('');
  const [notes, setNotes] = useState('');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<FusionAnalyzeResponse | null>(null);

  const loadCandidates = useCallback(async () => {
    try {
      const res = await api.listAssessments({ limit: 80 });
      const voices = res.items.filter((a) => a.assessment_type === 'voice');
      const hws = res.items.filter((a) => a.assessment_type === 'handwriting');
      const gaits = res.items.filter((a) => a.assessment_type === 'gait');
      setVoiceList(voices);
      setHwList(hws);
      setGaitList(gaits);
      if (voices[0] && !voiceId) setVoiceId(voices[0].id);
      if (hws[0] && !hwId) setHwId(hws[0].id);
      if (gaits[0] && !gaitId) setGaitId(gaits[0].id);
    } catch {
      // handled cleanly on submit
    }
  }, [voiceId, hwId, gaitId]);

  useEffect(() => {
    loadCandidates();
  }, [loadCandidates]);

  const handleRunFusion = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!voiceId && !hwId && !gaitId) {
      setError('Select at least one Voice, Handwriting, or Gait assessment to evaluate.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzeFusion({
        subject_code: subjectCode,
        voice_assessment_id: voiceId || undefined,
        handwriting_assessment_id: hwId || undefined,
        gait_assessment_id: gaitId || undefined,
        notes: notes || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Multimodal review failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <Cpu className="w-7 h-7 text-emerald-400" />
          <span>Multimodal Fusion Engine</span>
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Late-fusion &amp; reliability-aware multimodal coordinator with strict cohort-matching verification
        </p>
      </div>

      <DisclaimerBanner compact />

      <form onSubmit={handleRunFusion} className="glass-card rounded-2xl p-6 space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <label className="glass-card-subtle rounded-xl p-4 space-y-2 text-xs">
            <span className="font-semibold text-cyan-300 block">Module A — Voice Assessment</span>
            <select
              value={voiceId}
              onChange={(e) => setVoiceId(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-2 text-xs text-slate-200"
            >
              <option value="">-- Exclude / Missing --</option>
              {voiceList.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.subject_code} | {new Date(v.created_at).toLocaleString()} (Q:{' '}
                  {v.overall_quality_score?.toFixed(0)})
                </option>
              ))}
            </select>
          </label>

          <label className="glass-card-subtle rounded-xl p-4 space-y-2 text-xs">
            <span className="font-semibold text-blue-300 block">Module B — Handwriting Assessment</span>
            <select
              value={hwId}
              onChange={(e) => setHwId(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-2 text-xs text-slate-200"
            >
              <option value="">-- Exclude / Missing --</option>
              {hwList.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.subject_code} | {new Date(h.created_at).toLocaleString()} (Q:{' '}
                  {h.overall_quality_score?.toFixed(0)})
                </option>
              ))}
            </select>
          </label>

          <label className="glass-card-subtle rounded-xl p-4 space-y-2 text-xs">
            <span className="font-semibold text-purple-300 block">Module C — Gait Assessment</span>
            <select
              value={gaitId}
              onChange={(e) => setGaitId(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-2 text-xs text-slate-200"
            >
              <option value="">-- Exclude / Missing --</option>
              {gaitList.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.subject_code} | {new Date(g.created_at).toLocaleString()} (Q:{' '}
                  {g.overall_quality_score?.toFixed(0)})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional multimodal review notes..."
            className="flex-1 px-3.5 py-2.5 rounded-xl bg-slate-900/90 border border-slate-700/80 text-xs text-slate-200"
          />
          <button
            type="submit"
            disabled={loading}
            className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-600 hover:from-emerald-400 hover:to-cyan-500 disabled:opacity-45 text-white font-semibold text-sm transition cursor-pointer"
          >
            {loading ? 'Evaluating Multimodal Session...' : 'Evaluate Multimodal Evidence'}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <div className="glass-card rounded-2xl p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Layers className="w-5 h-5 text-cyan-400" />
                <h2 className="text-lg font-semibold text-white">Fusion Engine Status</h2>
              </div>
              <span
                className={`px-3 py-1 rounded-full text-xs font-semibold border ${
                  result.fusion_status === 'available'
                    ? 'bg-emerald-500/20 border-emerald-400/40 text-emerald-300'
                    : 'bg-amber-500/20 border-amber-400/40 text-amber-300'
                }`}
              >
                {result.fusion_status === 'available'
                  ? 'VALIDATED FUSION ACTIVE'
                  : 'FUSION UNAVAILABLE — NO FABRICATED SCORE'}
              </span>
            </div>

            {result.fusion_status === 'available' && result.combined_score !== null ? (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="glass-card-subtle rounded-xl p-4">
                  <div className="text-xs text-slate-400">Combined Late-Fusion Score</div>
                  <div className="text-3xl font-bold text-emerald-300 mt-1">
                    {(result.combined_score * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="glass-card-subtle rounded-xl p-4">
                  <div className="text-xs text-slate-400">Reliability Index</div>
                  <div className="text-3xl font-bold text-cyan-300 mt-1">
                    {result.reliability_index !== null ? `${(result.reliability_index * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div className="glass-card-subtle rounded-xl p-4">
                  <div className="text-xs text-slate-400">Strategy</div>
                  <div className="text-sm font-mono text-slate-200 mt-2">{result.fusion_strategy}</div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-amber-500/35 bg-amber-950/25 p-4 space-y-2 text-xs sm:text-sm">
                <div className="flex items-center gap-2 font-semibold text-amber-300">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  <span>{result.unavailable_reason}</span>
                </div>
                <div className="flex items-start gap-2 text-slate-300">
                  <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
                  <span>{result.missing_data_explanation}</span>
                </div>
              </div>
            )}

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() =>
                  api.downloadViaBlob(
                    api.getReportPdfUrl(result.assessment_id),
                    `neurotrace-x-report-${result.assessment_id.slice(0, 8)}.pdf`
                  )
                }
                className="px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/30 text-cyan-200 text-xs font-semibold cursor-pointer"
              >
                Download Multimodal PDF Report
              </button>
            </div>
          </div>

          <div className="space-y-4">
            <h3 className="text-base font-semibold text-white">
              Independent Modality Outputs ({result.modalities_evaluated.join(', ')})
            </h3>
            {Object.entries(result.independent_outputs).map(([mod, blk]) => (
              <PredictionCard key={mod} prediction={blk} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
