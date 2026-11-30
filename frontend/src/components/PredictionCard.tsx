import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import { AlertTriangle, CheckCircle2, Info, Sparkles } from 'lucide-react';
import type { ModalityPredictionBlock } from '../types/api';

interface PredictionCardProps {
  prediction: ModalityPredictionBlock;
  assessmentId?: string;
  onDownloadPdf?: (id: string) => void;
}

export const PredictionCard: React.FC<PredictionCardProps> = ({
  prediction,
  assessmentId,
  onDownloadPdf,
}) => {
  const isTrained = prediction.model_status === 'trained_and_loaded' && prediction.raw_score !== null;
  const scorePct = prediction.raw_score !== null ? Math.round(prediction.raw_score * 1000) / 10 : null;

  const qualityBadgeColor =
    prediction.quality_status === 'good'
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : prediction.quality_status === 'fair'
      ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
      : 'bg-rose-500/15 text-rose-300 border-rose-500/30';

  return (
    <div className="glass-card rounded-2xl p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
        <div>
          <span className="text-xs uppercase tracking-widest text-cyan-400 font-semibold">
            Statistical Screening Output
          </span>
          <h3 className="text-lg font-semibold text-white mt-0.5 capitalize">
            {prediction.modality} Module — {prediction.workflow_type.replace(/_/g, ' ')}
          </h3>
        </div>
        <div className="flex items-center gap-2">
          <span className={`px-3 py-1 rounded-full border text-xs font-medium ${qualityBadgeColor}`}>
            Signal Quality: {prediction.quality_score.toFixed(1)}/100 ({prediction.quality_status})
          </span>
          {assessmentId && onDownloadPdf && (
            <button
              type="button"
              onClick={() => onDownloadPdf(assessmentId)}
              className="px-3 py-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/30 text-cyan-200 text-xs font-medium transition cursor-pointer"
            >
              Download PDF
            </button>
          )}
        </div>
      </div>

      {isTrained && scorePct !== null ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="glass-card-subtle rounded-xl p-4">
            <div className="text-xs text-slate-400">Pattern Indicator Score</div>
            <div className="text-3xl font-bold font-display text-cyan-300 mt-1">
              {scorePct.toFixed(1)}%
            </div>
            <div className="mt-2 h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  scorePct >= 50 ? 'bg-gradient-to-r from-amber-400 to-rose-500' : 'bg-gradient-to-r from-cyan-400 to-blue-500'
                }`}
                style={{ width: `${Math.min(100, Math.max(2, scorePct))}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 mt-2">
              {prediction.is_calibrated
                ? `Calibrated Prob: ${(prediction.calibrated_probability! * 100).toFixed(1)}%`
                : 'Unadjusted model score (not clinically calibrated)'}
            </div>
          </div>

          <div className="glass-card-subtle rounded-xl p-4">
            <div className="text-xs text-slate-400">Statistical Pattern Group</div>
            <div className="mt-1.5 flex items-center gap-2">
              {prediction.classification_label === 'elevated_parkinsonian_pattern' ? (
                <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0" />
              ) : (
                <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
              )}
              <span className="text-sm font-semibold text-slate-100">
                {prediction.classification_label?.replace(/_/g, ' ')}
              </span>
            </div>
            <p className="text-[11px] text-slate-400 mt-2">
              Threshold 0.50 relative to cohort distribution. Requires clinical review.
            </p>
          </div>

          <div className="glass-card-subtle rounded-xl p-4">
            <div className="text-xs text-slate-400">Active ML Artifact</div>
            <div className="text-sm font-semibold text-blue-300 mt-1">{prediction.model_used}</div>
            <div className="text-xs font-mono text-slate-400 mt-1">{prediction.model_version}</div>
            <div className="text-[11px] text-emerald-300/90 mt-1.5">Artifact loaded & verified</div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-blue-500/30 bg-blue-950/25 p-4 flex items-start gap-3">
          <Info className="w-5 h-5 text-blue-400 shrink-0 mt-0.5" />
          <div className="text-xs sm:text-sm text-slate-300 space-y-1">
            <div className="font-semibold text-blue-300">
              Feature Extraction Complete — Supervised Classification Unavailable
            </div>
            <p className="text-slate-400 leading-relaxed">
              Biomechanical signal features were extracted accurately, and no compatible supervised classifier
              prediction is shown for this workflow to preserve scientific validity.
            </p>
          </div>
        </div>
      )}

      {prediction.shap_explanations.length > 0 && (
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Sparkles className="w-4 h-4 text-purple-400" />
            <span>SHAP Feature Attribution (Local Instance Explanation)</span>
          </div>
          <div className="h-56 w-full glass-card-subtle rounded-xl p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={prediction.shap_explanations.map((item) => ({
                  name: item.feature,
                  shap: item.shap_value,
                  measured: item.value,
                }))}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
              >
                <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis
                  dataKey="name"
                  type="category"
                  width={150}
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#38bdf8',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                />
                <ReferenceLine x={0} stroke="#475569" />
                <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                  {prediction.shap_explanations.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={entry.shap_value >= 0 ? '#f43f5e' : '#06b6d4'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {prediction.warnings.length > 0 && (
        <div className="space-y-1.5">
          {prediction.warnings.map((w, i) => (
            <div
              key={i}
              className="text-xs text-amber-200/85 bg-amber-950/20 border border-amber-500/20 rounded-lg px-3 py-2 flex items-start gap-2"
            >
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
