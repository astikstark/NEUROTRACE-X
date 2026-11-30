import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  Cpu,
  Download,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { DashboardSummaryResponse } from '../types/api';

export const DashboardPage: React.FC = () => {
  const { subjectCode } = useSubject();
  const [data, setData] = useState<DashboardSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filterBySubject, setFilterBySubject] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getDashboardSummary(filterBySubject ? subjectCode : undefined);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch dashboard summary.');
    } finally {
      setLoading(false);
    }
  }, [filterBySubject, subjectCode]);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white">Assessment Dashboard</h1>
          <p className="text-sm text-slate-400 mt-1">
            Live platform telemetry, personal baselines, and longitudinal screening indicators
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setFilterBySubject((prev) => !prev)}
            className={`px-3.5 py-2 rounded-xl text-xs font-medium border transition cursor-pointer ${
              filterBySubject
                ? 'bg-cyan-500/20 border-cyan-400/40 text-cyan-200'
                : 'bg-slate-900 border-slate-700 text-slate-300 hover:bg-slate-800'
            }`}
          >
            {filterBySubject ? `Showing: ${subjectCode}` : 'Showing: All Participants'}
          </button>
          <button
            type="button"
            onClick={load}
            disabled={loading}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      <DisclaimerBanner compact />

      {data?.model_alerts && data.model_alerts.length > 0 && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/35 p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <div className="text-sm font-semibold text-amber-200">
                ML Lifecycle Monitoring Alert ({data.model_alerts.length} workflow{data.model_alerts.length > 1 ? 's' : ''})
              </div>
              <div className="text-xs text-amber-100/80 mt-0.5 space-y-0.5">
                {data.model_alerts.map((a) => (
                  <div key={a.workflow_name}>
                    <span className="font-mono font-semibold">{a.workflow_name}</span>: {a.alert_message}
                  </div>
                ))}
              </div>
            </div>
          </div>
          <Link
            to="/models"
            className="px-3 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-xs font-medium text-amber-100 shrink-0"
          >
            Inspect Model Lifecycle
          </Link>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && !data ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="glass-card rounded-2xl p-5 h-28 animate-pulse bg-slate-900/60" />
          ))}
        </div>
      ) : data ? (
        <>
          {/* KPI Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="glass-card rounded-2xl p-5">
              <div className="text-xs text-slate-400">Stored Assessments</div>
              <div className="text-3xl font-bold font-display text-white mt-1">
                {data.total_assessments}
              </div>
              <div className="text-[11px] text-slate-400 mt-2">
                Voice {data.assessments_by_type.voice || 0} • Draw {data.assessments_by_type.handwriting || 0} • Gait{' '}
                {data.assessments_by_type.gait || 0}
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <div className="text-xs text-slate-400">Mean Signal Quality</div>
              <div className="text-3xl font-bold font-display text-cyan-300 mt-1">
                {data.average_quality_score !== null ? `${data.average_quality_score.toFixed(1)}%` : '—'}
              </div>
              <div className="text-[11px] text-slate-400 mt-2">
                Automated SNR, frame rate &amp; completeness score
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <div className="text-xs text-slate-400">Loaded ML Models</div>
              <div className="text-3xl font-bold font-display text-blue-300 mt-1">
                {data.active_models_count}
              </div>
              <div className="text-[11px] text-slate-400 mt-2">
                Voice: {data.modalities_ready.voice ? 'Ready' : 'Off'} • Spiral:{' '}
                {data.modalities_ready.handwriting ? 'Ready' : 'Off'}
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <div className="text-xs text-slate-400 flex items-center justify-between gap-2">
                <span>Multimodal Fusion</span>
                <Cpu className="w-4 h-4 text-purple-400 shrink-0" />
              </div>
              <div
                className={`text-base font-bold font-display mt-1.5 leading-snug ${
                  data.fusion_ready ? 'text-emerald-300' : 'text-amber-300'
                }`}
              >
                {data.fusion_ready ? 'Validated & Active' : 'Withheld (Unmatched Cohorts)'}
              </div>
              <div className="text-[11px] text-slate-400 mt-1.5 line-clamp-2">
                {data.fusion_readiness_note}
              </div>
            </div>
          </div>

          {/* Charts & Personal Baselines */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 glass-card rounded-2xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold text-white flex items-center gap-2">
                    <Activity className="w-4 h-4 text-cyan-400" />
                    <span>Longitudinal Signal Quality &amp; Model Score Trends</span>
                  </h2>
                  <p className="text-xs text-slate-400">
                    Measured variance over sessions (not clinical disease progression)
                  </p>
                </div>
                <Link
                  to="/history"
                  className="text-xs text-cyan-300 hover:text-cyan-200 inline-flex items-center gap-1"
                >
                  <span>Full History</span>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </Link>
              </div>

              {data.longitudinal_series.length === 0 ? (
                <div className="h-60 flex flex-col items-center justify-center text-center border border-dashed border-slate-800 rounded-xl p-6">
                  <p className="text-sm text-slate-300 font-medium">No longitudinal assessments yet</p>
                  <p className="text-xs text-slate-500 mt-1">
                    Run a Voice, Handwriting, or Gait assessment to establish your personal baseline.
                  </p>
                  <div className="mt-4 flex gap-2">
                    <Link
                      to="/voice"
                      className="px-3 py-1.5 rounded-lg bg-cyan-500/20 text-cyan-200 text-xs border border-cyan-500/30"
                    >
                      Test Voice
                    </Link>
                    <Link
                      to="/handwriting"
                      className="px-3 py-1.5 rounded-lg bg-blue-500/20 text-blue-200 text-xs border border-blue-500/30"
                    >
                      Draw Spiral
                    </Link>
                  </div>
                </div>
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={data.longitudinal_series.map((pt, idx) => ({
                        idx: `#${idx + 1} (${pt.modality})`,
                        quality: pt.quality_score,
                        modelScorePct:
                          pt.model_output_score !== null ? Math.round(pt.model_output_score * 1000) / 10 : null,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="idx" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#38bdf8',
                          borderRadius: '0.5rem',
                          fontSize: '12px',
                        }}
                      />
                      <Line
                        type="monotone"
                        dataKey="quality"
                        name="Signal Quality (%)"
                        stroke="#06b6d4"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="modelScorePct"
                        name="Model Pattern Score (%)"
                        stroke="#8b5cf6"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            {/* Personal Baselines */}
            <div className="glass-card rounded-2xl p-5 space-y-4">
              <div className="flex items-center gap-2 text-base font-semibold text-white">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                <span>Personal Movement Baselines</span>
              </div>
              <div className="space-y-3">
                {(['voice', 'handwriting', 'gait'] as const).map((mod) => {
                  const info = data.baseline_summary[mod] || {};
                  const established = Boolean(info.established);
                  return (
                    <div key={mod} className="glass-card-subtle rounded-xl p-3.5 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                          {mod}
                        </span>
                        <span className="text-[11px] text-slate-400 whitespace-nowrap shrink-0">
                          {Number(info.sessions || 0)}{' '}
                          {Number(info.sessions || 0) === 1 ? 'session' : 'sessions'}
                        </span>
                      </div>
                      {established ? (
                        <>
                          <div className="text-xs text-slate-300">
                            Biomarker:{' '}
                            <span className="font-mono text-slate-100">
                              {String(info.biomarker || '')}
                            </span>
                          </div>
                          <div className="text-xs text-slate-400 flex justify-between">
                            <span>Baseline: {Number(info.baseline_value || 0).toFixed(3)}</span>
                            <span>
                              Delta:{' '}
                              <span className="font-mono text-blue-300">
                                {Number(info.baseline_delta || 0) >= 0 ? '+' : ''}
                                {Number(info.baseline_delta || 0).toFixed(3)}
                              </span>
                            </span>
                          </div>
                        </>
                      ) : (
                        <div className="text-xs text-slate-500">
                          No baseline recorded yet for this participant.
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Recent Assessments */}
          <div className="glass-card rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-white">Recent Assessments</h2>
              <Link to="/history" className="text-xs text-cyan-300 hover:underline">
                Manage &amp; Filter All
              </Link>
            </div>
            {data.recent_assessments.length === 0 ? (
              <div className="text-sm text-slate-400 py-6 text-center">
                No assessments recorded yet. Choose a modality from the left sidebar to begin.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2.5 pr-4">Date</th>
                      <th className="py-2.5 pr-4">Participant</th>
                      <th className="py-2.5 pr-4">Type</th>
                      <th className="py-2.5 pr-4">Quality</th>
                      <th className="py-2.5 pr-4">Model Score</th>
                      <th className="py-2.5 pr-4">Report</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {data.recent_assessments.map((a) => (
                      <tr key={a.id} className="hover:bg-slate-900/40">
                        <td className="py-2.5 pr-4 text-slate-300">
                          {new Date(a.created_at).toLocaleString()}
                        </td>
                        <td className="py-2.5 pr-4 font-mono text-cyan-200">{a.subject_code}</td>
                        <td className="py-2.5 pr-4 uppercase text-slate-200">{a.assessment_type}</td>
                        <td className="py-2.5 pr-4 text-slate-300">
                          {a.overall_quality_score !== null ? `${a.overall_quality_score.toFixed(1)}/100` : '—'}
                        </td>
                        <td className="py-2.5 pr-4 font-mono text-blue-300">
                          {a.primary_score !== null
                            ? `${(a.primary_score * 100).toFixed(1)}%`
                            : a.assessment_type === 'multimodal'
                            ? 'Independent Only'
                            : 'Features Only'}
                        </td>
                        <td className="py-2.5 pr-4">
                          <button
                            type="button"
                            onClick={() =>
                              api.downloadViaBlob(
                                api.getReportPdfUrl(a.id),
                                `neurotrace-x-report-${a.id.slice(0, 8)}.pdf`
                              )
                            }
                            className="inline-flex items-center gap-1 text-cyan-300 hover:text-cyan-200 cursor-pointer"
                          >
                            <Download className="w-3.5 h-3.5" />
                            <span>PDF</span>
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      ) : null}
    </div>
  );
};
