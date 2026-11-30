import React, { useCallback, useEffect, useState } from 'react';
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
  AlertCircle,
  Download,
  FileJson,
  Filter,
  History,
  Trash2,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { api } from '../services/api';
import type {
  AssessmentDetailResponse,
  AssessmentSummaryItem,
  LongitudinalPoint,
} from '../types/api';

export const HistoryPage: React.FC = () => {
  const [items, setItems] = useState<AssessmentSummaryItem[]>([]);
  const [trends, setTrends] = useState<LongitudinalPoint[]>([]);
  const [selectedDetail, setSelectedDetail] = useState<AssessmentDetailResponse | null>(null);

  const [subjectFilter, setSubjectFilter] = useState('');
  const [typeFilter, setTypeFilter] = useState('');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [listRes, trendRes] = await Promise.all([
        api.listAssessments({
          subject_code: subjectFilter || undefined,
          assessment_type: typeFilter || undefined,
          date_from: dateFrom ? `${dateFrom}T00:00:00` : undefined,
          date_to: dateTo ? `${dateTo}T23:59:59` : undefined,
          limit: 100,
        }),
        api.getTrends(subjectFilter || undefined),
      ]);
      setItems(listRes.items);
      setTrends(trendRes.series);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load assessment history.');
    } finally {
      setLoading(false);
    }
  }, [subjectFilter, typeFilter, dateFrom, dateTo]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await api.deleteAssessment(id);
      setStatusMsg(`Assessment ${id.slice(0, 8)} deleted permanently.`);
      if (selectedDetail?.id === id) setSelectedDetail(null);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const handleInspect = async (id: string) => {
    try {
      const detail = await api.getAssessmentDetail(id);
      setSelectedDetail(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load assessment details.');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <History className="w-7 h-7 text-cyan-400" />
          <span>Assessment History &amp; Longitudinal Monitoring</span>
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Compare physical signal baselines, data quality, model outputs, and export PDF/JSON records
        </p>
      </div>

      <DisclaimerBanner
        compact
        text="Longitudinal charts distinguish measured physical signal variation from model output shifts. Neither represents clinically verified disease progression."
      />

      {/* Filters */}
      <div className="glass-card rounded-2xl p-4 flex flex-wrap items-end gap-3">
        <label className="text-xs space-y-1">
          <span className="text-slate-400 block">Participant Code</span>
          <input
            type="text"
            value={subjectFilter}
            onChange={(e) => setSubjectFilter(e.target.value)}
            placeholder="All participants"
            className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-cyan-200"
          />
        </label>

        <label className="text-xs space-y-1">
          <span className="text-slate-400 block">Modality</span>
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
          >
            <option value="">All types</option>
            <option value="voice">Voice</option>
            <option value="handwriting">Handwriting</option>
            <option value="gait">Gait</option>
            <option value="multimodal">Multimodal</option>
          </select>
        </label>

        <label className="text-xs space-y-1">
          <span className="text-slate-400 block">From Date</span>
          <input
            type="date"
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
          />
        </label>

        <label className="text-xs space-y-1">
          <span className="text-slate-400 block">To Date</span>
          <input
            type="date"
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
          />
        </label>

        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/30 text-cyan-200 text-xs font-medium cursor-pointer"
        >
          <Filter className="w-3.5 h-3.5" />
          <span>Apply Filters</span>
        </button>
      </div>

      {statusMsg && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/25 px-4 py-2.5 text-xs text-emerald-200">
          {statusMsg}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Longitudinal Biomarker Chart */}
      {trends.length > 0 && (
        <div className="glass-card rounded-2xl p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">
            Longitudinal Signal Quality &amp; Baseline Score Comparison
          </h2>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={trends.map((t, i) => ({
                  session: `#${i + 1} ${t.modality}`,
                  quality: t.quality_score,
                  modelPct: t.model_output_score !== null ? Math.round(t.model_output_score * 1000) / 10 : null,
                }))}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="session" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#38bdf8',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                />
                <Line type="monotone" dataKey="quality" name="Quality Score" stroke="#22d3ee" strokeWidth={2} />
                <Line
                  type="monotone"
                  dataKey="modelPct"
                  name="Model Score (%)"
                  stroke="#a855f7"
                  strokeWidth={2}
                  connectNulls
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Table */}
      <div className="glass-card rounded-2xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-white">
            Stored Assessments ({items.length})
          </h2>
        </div>

        {loading ? (
          <div className="py-8 text-center text-xs text-slate-400">Loading history...</div>
        ) : items.length === 0 ? (
          <div className="py-10 text-center text-sm text-slate-400 border border-dashed border-slate-800 rounded-xl">
            No matching assessments found.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2.5 pr-2 hidden xl:table-cell">ID</th>
                  <th className="py-2.5 pr-2">Date</th>
                  <th className="py-2.5 pr-2">Participant</th>
                  <th className="py-2.5 pr-2">Type</th>
                  <th className="py-2.5 pr-2">Quality</th>
                  <th className="py-2.5 pr-2">Model Output</th>
                  <th className="py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {items.map((a) => (
                  <tr key={a.id} className="hover:bg-slate-900/40">
                    <td className="py-2.5 pr-2 font-mono text-slate-400 hidden xl:table-cell">
                      {a.id.slice(0, 8)}
                    </td>
                    <td className="py-2.5 pr-2 text-slate-300 whitespace-nowrap">
                      {new Date(a.created_at).toLocaleDateString()}
                    </td>
                    <td className="py-2.5 pr-2 font-mono text-cyan-200 max-w-[130px] truncate">
                      {a.subject_code}
                    </td>
                    <td className="py-2.5 pr-2 uppercase font-medium text-slate-200">
                      {a.assessment_type}
                    </td>
                    <td className="py-2.5 pr-2 text-slate-300 whitespace-nowrap">
                      {a.overall_quality_score !== null ? `${a.overall_quality_score.toFixed(1)}/100` : '—'}
                    </td>
                    <td className="py-2.5 pr-2 font-mono text-blue-300 whitespace-nowrap">
                      {a.primary_score !== null
                        ? `${(a.primary_score * 100).toFixed(1)}%`
                        : a.assessment_type === 'multimodal'
                        ? 'Independent Only'
                        : 'Features Only'}
                    </td>
                    <td className="py-2.5 text-right">
                      <div className="inline-flex items-center justify-end gap-1.5 whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => handleInspect(a.id)}
                          className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
                        >
                          Inspect
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            api.downloadViaBlob(
                              api.getReportPdfUrl(a.id),
                              `neurotrace-x-report-${a.id.slice(0, 8)}.pdf`
                            )
                          }
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 cursor-pointer"
                          title="Download PDF"
                        >
                          <Download className="w-3 h-3" />
                          <span>PDF</span>
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            api.downloadViaBlob(
                              api.getExportJsonUrl(a.id),
                              `neurotrace-x-export-${a.id.slice(0, 8)}.json`
                            )
                          }
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-blue-500/20 hover:bg-blue-500/30 text-blue-200 cursor-pointer"
                          title="Export JSON"
                        >
                          <FileJson className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(a.id)}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-rose-500/20 hover:bg-rose-500/30 text-rose-300 cursor-pointer"
                          title="Delete Assessment"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Selected Detail Inspector */}
      {selectedDetail && (
        <div className="glass-card rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">
              Assessment Detail: <span className="font-mono text-cyan-300">{selectedDetail.id}</span>
            </h3>
            <button
              type="button"
              onClick={() => setSelectedDetail(null)}
              className="text-xs text-slate-400 hover:text-white cursor-pointer"
            >
              Close
            </button>
          </div>
          {typeof selectedDetail.handwriting?.processed_preview_b64 === 'string' &&
            selectedDetail.handwriting.processed_preview_b64.length > 0 && (
              <img
                src={`data:image/png;base64,${selectedDetail.handwriting.processed_preview_b64}`}
                alt="Handwriting contour preview"
                className="w-44 rounded-lg border border-cyan-500/30"
              />
            )}
          <pre className="text-[11px] font-mono text-slate-300 bg-slate-950/90 border border-slate-800 rounded-xl p-4 max-h-80 overflow-auto">
            {JSON.stringify(
              selectedDetail,
              (key, val) =>
                key === 'processed_preview_b64' && typeof val === 'string'
                  ? `[PNG base64: ${val.length} chars]`
                  : val,
              2
            )}
          </pre>
        </div>
      )}
    </div>
  );
};
