import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  GitBranch,
  History,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
  XCircle,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { api } from '../services/api';
import type {
  LifecycleModelVersion,
  LifecycleOverviewResponse,
  RetrainResponse,
} from '../types/api';

const WORKFLOW_OPTIONS = [
  { value: 'voice_uci', label: 'voice_uci — Tabular Voice (UCI ID 174)' },
  { value: 'voice_uci_470', label: 'voice_uci_470 — High-Dim Speech (UCI ID 470)' },
  { value: 'voice_raw', label: 'voice_raw — Raw Audio Acoustic (Figshare WAV)' },
  { value: 'handwriting', label: 'handwriting — Spiral & Tremor (UCI ID 395)' },
  { value: 'gait_vgrf', label: 'gait_vgrf — VGRF Gait Sensor (PhysioNet)' },
];

const STATUS_BADGE: Record<string, string> = {
  approved_active: 'bg-emerald-500/20 border-emerald-400/40 text-emerald-300',
  pending_review: 'bg-cyan-500/20 border-cyan-400/40 text-cyan-200',
  rejected_failed_gate: 'bg-rose-500/20 border-rose-400/40 text-rose-300',
  retired_previous: 'bg-slate-700/40 border-slate-600/50 text-slate-300',
  rolled_back: 'bg-amber-500/20 border-amber-400/40 text-amber-200',
};

const HEALTH_STYLE: Record<string, { badge: string; label: string }> = {
  healthy: { badge: 'bg-emerald-500/20 border-emerald-400/40 text-emerald-300', label: 'Healthy' },
  drift_warning: { badge: 'bg-amber-500/20 border-amber-400/40 text-amber-200', label: 'Drift Warning' },
  degradation_flagged: { badge: 'bg-rose-500/20 border-rose-400/40 text-rose-300', label: 'Degradation Flagged' },
  no_inference_events_yet: { badge: 'bg-slate-800 border-slate-700 text-slate-400', label: 'Awaiting Traffic' },
};

function fmtMetric(v: unknown): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  return v.toFixed(3);
}

export const ModelLifecyclePage: React.FC = () => {
  const [data, setData] = useState<LifecycleOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [workflowFilter, setWorkflowFilter] = useState<string>('all');
  const [expandedVersionId, setExpandedVersionId] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // Admin & Controlled Retraining form state
  const [actor, setActor] = useState('neuro-admin');
  const [retrainWorkflow, setRetrainWorkflow] = useState('voice_uci_470');
  const [newVersion, setNewVersion] = useState('voice-uci470-v1.1');
  const [datasetVersion, setDatasetVersion] = useState('uci-470-curated-v2');
  const [datasetSource, setDatasetSource] = useState('Consented Curated Cohort Extension');
  const [retrainNotes, setRetrainNotes] = useState('');
  const [consentVerified, setConsentVerified] = useState(false);
  const [groundTruthVerified, setGroundTruthVerified] = useState(false);
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [retraining, setRetraining] = useState(false);
  const [retrainResult, setRetrainResult] = useState<RetrainResponse | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getLifecycleOverview();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load model lifecycle state.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleWorkflowChange = (wf: string) => {
    setRetrainWorkflow(wf);
    const defaultVersions: Record<string, string> = {
      voice_uci: 'voice-uci174-v1.1',
      voice_uci_470: 'voice-uci470-v1.1',
      voice_raw: 'voice-raw-figshare-v1.1',
      handwriting: 'handwriting-uci395-v1.1',
      gait_vgrf: 'gait-vgrf-physionet-v1.1',
    };
    setNewVersion(defaultVersions[wf] || `${wf}-v1.1`);
  };

  const handleRetrainSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setActionMsg(null);
    setRetrainResult(null);

    if (!csvFile) {
      setError('Select a labelled training CSV file containing participant_id, label (0/1), and matching feature columns.');
      return;
    }

    setRetraining(true);
    try {
      const res = await api.retrainModel({
        file: csvFile,
        workflow_name: retrainWorkflow,
        new_version: newVersion.trim(),
        dataset_version: datasetVersion.trim(),
        dataset_source: datasetSource.trim(),
        consent_verified: consentVerified,
        ground_truth_verified: groundTruthVerified,
        initiated_by: actor.trim() || 'neuro-admin',
        notes: retrainNotes.trim() || undefined,
      });
      setRetrainResult(res);
      setActionMsg(
        `Candidate ${res.model_version} trained and saved as '${res.approval_status}'. Active inference model was NOT changed automatically.`
      );
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Controlled retraining failed.');
    } finally {
      setRetraining(false);
    }
  };

  const handleApprove = async (ver: LifecycleModelVersion) => {
    setError(null);
    setActionMsg(null);
    const key = `approve-${ver.workflow_name}-${ver.model_version}`;
    setBusyAction(key);
    try {
      const res = await api.approveModelVersion(ver.workflow_name, ver.model_version, actor.trim() || 'neuro-admin');
      setActionMsg(`Approved & promoted ${res.workflow_name} -> ${res.active_version} (approved by ${res.approved_by}).`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Promotion failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleRollback = async (ver: LifecycleModelVersion) => {
    setError(null);
    setActionMsg(null);
    const key = `rollback-${ver.workflow_name}-${ver.model_version}`;
    setBusyAction(key);
    try {
      const res = await api.rollbackModelVersion(
        ver.workflow_name,
        ver.model_version,
        actor.trim() || 'neuro-admin',
        'Administrator initiated rollback from Model Lifecycle console'
      );
      setActionMsg(`Rolled back ${res.workflow_name} -> ${res.active_version} (by ${res.actor}).`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const filteredVersions =
    data?.versions.filter((v) => workflowFilter === 'all' || v.workflow_name === workflowFilter) || [];

  const activeCount = data?.versions.filter((v) => v.is_active).length ?? 0;
  const alertWorkflows = data
    ? Object.entries(data.workflow_health).filter(
        ([, h]) => h.status === 'drift_warning' || h.status === 'degradation_flagged'
      )
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <GitBranch className="w-7 h-7 text-cyan-400" />
            <span>ML Model Lifecycle &amp; Governance Console</span>
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Versioned artifact registry, drift &amp; quality monitoring, gated manual retraining, human approval, and rollback
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5">
            <span className="text-[11px] text-slate-400 uppercase tracking-wider">Admin</span>
            <input
              type="text"
              value={actor}
              onChange={(e) => setActor(e.target.value)}
              aria-label="Administrator identifier"
              className="w-32 bg-transparent text-xs font-medium text-white focus:outline-none"
            />
          </div>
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

      {/* Governance Policy Strip */}
      <div className="glass-card rounded-2xl p-5 border border-cyan-500/25 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck className="w-5 h-5 text-emerald-400" />
            <span>Active Medical AI Lifecycle Safeguards</span>
          </div>
          <span className="text-xs text-slate-400">
            Active workflows: <span className="text-cyan-300 font-semibold">{activeCount}</span> • Monitoring alerts:{' '}
            <span className={alertWorkflows.length > 0 ? 'text-amber-300 font-semibold' : 'text-emerald-300 font-semibold'}>
              {alertWorkflows.length}
            </span>
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3">
            <div className="font-semibold text-emerald-300">Inference Only in Production</div>
            <p className="text-slate-400 mt-1">
              User assessments load pinned versioned bundles and never trigger automatic retraining.
            </p>
          </div>
          <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3">
            <div className="font-semibold text-cyan-300">Verified Labels &amp; Consent</div>
            <p className="text-slate-400 mt-1">
              Retraining rejects missing consent or unverified user predictions as ground-truth labels.
            </p>
          </div>
          <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3">
            <div className="font-semibold text-blue-300">Independent Holdout Gates</div>
            <p className="text-slate-400 mt-1">
              Every candidate is scored against the active model on held-out independent test splits.
            </p>
          </div>
          <div className="rounded-xl bg-slate-900/75 border border-slate-800 p-3">
            <div className="font-semibold text-purple-300">Manual Approval &amp; Rollback</div>
            <p className="text-slate-400 mt-1">
              Passing candidates wait in <code className="text-slate-200">pending_review</code> until explicit admin promotion.
            </p>
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 p-4 flex items-start gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {actionMsg && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/35 p-4 flex items-start gap-3 text-sm text-emerald-200">
          <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
          <span>{actionMsg}</span>
        </div>
      )}

      {/* Active Workflow Health & Drift Cards */}
      {data && (
        <div className="space-y-3">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            <span>Active Model Status, Input Quality &amp; Feature Drift Monitor</span>
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {Object.entries(data.workflow_health).map(([wf, health]) => {
              const activeVer = data.versions.find((v) => v.workflow_name === wf && v.is_active);
              const style = HEALTH_STYLE[health.status] || HEALTH_STYLE.no_inference_events_yet;
              return (
                <div key={wf} className="glass-card rounded-2xl p-4 space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-mono text-cyan-300 uppercase">{wf}</div>
                      <div className="text-sm font-semibold text-white mt-0.5">
                        {activeVer ? activeVer.model_version : 'Feature Extraction Only'}
                      </div>
                      <div className="text-[11px] text-slate-400">
                        {activeVer ? `${activeVer.model_name} • dataset ${activeVer.dataset_version}` : 'No supervised weights loaded'}
                      </div>
                    </div>
                    <span className={`px-2.5 py-0.5 rounded-full text-[11px] border shrink-0 ${style.badge}`}>
                      {style.label}
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-xs">
                    <div className="rounded-lg bg-slate-900/80 p-2">
                      <div className="text-[10px] text-slate-400">Inferences</div>
                      <div className="font-semibold text-white">{health.events_count}</div>
                    </div>
                    <div className="rounded-lg bg-slate-900/80 p-2">
                      <div className="text-[10px] text-slate-400">Mean Quality</div>
                      <div className="font-semibold text-cyan-300">
                        {health.avg_quality_score !== null ? `${health.avg_quality_score}%` : '—'}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-900/80 p-2">
                      <div className="text-[10px] text-slate-400">Mean Drift |z|</div>
                      <div className={`font-semibold ${health.avg_drift_score >= 2.5 ? 'text-amber-300' : 'text-slate-200'}`}>
                        {health.avg_drift_score.toFixed(2)}
                      </div>
                    </div>
                  </div>

                  {health.alert_message && (
                    <div className="rounded-lg border border-amber-500/35 bg-amber-950/30 p-2.5 text-[11px] text-amber-200 flex items-start gap-2">
                      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                      <span>{health.alert_message}</span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Version Registry & Rollback Table */}
      <div className="glass-card rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white">Model Version Registry &amp; Rollback History</h2>
            <p className="text-xs text-slate-400">
              Immutable artifact snapshots with dataset versions, held-out test metrics, gate verdicts, promotion, and rollback
            </p>
          </div>
          <select
            value={workflowFilter}
            onChange={(e) => setWorkflowFilter(e.target.value)}
            aria-label="Filter versions by workflow"
            className="rounded-xl bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs text-slate-200"
          >
            <option value="all">All Workflows ({data?.versions.length || 0})</option>
            {WORKFLOW_OPTIONS.map((w) => (
              <option key={w.value} value={w.value}>
                {w.value}
              </option>
            ))}
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                <th className="py-2.5 pr-3">Workflow &amp; Version</th>
                <th className="py-2.5 px-3">Dataset &amp; Parent</th>
                <th className="py-2.5 px-3">Independent Metrics</th>
                <th className="py-2.5 px-3">Gates</th>
                <th className="py-2.5 px-3">Status</th>
                <th className="py-2.5 pl-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filteredVersions.map((ver) => {
                const badgeCls = STATUS_BADGE[ver.approval_status] || STATUS_BADGE.retired_previous;
                const canApprove = !ver.is_active && ver.passed_gates && ver.approval_status === 'pending_review';
                const canRollback =
                  !ver.is_active &&
                  ver.passed_gates &&
                  (ver.approval_status === 'retired_previous' || ver.approval_status === 'rolled_back');
                const expanded = expandedVersionId === ver.id;

                return (
                  <React.Fragment key={ver.id}>
                    <tr className="hover:bg-slate-900/40">
                      <td className="py-3 pr-3 align-top">
                        <div className="font-mono text-cyan-300">{ver.workflow_name}</div>
                        <div className="font-semibold text-white mt-0.5">{ver.model_version}</div>
                        <div className="text-[11px] text-slate-400">{ver.model_name}</div>
                      </td>
                      <td className="py-3 px-3 align-top">
                        <div className="text-slate-200 font-mono">{ver.dataset_version}</div>
                        <div className="text-[11px] text-slate-400 max-w-[200px] truncate" title={ver.dataset_source}>
                          {ver.dataset_source}
                        </div>
                        <div className="text-[10px] text-slate-500 mt-0.5">
                          Parent: {ver.parent_version || 'initial'} • {new Date(ver.trained_at).toLocaleDateString()}
                        </div>
                      </td>
                      <td className="py-3 px-3 align-top font-mono">
                        <div>
                          AUC {fmtMetric(ver.metrics.roc_auc)} • F1 {fmtMetric(ver.metrics.f1_score)}
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          Sens {fmtMetric(ver.metrics.sensitivity)} • Spec {fmtMetric(ver.metrics.specificity)}
                        </div>
                      </td>
                      <td className="py-3 px-3 align-top">
                        <button
                          type="button"
                          onClick={() => setExpandedVersionId(expanded ? null : ver.id)}
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[11px] cursor-pointer ${
                            ver.passed_gates
                              ? 'bg-emerald-500/15 border-emerald-400/30 text-emerald-300'
                              : 'bg-rose-500/15 border-rose-400/30 text-rose-300'
                          }`}
                        >
                          {ver.passed_gates ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                          <span>{ver.passed_gates ? 'Passed' : 'Failed'}</span>
                        </button>
                      </td>
                      <td className="py-3 px-3 align-top">
                        <span className={`inline-block px-2 py-0.5 rounded-full border text-[11px] ${badgeCls}`}>
                          {ver.approval_status}
                        </span>
                        {ver.approved_by && (
                          <div className="text-[10px] text-slate-400 mt-1">by {ver.approved_by}</div>
                        )}
                      </td>
                      <td className="py-3 pl-3 align-top text-right space-x-2 whitespace-nowrap">
                        {canApprove && (
                          <button
                            type="button"
                            onClick={() => handleApprove(ver)}
                            disabled={busyAction !== null}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/40 text-emerald-200 font-medium cursor-pointer disabled:opacity-50"
                          >
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            <span>Approve &amp; Promote</span>
                          </button>
                        )}
                        {canRollback && (
                          <button
                            type="button"
                            onClick={() => handleRollback(ver)}
                            disabled={busyAction !== null}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-200 font-medium cursor-pointer disabled:opacity-50"
                          >
                            <RotateCcw className="w-3.5 h-3.5" />
                            <span>Rollback</span>
                          </button>
                        )}
                        {ver.is_active && (
                          <span className="inline-block px-2 py-1 text-[11px] text-emerald-400 font-semibold">
                            Serving Live
                          </span>
                        )}
                        {!ver.passed_gates && (
                          <span className="inline-block px-2 py-1 text-[11px] text-rose-300">
                            Blocked (Failed Gate)
                          </span>
                        )}
                      </td>
                    </tr>
                    {expanded && (ver.gate_summary.length > 0 || ver.comparison_metrics) && (
                      <tr className="bg-slate-950/70">
                        <td colSpan={6} className="p-4 space-y-3">
                          <div className="text-xs font-semibold text-white">
                            Independent Holdout Comparison &amp; Promotion Gate Breakdown ({ver.model_version})
                          </div>
                          {ver.comparison_metrics && (
                            <div className="text-[11px] text-slate-300 font-mono">
                              Evaluated on {ver.comparison_metrics.independent_test_samples ?? '?'} independent test samples against{' '}
                              {ver.comparison_metrics.active_version || ver.parent_version}
                            </div>
                          )}
                          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
                            {ver.gate_summary.map((g) => (
                              <div
                                key={g.gate}
                                className={`rounded-lg border p-2.5 ${
                                  g.passed
                                    ? 'border-emerald-500/30 bg-emerald-950/20'
                                    : 'border-rose-500/35 bg-rose-950/25'
                                }`}
                              >
                                <div className="font-mono text-[10px] text-slate-300">{g.gate}</div>
                                <div className="text-[11px] text-slate-400 mt-0.5">{g.criterion}</div>
                                <div className="mt-1 font-mono text-xs text-white">
                                  Cand: {g.candidate_value} <span className="text-slate-400">(Act: {g.active_value})</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Controlled Manual Retraining Panel */}
      <div className="glass-card rounded-2xl p-6 space-y-5 border border-blue-500/20">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <UploadCloud className="w-5 h-5 text-blue-400" />
            <span>Controlled Manual Retraining (Consented Ground-Truth Cohort)</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Train a candidate version using explicitly consented, clinically/research-labelled CSV data with zero participant overlap against the held-out independent test split. Candidates are never promoted automatically.
          </p>
        </div>

        <form onSubmit={handleRetrainSubmit} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-workflow">
                Target Workflow
              </label>
              <select
                id="retrain-workflow"
                value={retrainWorkflow}
                onChange={(e) => handleWorkflowChange(e.target.value)}
                className="w-full rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white"
              >
                {WORKFLOW_OPTIONS.map((w) => (
                  <option key={w.value} value={w.value}>
                    {w.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-new-version">
                Candidate Version Tag
              </label>
              <input
                id="retrain-new-version"
                type="text"
                required
                value={newVersion}
                onChange={(e) => setNewVersion(e.target.value)}
                className="w-full rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white font-mono"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-dataset-version">
                Dataset Version
              </label>
              <input
                id="retrain-dataset-version"
                type="text"
                required
                value={datasetVersion}
                onChange={(e) => setDatasetVersion(e.target.value)}
                className="w-full rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white font-mono"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-dataset-source">
                Dataset Source
              </label>
              <input
                id="retrain-dataset-source"
                type="text"
                required
                value={datasetSource}
                onChange={(e) => setDatasetSource(e.target.value)}
                className="w-full rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-csv-file">
                Consented &amp; Labelled Cohort CSV (requires <code>participant_id</code>, binary <code>label</code> 0/1, feature columns)
              </label>
              <div className="flex items-center gap-3 rounded-xl bg-slate-900 border border-slate-700 px-3 py-2">
                <FileSpreadsheet className="w-4 h-4 text-cyan-400 shrink-0" />
                <input
                  id="retrain-csv-file"
                  type="file"
                  accept=".csv"
                  onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
                  className="text-xs text-slate-200 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:px-2.5 file:py-1 file:text-xs file:text-cyan-200"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1" htmlFor="retrain-notes">
                Governance / Change Notes (Optional)
              </label>
              <input
                id="retrain-notes"
                type="text"
                value={retrainNotes}
                onChange={(e) => setRetrainNotes(e.target.value)}
                placeholder="e.g., Controlled retrain on IRB-consented cohort v2"
                className="w-full rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs text-white"
              />
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 space-y-2.5 text-xs">
            <label className="flex items-start gap-2.5 cursor-pointer text-slate-200">
              <input
                id="consent-verified-checkbox"
                type="checkbox"
                checked={consentVerified}
                onChange={(e) => setConsentVerified(e.target.checked)}
                className="mt-0.5 rounded border-slate-600 bg-slate-900 text-cyan-500"
              />
              <span>
                <strong>Verified Informed Consent (<code>consent_verified</code>):</strong> All participants in this training CSV have documented research retraining consent.
              </span>
            </label>
            <label className="flex items-start gap-2.5 cursor-pointer text-slate-200">
              <input
                id="ground-truth-verified-checkbox"
                type="checkbox"
                checked={groundTruthVerified}
                onChange={(e) => setGroundTruthVerified(e.target.checked)}
                className="mt-0.5 rounded border-slate-600 bg-slate-900 text-cyan-500"
              />
              <span>
                <strong>Verified Ground-Truth Labels (<code>ground_truth_verified</code>):</strong> Labels originate from validated clinical/research adjudication — never unverified user model predictions.
              </span>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0" />
              <span>Submitting trains an isolated candidate and tests it against the active model without changing live inference.</span>
            </div>
            <button
              type="submit"
              disabled={retraining}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-50"
            >
              {retraining ? 'Training & Re-Evaluating Candidate...' : 'Run Controlled Retrain & Evaluate Gates'}
            </button>
          </div>
        </form>

        {retrainResult && (
          <div className="rounded-xl border border-cyan-500/35 bg-slate-900/90 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold text-white">
                Candidate <span className="font-mono text-cyan-300">{retrainResult.model_version}</span> Evaluation Result
              </div>
              <span className={`px-2.5 py-0.5 rounded-full border text-xs ${STATUS_BADGE[retrainResult.approval_status] || ''}`}>
                {retrainResult.approval_status}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2 text-xs">
              {retrainResult.gate_summary.map((g) => (
                <div
                  key={g.gate}
                  className={`rounded-lg border p-2.5 ${
                    g.passed ? 'border-emerald-500/30 bg-emerald-950/20' : 'border-rose-500/35 bg-rose-950/25'
                  }`}
                >
                  <div className="font-mono text-[10px] text-slate-300">{g.gate}</div>
                  <div className="text-[11px] text-slate-400">{g.criterion}</div>
                  <div className="font-mono text-white mt-1">
                    {g.candidate_value} vs {g.active_value}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Monitoring Telemetry & Governance Audit */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="glass-card rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-semibold text-white">Recent Inference Drift &amp; Quality Telemetry</h2>
          {!data || data.recent_monitoring_events.length === 0 ? (
            <p className="text-xs text-slate-400">No inference telemetry recorded yet. Run a voice or handwriting assessment to observe live drift monitoring.</p>
          ) : (
            <div className="overflow-x-auto max-h-80">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                    <th className="py-2 pr-2">Workflow</th>
                    <th className="py-2 px-2">Quality</th>
                    <th className="py-2 px-2">Drift |z|</th>
                    <th className="py-2 pl-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.recent_monitoring_events.map((ev) => (
                    <tr key={ev.id}>
                      <td className="py-2 pr-2">
                        <div className="font-mono text-cyan-300">{ev.workflow_name}</div>
                        <div className="text-[10px] text-slate-500">{ev.model_version}</div>
                      </td>
                      <td className="py-2 px-2 font-mono text-slate-200">{ev.input_quality_score.toFixed(1)}%</td>
                      <td className="py-2 px-2 font-mono text-slate-200">{ev.drift_score.toFixed(2)}</td>
                      <td className="py-2 pl-2">
                        {ev.degradation_flagged ? (
                          <span className="text-rose-300 font-medium">Degradation Flagged</span>
                        ) : ev.drift_flagged ? (
                          <span className="text-amber-300 font-medium">Drift Warning</span>
                        ) : (
                          <span className="text-emerald-300">Nominal</span>
                        )}
                        {ev.flag_reason && <div className="text-[10px] text-slate-400 mt-0.5">{ev.flag_reason}</div>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="glass-card rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <History className="w-4 h-4 text-purple-400" />
            <span>Model Lifecycle Audit Trail</span>
          </h2>
          {!data || data.audit_log.length === 0 ? (
            <p className="text-xs text-slate-400">No audit records yet.</p>
          ) : (
            <div className="overflow-x-auto max-h-80">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                    <th className="py-2 pr-2">Action</th>
                    <th className="py-2 px-2">Workflow / Version</th>
                    <th className="py-2 px-2">Actor</th>
                    <th className="py-2 pl-2">When</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.audit_log.map((a) => (
                    <tr key={a.id}>
                      <td className="py-2 pr-2 font-mono text-purple-300">{a.action}</td>
                      <td className="py-2 px-2">
                        <div className="text-slate-200">{a.workflow_name}</div>
                        <div className="text-[10px] text-slate-400 font-mono">{a.model_version}</div>
                      </td>
                      <td className="py-2 px-2 text-slate-300">{a.actor}</td>
                      <td className="py-2 pl-2 text-[10px] text-slate-400">
                        {new Date(a.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
