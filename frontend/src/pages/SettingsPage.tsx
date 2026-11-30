import React, { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Lock, Settings, Trash2 } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { ConsentRecord } from '../types/api';

export const SettingsPage: React.FC = () => {
  const { subjectCode, setSubjectCode } = useSubject();
  const [draftCode, setDraftCode] = useState(subjectCode);
  const [displayName, setDisplayName] = useState('Research Participant');
  const [ageBand, setAgeBand] = useState('40-65');
  const [accepted, setAccepted] = useState(true);
  const [dpdpAck, setDpdpAck] = useState(true);
  const [retainRaw, setRetainRaw] = useState(false);

  const [latestConsent, setLatestConsent] = useState<ConsentRecord | null>(null);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraftCode(subjectCode);
    api
      .getConsent(subjectCode)
      .then(setLatestConsent)
      .catch(() => setLatestConsent(null));
  }, [subjectCode]);

  const handleSaveConsent = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setStatusMsg(null);
    try {
      setSubjectCode(draftCode);
      const saved = await api.saveConsent({
        subject_code: draftCode,
        display_name: displayName,
        age_band: ageBand,
        accepted,
        retain_raw_recordings: retainRaw,
        dpdp_notice_acknowledged: dpdpAck,
      });
      setLatestConsent(saved);
      setStatusMsg(`Consent & participant profile saved for ${saved.subject_code}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save consent settings.');
    } finally {
      setSaving(false);
    }
  };

  const handleEraseAll = async () => {
    setDeleting(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.eraseUserData(subjectCode);
      setLatestConsent(null);
      setStatusMsg(res.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Data erasure failed.');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <Settings className="w-7 h-7 text-cyan-400" />
          <span>Settings, Consent &amp; DPDP Privacy Controls</span>
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Pseudonymized participant management, explicit consent, and permanent data erasure
        </p>
      </div>

      <DisclaimerBanner compact />

      <form onSubmit={handleSaveConsent} className="glass-card rounded-2xl p-6 space-y-5">
        <div className="flex items-center gap-2 text-base font-semibold text-white">
          <Lock className="w-5 h-5 text-emerald-400" />
          <span>Participant Profile &amp; Explicit Research Consent (DPDP Aligned)</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <label className="space-y-1">
            <span className="text-slate-400 block">Pseudonymized Subject Code</span>
            <input
              type="text"
              value={draftCode}
              onChange={(e) => setDraftCode(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 font-mono text-cyan-200"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400 block">Participant Label</span>
            <input
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-slate-200"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400 block">Age Band (Minimal Collection)</span>
            <select
              value={ageBand}
              onChange={(e) => setAgeBand(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-slate-200"
            >
              <option value="18-39">18–39</option>
              <option value="40-65">40–65</option>
              <option value="65+">65+</option>
              <option value="undisclosed">Prefer not to say</option>
            </select>
          </label>
        </div>

        <div className="space-y-2.5 text-xs text-slate-300">
          <label className="flex items-start gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={accepted}
              onChange={(e) => setAccepted(e.target.checked)}
              className="mt-0.5 accent-cyan-400"
            />
            <span>
              I explicitly consent to processing derived acoustic, handwriting kinematic, and gait pose
              biomarkers for non-clinical biomedical research screening.
            </span>
          </label>

          <label className="flex items-start gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={dpdpAck}
              onChange={(e) => setDpdpAck(e.target.checked)}
              className="mt-0.5 accent-cyan-400"
            />
            <span>
              I acknowledge the Digital Personal Data Protection (DPDP) notice: minimal pseudonymized
              data collection, purpose limitation, and right to immediate erasure.
            </span>
          </label>

          <label className="flex items-start gap-2.5 cursor-pointer text-slate-400">
            <input
              type="checkbox"
              checked={retainRaw}
              disabled
              onChange={(e) => setRetainRaw(e.target.checked)}
              className="mt-0.5"
            />
            <span>
              Raw audio/video retention disabled by policy (all uploaded audio/video files are deleted
              automatically immediately after feature extraction).
            </span>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
          <div className="text-xs text-slate-400">
            {latestConsent ? (
              <span>
                Latest consent recorded: <span className="font-mono text-emerald-300">{latestConsent.consent_version}</span>{' '}
                at {new Date(latestConsent.consented_at).toLocaleString()}
              </span>
            ) : (
              <span>No consent record stored yet for {subjectCode}.</span>
            )}
          </div>
          <button
            type="submit"
            disabled={saving}
            className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-xs sm:text-sm transition cursor-pointer"
          >
            {saving ? 'Saving Consent...' : 'Save Consent & Profile'}
          </button>
        </div>
      </form>

      {/* Right to Erasure */}
      <div className="glass-card rounded-2xl p-6 border border-rose-500/25 space-y-4">
        <h2 className="text-base font-semibold text-rose-300 flex items-center gap-2">
          <Trash2 className="w-5 h-5" />
          <span>Data Erasure (DPDP Right to Deletion)</span>
        </h2>
        <p className="text-xs text-slate-400 leading-relaxed">
          Permanently erase all assessments, extracted biomarkers, longitudinal history, and consent
          records stored under participant code <span className="font-mono text-cyan-300">{subjectCode}</span>.
          This action cascades across all database tables and cannot be undone.
        </p>
        <button
          type="button"
          onClick={handleEraseAll}
          disabled={deleting}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-rose-600/25 hover:bg-rose-600/40 border border-rose-500/40 text-rose-200 text-xs font-semibold transition cursor-pointer"
        >
          <Trash2 className="w-4 h-4" />
          <span>{deleting ? 'Erasing Data...' : `Erase All Data for ${subjectCode}`}</span>
        </button>
      </div>

      {statusMsg && (
        <div className="rounded-xl border border-emerald-500/35 bg-emerald-950/30 p-4 flex items-center gap-3 text-sm text-emerald-200">
          <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
          <span>{statusMsg}</span>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
};
