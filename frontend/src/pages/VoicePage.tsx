import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  AudioLines,
  Mic,
  RotateCcw,
  Square,
  Upload,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { PredictionCard } from '../components/PredictionCard';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { VoiceAnalyzeResponse } from '../types/api';

// Genuine sample vector from UCI Parkinson's Dataset (ID 174, subject phon_R01_S01_1) for Workflow A demo testing
const SAMPLE_UCI_FEATURES: Record<string, number> = {
  'MDVP:Fo(Hz)': 119.992,
  'MDVP:Fhi(Hz)': 157.302,
  'MDVP:Flo(Hz)': 74.997,
  'MDVP:Jitter(%)': 0.00784,
  'MDVP:Jitter(Abs)': 0.00007,
  'MDVP:RAP': 0.0037,
  'MDVP:PPQ': 0.00554,
  'Jitter:DDP': 0.01109,
  'MDVP:Shimmer': 0.04374,
  'MDVP:Shimmer(dB)': 0.426,
  'Shimmer:APQ3': 0.02182,
  'Shimmer:APQ5': 0.0313,
  'MDVP:APQ': 0.02971,
  'Shimmer:DDA': 0.06545,
  NHR: 0.02211,
  HNR: 21.033,
  RPDE: 0.414783,
  DFA: 0.815285,
  spread1: -4.813031,
  spread2: 0.266482,
  D2: 2.301442,
  PPE: 0.284654,
};

export const VoicePage: React.FC = () => {
  const { subjectCode } = useSubject();
  const [workflowTab, setWorkflowTab] = useState<'raw_audio' | 'tabular_uci'>('raw_audio');

  // Recording state
  const [recording, setRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [recordedFile, setRecordedFile] = useState<File | null>(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [notes, setNotes] = useState('');

  // Tabular state
  const [tabularFeatures, setTabularFeatures] = useState<Record<string, number>>(SAMPLE_UCI_FEATURES);

  // Submission state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VoiceAnalyzeResponse | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, [audioPreviewUrl]);

  const startRecording = async () => {
    setError(null);
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Browser microphone recording is unavailable in this environment.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];

      const mimeType = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '';
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        const ext = blob.type.includes('ogg') ? 'ogg' : 'webm';
        const file = new File([blob], `mic_recording_${Date.now()}.${ext}`, { type: blob.type });
        if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
        setAudioPreviewUrl(URL.createObjectURL(blob));
        setRecordedFile(file);
        setUploadedFile(null);
        stream.getTracks().forEach((t) => t.stop());
      };

      recorder.start(250);
      setRecording(true);
      setElapsedSec(0);
      timerRef.current = window.setInterval(() => {
        setElapsedSec((s) => s + 1);
      }, 1000);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to access microphone.');
    }
  };

  const stopRecording = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    mediaRecorderRef.current?.stop();
    setRecording(false);
  };

  const resetAudio = () => {
    if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
    setAudioPreviewUrl(null);
    setRecordedFile(null);
    setUploadedFile(null);
    setElapsedSec(0);
    setError(null);
  };

  const onFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    const f = e.target.files?.[0];
    if (!f) return;
    if (f.size === 0) {
      setError('Selected audio file is empty (0 bytes).');
      return;
    }
    if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
    setAudioPreviewUrl(URL.createObjectURL(f));
    setUploadedFile(f);
    setRecordedFile(null);
  };

  const handleSubmitRaw = async (e: React.FormEvent) => {
    e.preventDefault();
    const activeFile = uploadedFile || recordedFile;
    if (!activeFile) {
      setError('Record audio with your microphone or upload a WAV/MP3/FLAC/M4A file first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzeVoiceFile(activeFile, subjectCode, notes || undefined);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Voice analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleSubmitTabular = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzeVoiceTabular(subjectCode, tabularFeatures, notes || undefined);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'UCI tabular classification failed.');
    } finally {
      setLoading(false);
    }
  };

  const activeFile = uploadedFile || recordedFile;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <AudioLines className="w-7 h-7 text-cyan-400" />
            <span>Module A — Voice &amp; Speech Analysis</span>
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Sustained vowel phonation preprocessing, Praat perturbation biomarkers, and spectral MFCCs
          </p>
        </div>

        <div className="inline-flex rounded-xl bg-slate-900/90 p-1 border border-slate-800">
          <button
            type="button"
            onClick={() => setWorkflowTab('raw_audio')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
              workflowTab === 'raw_audio'
                ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Workflow B: Raw Audio (WAV/MP3/Mic)
          </button>
          <button
            type="button"
            onClick={() => setWorkflowTab('tabular_uci')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
              workflowTab === 'tabular_uci'
                ? 'bg-blue-500/25 text-blue-200 border border-blue-400/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Workflow A: UCI Tabular Features
          </button>
        </div>
      </div>

      <DisclaimerBanner compact />

      {workflowTab === 'raw_audio' ? (
        <form onSubmit={handleSubmitRaw} className="glass-card rounded-2xl p-6 space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Microphone capture */}
            <div className="glass-card-subtle rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">1. Browser Microphone Capture</h2>
                <span className="font-mono text-xs text-cyan-300">
                  {Math.floor(elapsedSec / 60)}:{String(elapsedSec % 60).padStart(2, '0')}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Hold a sustained &ldquo;/a/&rdquo; vowel for 3–5 seconds in a quiet room.
              </p>

              <div className="flex flex-wrap gap-2.5">
                {!recording ? (
                  <button
                    type="button"
                    onClick={startRecording}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition cursor-pointer"
                  >
                    <Mic className="w-4 h-4" />
                    <span>{recordedFile ? 'Re-record' : 'Start Recording'}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={stopRecording}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-rose-500 hover:bg-rose-400 text-white font-semibold text-xs animate-pulse cursor-pointer"
                  >
                    <Square className="w-4 h-4" />
                    <span>Stop Recording</span>
                  </button>
                )}

                {(recordedFile || uploadedFile) && (
                  <button
                    type="button"
                    onClick={resetAudio}
                    className="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Clear</span>
                  </button>
                )}
              </div>
            </div>

            {/* File upload alternative */}
            <div className="glass-card-subtle rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold text-white">2. Upload Audio Recording</h2>
              <p className="text-xs text-slate-400">
                Supported formats: WAV, MP3, FLAC, M4A, OGG, WEBM (max 50 MB). Raw recordings are purged
                after feature extraction.
              </p>
              <label className="flex flex-col items-center justify-center rounded-xl border border-dashed border-cyan-500/35 bg-slate-900/50 p-4 hover:bg-slate-900/80 transition cursor-pointer">
                <Upload className="w-5 h-5 text-cyan-400 mb-1.5" />
                <span className="text-xs font-medium text-cyan-200">
                  {uploadedFile ? uploadedFile.name : 'Choose audio file from disk'}
                </span>
                <input
                  type="file"
                  accept=".wav,.mp3,.flac,.m4a,.ogg,.webm,audio/*"
                  onChange={onFileSelect}
                  className="hidden"
                />
              </label>
            </div>
          </div>

          {audioPreviewUrl && (
            <div className="glass-card-subtle rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="text-xs">
                <div className="text-slate-300 font-medium">
                  Ready for analysis: <span className="font-mono text-cyan-300">{activeFile?.name}</span>
                </div>
                <div className="text-slate-500">
                  Size: {activeFile ? `${(activeFile.size / 1024).toFixed(1)} KB` : '—'}
                </div>
              </div>
              <audio controls src={audioPreviewUrl} className="h-9 max-w-full" />
            </div>
          )}

          <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional session notes (e.g., morning baseline, quiet room)..."
              className="flex-1 px-3.5 py-2.5 rounded-xl bg-slate-900/90 border border-slate-700/80 text-xs text-slate-200 focus:outline-none focus:border-cyan-400"
            />
            <button
              type="submit"
              disabled={loading || !activeFile}
              className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-45 text-white font-semibold text-sm shadow-lg shadow-cyan-500/20 transition cursor-pointer"
            >
              {loading ? 'Extracting Acoustic Features...' : 'Run Voice Signal Analysis'}
            </button>
          </div>
        </form>
      ) : (
        <form onSubmit={handleSubmitTabular} className="glass-card rounded-2xl p-6 space-y-5">
          <div className="text-xs text-blue-200 bg-blue-950/30 border border-blue-500/25 rounded-xl p-3.5">
            <strong>Scientific Separation (Workflow A):</strong> Evaluates pre-extracted acoustic descriptors
            strictly against the UCI ID 174 tabular model—completely separate from raw WAV waveform training.
            Pre-populated with a genuine UCI 174 reference row for reproducibility testing.
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 max-h-72 overflow-y-auto pr-1">
            {Object.entries(tabularFeatures).map(([k, v]) => (
              <label key={k} className="glass-card-subtle rounded-lg p-2.5 text-xs space-y-1">
                <span className="block font-mono text-[11px] text-slate-400 truncate">{k}</span>
                <input
                  type="number"
                  step="any"
                  value={v}
                  onChange={(e) =>
                    setTabularFeatures((prev) => ({ ...prev, [k]: Number(e.target.value) }))
                  }
                  className="w-full bg-slate-950 border border-slate-800 rounded px-2 py-1 text-xs font-mono text-cyan-200"
                />
              </label>
            ))}
          </div>

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={loading}
              className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-blue-500 to-purple-600 hover:from-blue-400 hover:to-purple-500 disabled:opacity-45 text-white font-semibold text-sm transition cursor-pointer"
            >
              {loading ? 'Evaluating UCI Vector...' : 'Classify UCI Tabular Vector'}
            </button>
          </div>
        </form>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <PredictionCard
            prediction={result.prediction}
            assessmentId={result.assessment_id}
            onDownloadPdf={(id) =>
              api.downloadViaBlob(api.getReportPdfUrl(id), `neurotrace-x-report-${id.slice(0, 8)}.pdf`)
            }
          />

          <div className="glass-card rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-white">
                Extracted Acoustic &amp; Spectral Biomarkers
              </h3>
              <div className="text-xs font-mono text-slate-400">
                Processing: {result.processing_ms} ms | Raw retained: {String(result.raw_recording_retained)}
              </div>
            </div>

            {result.workflow_type === 'raw_audio' && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="glass-card-subtle rounded-xl p-3">
                  <div className="text-slate-400">Duration</div>
                  <div className="text-base font-mono text-white mt-0.5">
                    {result.audio_duration_sec?.toFixed(2)} s
                  </div>
                </div>
                <div className="glass-card-subtle rounded-xl p-3">
                  <div className="text-slate-400">Sample Rate</div>
                  <div className="text-base font-mono text-white mt-0.5">
                    {result.sample_rate_hz} Hz
                  </div>
                </div>
                <div className="glass-card-subtle rounded-xl p-3">
                  <div className="text-slate-400">Estimated SNR</div>
                  <div className="text-base font-mono text-cyan-300 mt-0.5">
                    {result.snr_db?.toFixed(1)} dB
                  </div>
                </div>
                <div className="glass-card-subtle rounded-xl p-3">
                  <div className="text-slate-400">Silence Ratio</div>
                  <div className="text-base font-mono text-white mt-0.5">
                    {result.silence_ratio !== null ? `${(result.silence_ratio * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5 max-h-72 overflow-y-auto pr-1">
              {Object.entries(result.extracted_features).map(([k, val]) => (
                <div key={k} className="glass-card-subtle rounded-lg px-3 py-2 flex flex-col">
                  <span className="text-[11px] font-mono text-slate-400 truncate">{k}</span>
                  <span className="text-sm font-mono font-semibold text-slate-100">
                    {typeof val === 'number' ? val.toFixed(4) : String(val)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
