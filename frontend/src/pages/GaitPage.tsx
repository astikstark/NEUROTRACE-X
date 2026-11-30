import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, Footprints, Info, Upload } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { PredictionCard } from '../components/PredictionCard';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { GaitAnalyzeResponse } from '../types/api';

export const GaitPage: React.FC = () => {
  const { subjectCode } = useSubject();
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [notes, setNotes] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<GaitAnalyzeResponse | null>(null);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    const f = e.target.files?.[0];
    if (!f) return;
    if (f.size === 0) {
      setError('Selected video file is empty (0 bytes).');
      return;
    }
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoFile(f);
    setVideoUrl(URL.createObjectURL(f));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!videoFile) {
      setError('Please select a walking video file (MP4, MOV, AVI, MKV, or WEBM).');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzeGaitVideo(videoFile, subjectCode, notes || undefined);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Gait video analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <Footprints className="w-7 h-7 text-purple-400" />
          <span>Module C — Gait &amp; Body-Movement Analysis</span>
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          MediaPipe PoseLandmarker 33-landmark tracking, joint symmetry, and FFT cadence estimation
        </p>
      </div>

      <DisclaimerBanner
        compact
        text="Uncalibrated monocular 2D walking video cannot measure absolute stride length (meters) or speed (m/s). Only normalized joint angles, left-right symmetry, and step frequency are reported."
      />

      <form onSubmit={handleSubmit} className="glass-card rounded-2xl p-6 space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-4">
            <h2 className="text-sm font-semibold text-white">1. Upload Walking Video</h2>
            <p className="text-xs text-slate-400">
              Record a clear side or frontal walking clip (MP4, MOV, AVI, MKV, WEBM, max 50 MB). Videos are
              processed in isolated temporary storage and deleted immediately after feature extraction.
            </p>
            <label className="flex flex-col items-center justify-center rounded-xl border border-dashed border-purple-500/40 bg-slate-900/50 p-6 hover:bg-slate-900/80 transition cursor-pointer">
              <Upload className="w-6 h-6 text-purple-400 mb-2" />
              <span className="text-xs font-medium text-purple-200">
                {videoFile ? `${videoFile.name} (${(videoFile.size / (1024 * 1024)).toFixed(2)} MB)` : 'Choose walking video file'}
              </span>
              <input
                type="file"
                accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                onChange={handleFileChange}
                className="hidden"
              />
            </label>

            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional gait context (e.g., side view corridor, comfortable pace)..."
              className="w-full px-3.5 py-2.5 rounded-xl bg-slate-900/90 border border-slate-700/80 text-xs text-slate-200 focus:outline-none focus:border-purple-400"
            />

            <button
              type="submit"
              disabled={loading || !videoFile}
              className="w-full px-5 py-3 rounded-xl bg-gradient-to-r from-purple-500 to-blue-600 hover:from-purple-400 hover:to-blue-500 disabled:opacity-45 text-white font-semibold text-sm transition cursor-pointer"
            >
              {loading ? 'Extracting MediaPipe Pose Skeleton...' : 'Analyze Walking Video'}
            </button>
          </div>

          <div className="glass-card-subtle rounded-xl p-4 flex flex-col justify-center">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              Video Preview
            </h2>
            {videoUrl ? (
              <video
                controls
                src={videoUrl}
                className="w-full max-h-64 rounded-lg bg-black border border-slate-800"
              />
            ) : (
              <div className="h-52 flex items-center justify-center border border-dashed border-slate-800 rounded-lg text-xs text-slate-500">
                No video selected yet
              </div>
            )}
          </div>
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
          <PredictionCard
            prediction={result.prediction}
            assessmentId={result.assessment_id}
            onDownloadPdf={(id) =>
              api.downloadViaBlob(api.getReportPdfUrl(id), `neurotrace-x-report-${id.slice(0, 8)}.pdf`)
            }
          />

          <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/20 p-3.5 flex items-start gap-2.5 text-xs text-cyan-200">
            <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
            <span>{result.calibration_note}</span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Pose Skeleton Visualization */}
            <div className="glass-card rounded-2xl p-5 space-y-3">
              <h3 className="text-sm font-semibold text-white">Pose Skeleton Overlay</h3>
              {result.skeleton_preview_b64 ? (
                <img
                  src={`data:image/png;base64,${result.skeleton_preview_b64}`}
                  alt="MediaPipe pose skeleton visualization"
                  className="w-full rounded-xl border border-purple-500/30"
                />
              ) : (
                <div className="h-48 flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-800 rounded-xl">
                  Skeleton preview unavailable
                </div>
              )}
              <div className="text-xs text-slate-400 space-y-1">
                <div>Frames Processed: {result.frames_processed}</div>
                <div>
                  Pose Detection Rate:{' '}
                  {result.pose_detection_rate !== null
                    ? `${(result.pose_detection_rate * 100).toFixed(1)}%`
                    : '—'}
                </div>
                <div>Duration: {result.duration_sec.toFixed(2)}s ({result.fps?.toFixed(1)} FPS)</div>
              </div>
            </div>

            {/* Joint Movement Timeline Chart */}
            <div className="lg:col-span-2 glass-card rounded-2xl p-5 space-y-3">
              <h3 className="text-sm font-semibold text-white">
                Bilateral Knee Angle &amp; Movement Timeline
              </h3>
              {result.timeline.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={result.timeline}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="time_sec" unit="s" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} unit="°" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#a855f7',
                          borderRadius: '0.5rem',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Line
                        type="monotone"
                        dataKey="left_knee_angle_deg"
                        name="Left Knee (°)"
                        stroke="#22d3ee"
                        strokeWidth={2}
                        dot={false}
                        connectNulls
                      />
                      <Line
                        type="monotone"
                        dataKey="right_knee_angle_deg"
                        name="Right Knee (°)"
                        stroke="#a855f7"
                        strokeWidth={2}
                        dot={false}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-64 flex items-center justify-center text-xs text-slate-500">
                  No pose timeline points recorded.
                </div>
              )}
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5 space-y-3">
            <h3 className="text-base font-semibold text-white">Extracted Biomechanical Gait Features</h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5">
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
