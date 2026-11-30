import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  AudioLines,
  CheckCircle2,
  Cpu,
  Footprints,
  PenTool,
  ShieldCheck,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { api } from '../services/api';
import type { HealthResponse } from '../types/api';

export const LandingPage: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getHealth()
      .then(setHealth)
      .catch((err) => setHealthError(err instanceof Error ? err.message : 'Backend offline'));
  }, []);

  const loadedCount = health
    ? Object.values(health.loaded_models).filter(Boolean).length
    : 0;

  return (
    <div className="space-y-8">
      <section className="glass-card rounded-3xl p-6 sm:p-10 relative overflow-hidden">
        <div className="absolute -right-16 -top-16 w-72 h-72 rounded-full bg-cyan-500/10 blur-3xl pointer-events-none" />
        <div className="absolute -left-12 -bottom-12 w-72 h-72 rounded-full bg-purple-600/10 blur-3xl pointer-events-none" />

        <div className="relative space-y-6 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-400/25 text-xs font-medium text-cyan-300">
            <Activity className="w-3.5 h-3.5" />
            <span>Multimodal Biomedical AI Research Prototype</span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-white leading-tight">
            NEUROTRACE <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-blue-400 to-purple-400">X</span>
          </h1>
          <p className="text-lg sm:text-xl text-cyan-200/90 font-medium">
            Detect Patterns. Understand Movement. Track Change.
          </p>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-3xl">
            An explainable multimodal research platform analyzing speech acoustics, digitized spiral
            kinematics, and video-based pose biomechanics to explore movement patterns associated with
            Parkinson&apos;s disease—with personal longitudinal baselines, SHAP explainability, and strict
            cohort integrity.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-sm shadow-lg shadow-cyan-500/20 transition"
            >
              <span>Open Research Dashboard</span>
              <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/voice"
              className="inline-flex items-center gap-2 px-4 py-3 rounded-xl bg-slate-900/90 hover:bg-slate-800 border border-slate-700 text-slate-200 font-medium text-sm transition"
            >
              Start Voice Assessment
            </Link>
            <Link
              to="/research"
              className="inline-flex items-center gap-2 px-4 py-3 rounded-xl bg-slate-900/60 hover:bg-slate-800 border border-slate-800 text-slate-300 font-medium text-sm transition"
            >
              Inspect Trained Models
            </Link>
          </div>

          <div className="pt-2 flex flex-wrap items-center gap-4 text-xs">
            {health ? (
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-950/50 border border-emerald-500/30 text-emerald-300">
                <CheckCircle2 className="w-4 h-4" />
                <span>
                  API Connected ({health.status}) • DB Ready • {loadedCount} Trained ML Artifacts Loaded
                </span>
              </div>
            ) : healthError ? (
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-rose-950/40 border border-rose-500/30 text-rose-300">
                <span>Backend Check: {healthError}</span>
              </div>
            ) : (
              <div className="text-slate-400">Checking backend telemetry...</div>
            )}
            <div className="inline-flex items-center gap-1.5 text-slate-400">
              <ShieldCheck className="w-4 h-4 text-cyan-400" />
              <span>Zero raw-audio/video retention by default (DPDP aligned)</span>
            </div>
          </div>
        </div>
      </section>

      <DisclaimerBanner />

      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5">
        <Link
          to="/voice"
          className="glass-card rounded-2xl p-5 hover:border-cyan-400/40 transition group"
        >
          <div className="w-10 h-10 rounded-xl bg-cyan-500/15 border border-cyan-400/30 flex items-center justify-center text-cyan-300 mb-4">
            <AudioLines className="w-5 h-5" />
          </div>
          <h2 className="text-base font-semibold text-white group-hover:text-cyan-300 transition">
            Module A: Voice &amp; Speech
          </h2>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Praat/Parselmouth jitter, shimmer, HNR, F0, and Librosa MFCC spectral analysis. Separates raw
            WAV recordings from UCI tabular acoustic vectors.
          </p>
        </Link>

        <Link
          to="/handwriting"
          className="glass-card rounded-2xl p-5 hover:border-blue-400/40 transition group"
        >
          <div className="w-10 h-10 rounded-xl bg-blue-500/15 border border-blue-400/30 flex items-center justify-center text-blue-300 mb-4">
            <PenTool className="w-5 h-5" />
          </div>
          <h2 className="text-base font-semibold text-white group-hover:text-blue-300 transition">
            Module B: Handwriting &amp; Tremor
          </h2>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Interactive spiral, line, circle, and freehand canvas with OpenCV contour processing,
            kinematics, and 3–12 Hz FFT micro-tremor decomposition.
          </p>
        </Link>

        <Link
          to="/gait"
          className="glass-card rounded-2xl p-5 hover:border-purple-400/40 transition group"
        >
          <div className="w-10 h-10 rounded-xl bg-purple-500/15 border border-purple-400/30 flex items-center justify-center text-purple-300 mb-4">
            <Footprints className="w-5 h-5" />
          </div>
          <h2 className="text-base font-semibold text-white group-hover:text-purple-300 transition">
            Module C: Gait &amp; Pose
          </h2>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            MediaPipe PoseLandmarker walking video analysis extracting bilateral knee/hip angles,
            symmetry indices, and FFT cadence without uncalibrated spatial claims.
          </p>
        </Link>

        <Link
          to="/fusion"
          className="glass-card rounded-2xl p-5 hover:border-emerald-400/40 transition group"
        >
          <div className="w-10 h-10 rounded-xl bg-emerald-500/15 border border-emerald-400/30 flex items-center justify-center text-emerald-300 mb-4">
            <Cpu className="w-5 h-5" />
          </div>
          <h2 className="text-base font-semibold text-white group-hover:text-emerald-300 transition">
            Gated Multimodal Fusion
          </h2>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Reliability-aware late-fusion engine that strictly withholds combined scores unless
            participant-matched tri-modal training data is verified.
          </p>
        </Link>
      </section>
    </div>
  );
};
