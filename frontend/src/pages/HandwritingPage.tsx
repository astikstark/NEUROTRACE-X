import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, Eraser, PenTool, Sparkles, Wand2 } from 'lucide-react';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { PredictionCard } from '../components/PredictionCard';
import { useSubject } from '../hooks/useSubject';
import { api } from '../services/api';
import type { HandwritingAnalyzeResponse, StrokePoint } from '../types/api';

type TaskType = 'spiral' | 'line' | 'circle' | 'freehand';

const CANVAS_SIZE = 440;

export const HandwritingPage: React.FC = () => {
  const { subjectCode } = useSubject();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pointsRef = useRef<StrokePoint[]>([]);
  const drawingRef = useRef(false);
  const startTimeRef = useRef<number | null>(null);

  const [taskType, setTaskType] = useState<TaskType>('spiral');
  const [pointCount, setPointCount] = useState(0);
  const [strokeCount, setStrokeCount] = useState(0);
  const [notes, setNotes] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<HandwritingAnalyzeResponse | null>(null);

  const drawGuideAndStrokes = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Deep slate background
    ctx.fillStyle = '#070e1e';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    // Subtle calibration grid
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    ctx.lineWidth = 1;
    for (let g = 44; g < CANVAS_SIZE; g += 44) {
      ctx.beginPath();
      ctx.moveTo(g, 0);
      ctx.lineTo(g, CANVAS_SIZE);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, g);
      ctx.lineTo(CANVAS_SIZE, g);
      ctx.stroke();
    }

    // Reference template guide
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 2;
    const cx = CANVAS_SIZE / 2;
    const cy = CANVAS_SIZE / 2;

    if (taskType === 'spiral') {
      ctx.beginPath();
      for (let t = 0; t <= 6 * Math.PI; t += 0.08) {
        const r = 9.2 * t;
        const x = cx + r * Math.cos(t);
        const y = cy + r * Math.sin(t);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    } else if (taskType === 'circle') {
      ctx.beginPath();
      ctx.arc(cx, cy, 130, 0, 2 * Math.PI);
      ctx.stroke();
    } else if (taskType === 'line') {
      ctx.beginPath();
      ctx.moveTo(55, cy);
      ctx.lineTo(CANVAS_SIZE - 55, cy);
      ctx.stroke();
    }
    ctx.restore();

    // User strokes
    const pts = pointsRef.current;
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.event === 'down' || i === 0) {
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
      } else {
        ctx.lineTo(p.x, p.y);
        if (i === pts.length - 1 || pts[i + 1]?.event === 'down') {
          ctx.stroke();
        }
      }
    }
  }, [taskType]);

  useEffect(() => {
    drawGuideAndStrokes();
  }, [drawGuideAndStrokes]);

  const getRelativeCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const scaleX = CANVAS_SIZE / rect.width;
    const scaleY = CANVAS_SIZE / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setError(null);
    drawingRef.current = true;
    const now = performance.now();
    if (startTimeRef.current === null) startTimeRef.current = now;
    const { x, y } = getRelativeCoords(e);
    pointsRef.current.push({
      x,
      y,
      t: now - startTimeRef.current,
      event: 'down',
      pressure: e.pressure || 0.5,
    });
    setStrokeCount((s) => s + 1);
    setPointCount(pointsRef.current.length);
    drawGuideAndStrokes();
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || startTimeRef.current === null) return;
    const { x, y } = getRelativeCoords(e);
    pointsRef.current.push({
      x,
      y,
      t: performance.now() - startTimeRef.current,
      event: 'move',
      pressure: e.pressure || 0.5,
    });
    setPointCount(pointsRef.current.length);
    drawGuideAndStrokes();
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || startTimeRef.current === null) return;
    drawingRef.current = false;
    const { x, y } = getRelativeCoords(e);
    pointsRef.current.push({
      x,
      y,
      t: performance.now() - startTimeRef.current,
      event: 'up',
      pressure: e.pressure || 0.5,
    });
    setPointCount(pointsRef.current.length);
    drawGuideAndStrokes();
  };

  const clearCanvas = () => {
    pointsRef.current = [];
    startTimeRef.current = null;
    drawingRef.current = false;
    setPointCount(0);
    setStrokeCount(0);
    setError(null);
    drawGuideAndStrokes();
  };

  const generateSampleTrajectory = () => {
    // Generates an Archimedean spiral / pattern for automated QA / device-free demo testing
    clearCanvas();
    const cx = CANVAS_SIZE / 2;
    const cy = CANVAS_SIZE / 2;
    const pts: StrokePoint[] = [];
    const total = 160;
    for (let i = 0; i < total; i++) {
      const frac = i / (total - 1);
      let x = cx;
      let y = cy;
      if (taskType === 'spiral') {
        const theta = frac * 6 * Math.PI;
        const r = 9.0 * theta + 1.8 * Math.sin(theta * 5.0);
        x = cx + r * Math.cos(theta);
        y = cy + r * Math.sin(theta);
      } else if (taskType === 'circle') {
        const theta = frac * 2 * Math.PI;
        x = cx + 130 * Math.cos(theta);
        y = cy + 130 * Math.sin(theta);
      } else if (taskType === 'line') {
        x = 55 + frac * (CANVAS_SIZE - 110);
        y = cy + 2.5 * Math.sin(frac * 24);
      } else {
        x = 80 + frac * 280;
        y = cy + 45 * Math.sin(frac * 4 * Math.PI);
      }
      pts.push({
        x,
        y,
        t: i * 25,
        event: i === 0 ? 'down' : i === total - 1 ? 'up' : 'move',
        pressure: 0.6,
      });
    }
    pointsRef.current = pts;
    setPointCount(pts.length);
    setStrokeCount(1);
    drawGuideAndStrokes();
  };

  const handleSubmit = async () => {
    if (pointsRef.current.length < 10) {
      setError('Please draw on the canvas first (at least 10 trajectory points required).');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.analyzeHandwriting({
        subject_code: subjectCode,
        task_type: taskType,
        canvas_width: CANVAS_SIZE,
        canvas_height: CANVAS_SIZE,
        points: pointsRef.current,
        notes: notes || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Handwriting analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <PenTool className="w-7 h-7 text-blue-400" />
            <span>Module B — Handwriting &amp; Tremor Analysis</span>
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Mouse, touch, and stylus kinematic capture with OpenCV processing and 3–12 Hz FFT analysis
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 bg-slate-900/90 p-1 rounded-xl border border-slate-800">
          {(['spiral', 'line', 'circle', 'freehand'] as TaskType[]).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                setTaskType(t);
                clearCanvas();
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition cursor-pointer ${
                taskType === t
                  ? 'bg-blue-500/25 text-blue-200 border border-blue-400/30'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      <DisclaimerBanner
        compact
        text="Handwriting spiral irregularity and micro-tremor features support motor pattern exploration only. Never infer a Parkinson's diagnosis from handwriting alone."
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Interactive Canvas */}
        <div className="glass-card rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-white">Interactive Drawing Canvas</h2>
            <div className="text-xs font-mono text-cyan-300 whitespace-nowrap shrink-0">
              Strokes: {strokeCount} | Points: {pointCount}
            </div>
          </div>

          <div className="flex justify-center">
            <canvas
              ref={canvasRef}
              width={CANVAS_SIZE}
              height={CANVAS_SIZE}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              style={{ touchAction: 'none' }}
              className="w-full max-w-[440px] aspect-square rounded-2xl border border-cyan-500/30 cursor-crosshair shadow-inner"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex gap-2">
              <button
                type="button"
                onClick={clearCanvas}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium cursor-pointer"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>Clear</span>
              </button>
              <button
                type="button"
                onClick={generateSampleTrajectory}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-cyan-300 text-xs font-medium cursor-pointer"
              >
                <Wand2 className="w-3.5 h-3.5" />
                <span>Load Sample Trajectory</span>
              </button>
            </div>

            <button
              type="button"
              onClick={handleSubmit}
              disabled={loading || pointCount < 5}
              className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-45 text-white font-semibold text-xs sm:text-sm transition cursor-pointer"
            >
              {loading ? 'Processing Kinematics...' : 'Analyze Drawing'}
            </button>
          </div>

          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional notes (e.g., dominant right hand, stylus input)..."
            className="w-full px-3.5 py-2 rounded-xl bg-slate-900/90 border border-slate-700/80 text-xs text-slate-200 focus:outline-none focus:border-cyan-400"
          />
        </div>

        {/* Processed OpenCV Preview & Tremor Spectrum */}
        <div className="glass-card rounded-2xl p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white">
            OpenCV Processed Contour &amp; Tremor Heatmap
          </h2>
          {result?.processed_preview_b64 ? (
            <div className="space-y-4">
              <div className="flex justify-center">
                <img
                  src={`data:image/png;base64,${result.processed_preview_b64}`}
                  alt="OpenCV processed drawing contour"
                  className="w-full max-w-[320px] rounded-xl border border-cyan-500/30"
                />
              </div>
              <div className="text-[11px] text-slate-400 text-center">
                Cyan segments indicate low radial deviation; amber/crimson highlights elevated local tremor
                or trajectory irregularity.
              </div>
              {result.spectrum_summary.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-purple-400" />
                    <span>FFT Tremor Frequency Spectrum (0.5–20 Hz)</span>
                  </div>
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={result.spectrum_summary}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="freq_hz" tick={{ fill: '#94a3b8', fontSize: 10 }} unit="Hz" />
                        <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0f172a',
                            borderColor: '#38bdf8',
                            borderRadius: '0.5rem',
                            fontSize: '12px',
                          }}
                        />
                        <Area
                          type="monotone"
                          dataKey="power_norm"
                          stroke="#38bdf8"
                          fill="#0ea5e9"
                          fillOpacity={0.25}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="h-80 flex items-center justify-center border border-dashed border-slate-800 rounded-xl p-6 text-center text-xs text-slate-500">
              Draw a spiral, line, circle, or freehand pattern and click &ldquo;Analyze Drawing&rdquo; to inspect
              the OpenCV normalized contour and FFT oscillation spectrum.
            </div>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 p-4 flex items-center gap-3 text-sm text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="space-y-5">
          <PredictionCard
            prediction={result.prediction}
            assessmentId={result.assessment_id}
            onDownloadPdf={(id) =>
              api.downloadViaBlob(api.getReportPdfUrl(id), `neurotrace-x-report-${id.slice(0, 8)}.pdf`)
            }
          />

          <div className="glass-card rounded-2xl p-5 space-y-3">
            <h3 className="text-base font-semibold text-white">Kinematic &amp; Geometric Biomarkers</h3>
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
