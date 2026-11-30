import type {
  AssessmentDetailResponse,
  AssessmentSummaryItem,
  ConsentRecord,
  DashboardSummaryResponse,
  FusionAnalyzeResponse,
  GaitAnalyzeResponse,
  HandwritingAnalyzeResponse,
  HealthResponse,
  LifecycleOverviewResponse,
  ModelsStatusResponse,
  RetrainResponse,
  StrokePoint,
  VoiceAnalyzeResponse,
} from '../types/api';

const DEFAULT_BASE_URL =
  typeof window !== 'undefined' && !['localhost', '127.0.0.1'].includes(window.location.hostname)
    ? '/api/v1'
    : 'http://127.0.0.1:8000/api/v1';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || DEFAULT_BASE_URL;

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  baseUrl: BASE_URL,

  async getHealth(): Promise<HealthResponse> {
    const res = await fetch(`${BASE_URL}/health`);
    return handleResponse<HealthResponse>(res);
  },

  async getDashboardSummary(subjectCode?: string): Promise<DashboardSummaryResponse> {
    const params = subjectCode ? `?subject_code=${encodeURIComponent(subjectCode)}` : '';
    const res = await fetch(`${BASE_URL}/dashboard/summary${params}`);
    return handleResponse<DashboardSummaryResponse>(res);
  },

  async getModelsStatus(): Promise<ModelsStatusResponse> {
    const res = await fetch(`${BASE_URL}/models/status`);
    return handleResponse<ModelsStatusResponse>(res);
  },

  async analyzeVoiceFile(
    file: File,
    subjectCode: string,
    notes?: string
  ): Promise<VoiceAnalyzeResponse> {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('subject_code', subjectCode);
    if (notes) fd.append('notes', notes);
    const res = await fetch(`${BASE_URL}/voice/analyze`, { method: 'POST', body: fd });
    return handleResponse<VoiceAnalyzeResponse>(res);
  },

  async analyzeVoiceTabular(
    subjectCode: string,
    features: Record<string, number>,
    notes?: string
  ): Promise<VoiceAnalyzeResponse> {
    const res = await fetch(`${BASE_URL}/voice/analyze-tabular`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ subject_code: subjectCode, features, notes }),
    });
    return handleResponse<VoiceAnalyzeResponse>(res);
  },

  async analyzeHandwriting(payload: {
    subject_code: string;
    task_type: 'spiral' | 'line' | 'circle' | 'freehand';
    canvas_width: number;
    canvas_height: number;
    points: StrokePoint[];
    notes?: string;
  }): Promise<HandwritingAnalyzeResponse> {
    const res = await fetch(`${BASE_URL}/handwriting/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<HandwritingAnalyzeResponse>(res);
  },

  async analyzeGaitVideo(
    file: File,
    subjectCode: string,
    notes?: string
  ): Promise<GaitAnalyzeResponse> {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('subject_code', subjectCode);
    if (notes) fd.append('notes', notes);
    const res = await fetch(`${BASE_URL}/gait/analyze`, { method: 'POST', body: fd });
    return handleResponse<GaitAnalyzeResponse>(res);
  },

  async analyzeFusion(payload: {
    subject_code: string;
    voice_assessment_id?: string;
    handwriting_assessment_id?: string;
    gait_assessment_id?: string;
    notes?: string;
  }): Promise<FusionAnalyzeResponse> {
    const res = await fetch(`${BASE_URL}/fusion/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<FusionAnalyzeResponse>(res);
  },

  async listAssessments(filters?: {
    subject_code?: string;
    assessment_type?: string;
    date_from?: string;
    date_to?: string;
    limit?: number;
  }): Promise<{ total: number; items: AssessmentSummaryItem[] }> {
    const q = new URLSearchParams();
    if (filters?.subject_code) q.set('subject_code', filters.subject_code);
    if (filters?.assessment_type) q.set('assessment_type', filters.assessment_type);
    if (filters?.date_from) q.set('date_from', filters.date_from);
    if (filters?.date_to) q.set('date_to', filters.date_to);
    if (filters?.limit) q.set('limit', String(filters.limit));
    const qs = q.toString() ? `?${q.toString()}` : '';
    const res = await fetch(`${BASE_URL}/assessments${qs}`);
    return handleResponse<{ total: number; items: AssessmentSummaryItem[] }>(res);
  },

  async getAssessmentDetail(id: string): Promise<AssessmentDetailResponse> {
    const res = await fetch(`${BASE_URL}/assessments/${encodeURIComponent(id)}`);
    return handleResponse<AssessmentDetailResponse>(res);
  },

  async deleteAssessment(id: string): Promise<{ deleted: boolean; assessment_id: string }> {
    const res = await fetch(`${BASE_URL}/assessments/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    return handleResponse<{ deleted: boolean; assessment_id: string }>(res);
  },

  getReportPdfUrl(id: string): string {
    return `${BASE_URL}/assessments/${encodeURIComponent(id)}/report`;
  },

  getExportJsonUrl(id: string): string {
    return `${BASE_URL}/assessments/${encodeURIComponent(id)}/export`;
  },

  async downloadViaBlob(url: string, filename: string): Promise<void> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Download failed (${res.status})`);
    }
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = objUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
  },

  async getTrends(subjectCode?: string) {
    const qs = subjectCode ? `?subject_code=${encodeURIComponent(subjectCode)}` : '';
    const res = await fetch(`${BASE_URL}/history/trends${qs}`);
    return handleResponse<{
      series: DashboardSummaryResponse['longitudinal_series'];
      baseline_summary: Record<string, Record<string, unknown>>;
      note: string;
    }>(res);
  },

  async getConsent(subjectCode: string): Promise<ConsentRecord | null> {
    const res = await fetch(`${BASE_URL}/consent/${encodeURIComponent(subjectCode)}`);
    return handleResponse<ConsentRecord | null>(res);
  },

  async saveConsent(payload: {
    subject_code: string;
    display_name: string;
    age_band?: string;
    accepted: boolean;
    retain_raw_recordings: boolean;
    dpdp_notice_acknowledged: boolean;
  }): Promise<ConsentRecord> {
    const res = await fetch(`${BASE_URL}/consent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<ConsentRecord>(res);
  },

  async eraseUserData(subjectCode: string): Promise<{ erased: boolean; message: string }> {
    const res = await fetch(`${BASE_URL}/users/${encodeURIComponent(subjectCode)}/data`, {
      method: 'DELETE',
    });
    return handleResponse<{ erased: boolean; message: string }>(res);
  },

  async getLifecycleOverview(): Promise<LifecycleOverviewResponse> {
    const res = await fetch(`${BASE_URL}/admin/models/lifecycle`);
    return handleResponse<LifecycleOverviewResponse>(res);
  },

  async retrainModel(payload: {
    file: File;
    workflow_name: string;
    new_version: string;
    dataset_version: string;
    dataset_source: string;
    consent_verified: boolean;
    ground_truth_verified: boolean;
    initiated_by: string;
    notes?: string;
  }): Promise<RetrainResponse> {
    const fd = new FormData();
    fd.append('file', payload.file);
    fd.append('workflow_name', payload.workflow_name);
    fd.append('new_version', payload.new_version);
    fd.append('dataset_version', payload.dataset_version);
    fd.append('dataset_source', payload.dataset_source);
    fd.append('consent_verified', String(payload.consent_verified));
    fd.append('ground_truth_verified', String(payload.ground_truth_verified));
    fd.append('initiated_by', payload.initiated_by);
    if (payload.notes) fd.append('notes', payload.notes);

    const res = await fetch(`${BASE_URL}/admin/models/retrain`, {
      method: 'POST',
      body: fd,
    });
    return handleResponse<RetrainResponse>(res);
  },

  async approveModelVersion(
    workflowName: string,
    version: string,
    actor: string
  ): Promise<{ promoted: boolean; workflow_name: string; active_version: string; approved_by: string }> {
    const res = await fetch(
      `${BASE_URL}/admin/models/${encodeURIComponent(workflowName)}/approve/${encodeURIComponent(version)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ actor }),
      }
    );
    return handleResponse(res);
  },

  async rollbackModelVersion(
    workflowName: string,
    version: string,
    actor: string,
    reason?: string
  ): Promise<{ rolled_back: boolean; workflow_name: string; active_version: string; actor: string }> {
    const res = await fetch(
      `${BASE_URL}/admin/models/${encodeURIComponent(workflowName)}/rollback/${encodeURIComponent(version)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ actor, reason: reason || 'Administrator rollback' }),
      }
    );
    return handleResponse(res);
  },
};
