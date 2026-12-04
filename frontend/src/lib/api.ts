export interface User {
  id: string;
  provider: 'kakao' | 'naver' | 'dev';
  nickname: string | null;
  daily_remaining?: number;
}

export interface NicknameCheckResult {
  available: boolean;
  reason?: string;
}

export interface ApiError {
  code: string;
  message: string;
}

export class ApiException extends Error {
  code: string;
  status: number;
  analysisId?: string;

  constructor(code: string, message: string, status: number, analysisId?: string) {
    super(message);
    this.name = 'ApiException';
    this.code = code;
    this.status = status;
    this.analysisId = analysisId;
  }
}

// Global error listener for network/5xx modal triggers
type ErrorListener = (error: { title: string; message: string }) => void;
const errorListeners: ErrorListener[] = [];

export const onApiError = (listener: ErrorListener) => {
  errorListeners.push(listener);
  return () => {
    const idx = errorListeners.indexOf(listener);
    if (idx !== -1) errorListeners.splice(idx, 1);
  };
};

const notifyError = (title: string, message: string) => {
  errorListeners.forEach((l) => l({ title, message }));
};

export const KAKAO_LOGIN_URL =
  typeof window !== 'undefined' && window.location.port === '5173'
    ? 'http://localhost:8000/auth/kakao/login'
    : '/api/auth/kakao/login';

export const NAVER_LOGIN_URL =
  typeof window !== 'undefined' && window.location.port === '5173'
    ? 'http://localhost:8000/auth/naver/login'
    : '/api/auth/naver/login';

export async function apiFetch<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = endpoint.startsWith('/') ? `/api${endpoint}` : `/api/${endpoint}`;

  const headers: Record<string, string> = {
    Accept: 'application/json',
    ...(options.headers as Record<string, string>),
  };

  if (!(options.body instanceof FormData) && options.body && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }

  try {
    const res = await fetch(url, {
      ...options,
      headers,
      credentials: 'include',
    });

    if (res.status === 401) {
      // Unauthorized is not a fatal modal error, simply returns 401
      throw new ApiException('UNAUTHORIZED', '로그인이 필요합니다.', 401);
    }

    if (!res.ok) {
      let errData: any = null;
      try {
        errData = await res.json();
      } catch {
        // Not a JSON error
      }

      const code = errData?.error?.code || `HTTP_${res.status}`;
      const message =
        errData?.error?.message ||
        (res.status >= 500
          ? '서버 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.'
          : '요청 처리 중 오류가 발생했습니다.');
      const analysisId = errData?.error?.analysis_id;

      if (res.status >= 500) {
        notifyError('서버 오류', message);
      }

      throw new ApiException(code, message, res.status, analysisId);
    }

    // 204 No Content
    if (res.status === 204) {
      return {} as T;
    }

    return await res.json();
  } catch (err: any) {
    if (err instanceof ApiException) {
      throw err;
    }

    // Network / connection failure
    const netMsg = '서버에 연결할 수 없습니다. 인터넷 연결 또는 서버 상태를 확인해 주세요.';
    notifyError('연결 오류', netMsg);
    throw new ApiException('NETWORK_ERROR', netMsg, 0);
  }
}

export interface ViolationTypeDto {
  code: string;
  display_name: string;
  ai_supported: boolean;
  chips: string[];
}

export interface LegalBasisDto {
  chunk_id: string;
  citation: string;
  summary: string;
}

export interface DraftReportDto {
  title: string;
  body: string;
  legal_basis: LegalBasisDto[];
  evidence_refs?: string[];
  checklist?: string[];
  report_mode?: 'single' | 'multi';
}

export interface CandidateFrameDto {
  frame_no: number;
  time: number;
}

export interface AnalysisDetailDto {
  id: string;
  violation_type: string;
  report_mode?: 'single' | 'multi';
  ai_supported: boolean;
  status: string;
  ai_status?: 'running' | 'ok' | 'unavailable' | string;
  ai_candidate?: any;
  recommended_times: number[];
  candidate_frames: CandidateFrameDto[];
  evidence_times?: number[];
  evidence_count?: number;
  evidence_mode?: 'photos4' | 'video_photos3';
  evidence_expires_at?: string | null;
  evidence_video_available?: boolean;
  draft: DraftReportDto | null;

  regenerate_left: number;
  occurred_at?: string | null;
  address_road?: string | null;
  address_jibun?: string | null;
  place_name?: string | null;
  location_lat?: number | null;
  location_lng?: number | null;
  error_code?: string | null;
  created_at?: string;
  updated_at?: string;
}

export const api = {
  getMe: () => apiFetch<User>('/me'),
  checkNickname: (value: string) =>
    apiFetch<NicknameCheckResult>(`/me/nickname/check?value=${encodeURIComponent(value)}`),
  setNickname: (nickname: string) =>
    apiFetch<User>('/me/nickname', {
      method: 'PUT',
      body: JSON.stringify({ nickname }),
    }),
  logout: () =>
    apiFetch<void>('/auth/logout', {
      method: 'POST',
    }),
  deleteAccount: () =>
    apiFetch<void>('/me', {
      method: 'DELETE',
    }),
  getViolationTypes: () => apiFetch<ViolationTypeDto[]>('/violation-types'),
  createAnalysis: (formData: FormData) =>
    apiFetch<{ analysis_id: string }>('/analyses', {
      method: 'POST',
      body: formData,
    }),
  getAnalysis: (id: string) => apiFetch<AnalysisDetailDto>(`/analyses/${id}`),
  submitInputs: (
    id: string,
    payload: {
      action: 'continue' | 'abort';
      intake?: {
        occurred_at?: string;
        location?: {
          road_address?: string | null;
          jibun_address?: string | null;
          place_name?: string | null;
          lat?: number | null;
          lng?: number | null;
        };
        plate_number?: string | null;
        extra_note?: string | null;
      };
      times?: number[];
      evidence_mode?: 'photos4' | 'video_photos3';
      report_mode?: 'single' | 'multi';
    }
  ) =>
    apiFetch<{ status: string }>(`/analyses/${id}/inputs`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  submitReview: (
    id: string,
    payload: {
      action: 'approve' | 'edit' | 'regenerate' | 'abort';
      draft?: {
        title?: string;
        body?: string;
      };
    }
  ) =>
    apiFetch<{ status: string; regenerate_left?: number; message?: string }>(`/analyses/${id}/review`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getFrameUrl: (id: string, frameNo: number) => `/api/analyses/${id}/frames/${frameNo}`,
  getEvidenceUrl: (id: string, n: number) => `/api/analyses/${id}/evidence/${n}`,
  getEvidenceZipUrl: (id: string) => `/api/analyses/${id}/evidence.zip`,
  getReports: (page: number = 1, limit: number = 10) =>
    apiFetch<ReportsResponse>(`/reports?page=${page}&limit=${limit}`),
  deleteReport: (id: string) =>
    apiFetch<{ status: string }>(`/reports/${id}`, {
      method: 'DELETE',
    }),
  getInProgressAnalysis: () =>
    apiFetch<{ analysis_id: string; status: string }>('/analyses/in-progress'),
  abortInProgressAnalysis: () =>
    apiFetch<{ status: string }>('/analyses/abort-in-progress', {
      method: 'POST',
    }),
};

export interface ReportItemDto {
  id: string;
  user_id: string;
  analysis_id: string;
  title: string;
  body: string;
  legal_basis: LegalBasisDto[];
  checklist?: string[];
  model?: string;
  prompt_version?: string;
  kb_version?: number;
  created_at: string;
  updated_at?: string;
  violation_type: string;
  occurred_at?: string | null;
  address_road?: string | null;
  address_jibun?: string | null;
  place_name?: string | null;
}

export interface ReportsResponse {
  items: ReportItemDto[];
  total: number;
  page: number;
  limit: number;
}


