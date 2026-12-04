/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import { AnalysisPage } from '../../src/pages/AnalysisPage';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { api } from '../../src/lib/api';
import * as kakaoMap from '../../src/lib/kakaoMap';

// Mock contexts
vi.mock('../../src/context/UploadContext', () => ({
  useUpload: () => ({ selectedFile: null }),
}));

vi.mock('../../src/context/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'u1', nickname: '안전운전123' } }),
}));

// Mock EventSource
class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  onmessage: ((ev: MessageEvent) => any) | null = null;
  onerror: ((ev: any) => any) | null = null;
  listeners: Record<string, Function[]> = {};
  closed: boolean = false;

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: Function) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(listener);
  }

  removeEventListener(type: string, listener: Function) {
    if (!this.listeners[type]) return;
    this.listeners[type] = this.listeners[type].filter((l) => l !== listener);
  }

  emit(type: string, data: any) {
    const event = { data: JSON.stringify(data) } as MessageEvent;
    if (this.listeners[type]) {
      this.listeners[type].forEach((l) => l(event));
    }
    if (type === 'message' && this.onmessage) {
      this.onmessage(event);
    }
  }

  close() {
    this.closed = true;
  }
}

describe('T14-1: SSE Reconnect & Kakao Map Tests', () => {
  beforeEach(() => {
    MockEventSource.instances = [];
    (window as any).EventSource = MockEventSource;
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  describe('1. AnalysisPage SSE Reconnect & Terminal State', () => {
    it('calls GET /analyses/{id} once on SSE error, and does NOT reconnect when terminal (completed)', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      // Initial call on mount
      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-101',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-101']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      // Flush mount promises
      await act(async () => {
        await Promise.resolve();
      });

      expect(getAnalysisSpy).toHaveBeenCalledTimes(1);
      expect(MockEventSource.instances.length).toBe(1);
      const sse = MockEventSource.instances[0];

      // Second call during reconnect returns completed (terminal)
      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-101',
        status: 'completed',
        violation_type: 'center_line',
        draft: { title: '완료 제목', body: '완료 본문', legal_basis: [] },
        evidence_frames: ['frame1.jpg'],
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      // Trigger SSE error
      act(() => {
        sse.onerror!(new Event('error'));
      });

      // sse should be closed immediately
      expect(sse.closed).toBe(true);

      // Fast forward 5000ms
      await act(async () => {
        vi.advanceTimersByTime(5000);
        await Promise.resolve();
      });

      // GET /analyses/{id} should have been called for initial load, 3s auxiliary polling, and 5s reconnect
      expect(getAnalysisSpy).toHaveBeenCalledTimes(3);

      // Status was completed, so NO new EventSource should be created
      expect(MockEventSource.instances.length).toBe(1);

      // Screen updated to done step
      expect(screen.getByText('초안을 확정했습니다')).toBeDefined();
    });

    it('closes SSE and does not reconnect when terminal event (completed) is received directly', async () => {
      vi.spyOn(api, 'getAnalysis').mockResolvedValue({
        id: 'ana-102',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-102']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await waitFor(() => {
        expect(MockEventSource.instances.length).toBe(1);
      });

      const sse = MockEventSource.instances[0];

      // Emit completed status
      act(() => {
        sse.emit('snapshot', { status: 'completed' });
      });

      expect(sse.closed).toBe(true);
      expect(screen.getByText('초안을 확정했습니다')).toBeDefined();
    });

    it('reconnects EventSource when state after 5s error is non-terminal (drafting)', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      getAnalysisSpy.mockResolvedValue({
        id: 'ana-103',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-103']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(MockEventSource.instances.length).toBe(1);
      const sse1 = MockEventSource.instances[0];

      // Trigger error
      act(() => {
        sse1.onerror!(new Event('error'));
      });

      expect(sse1.closed).toBe(true);

      // Fast forward 5000ms
      await act(async () => {
        vi.advanceTimersByTime(5000);
        await Promise.resolve();
      });

      // Second EventSource instance created
      expect(MockEventSource.instances.length).toBe(2);
      expect(MockEventSource.instances[1].closed).toBe(false);
    });

    it('(a) retries fetchAnalysis 5s after query failure and reconnects when recovered', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      const draftingData = {
        id: 'ana-201',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any;

      // Mount: success
      getAnalysisSpy.mockResolvedValue(draftingData);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-201']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(MockEventSource.instances.length).toBe(1);
      const sse1 = MockEventSource.instances[0];

      // 3s polling and 1st reconnect (5s) attempt both fail (throw error)
      getAnalysisSpy.mockRejectedValueOnce(new Error('Network error'));
      getAnalysisSpy.mockRejectedValueOnce(new Error('Network error'));


      // Trigger error
      act(() => {
        sse1.onerror!(new Event('error'));
      });
      expect(sse1.closed).toBe(true);

      // 1st retry timer (5000ms)
      await act(async () => {
        vi.advanceTimersByTime(5000);
        await Promise.resolve();
      });

      // getAnalysis was called for mount, 3s polling, and 1st retry (5s)
      expect(getAnalysisSpy).toHaveBeenCalledTimes(3);
      expect(MockEventSource.instances.length).toBe(1);

      // 2nd retry timer (another 5000ms -> total 10s: 6s, 9s polling, 10s retry)
      await act(async () => {
        vi.advanceTimersByTime(5000);
        await Promise.resolve();
      });

      // getAnalysis called for 2nd retry (succeeded) -> new SSE created
      expect(getAnalysisSpy).toHaveBeenCalledTimes(6);
      expect(MockEventSource.instances.length).toBe(2);
      expect(MockEventSource.instances[1].closed).toBe(false);
    });

    it('(b) stops retrying and displays disconnected notice when retry count exceeds 5', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      // Mount: success
      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-202',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-202']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(MockEventSource.instances.length).toBe(1);
      const sse1 = MockEventSource.instances[0];

      // All reconnection queries fail
      getAnalysisSpy.mockRejectedValue(new Error('Persistent server error'));

      // Trigger error
      act(() => {
        sse1.onerror!(new Event('error'));
      });
      expect(sse1.closed).toBe(true);

      // Run through 5 retries (5 * 5000ms = 25000ms)
      for (let i = 0; i < 5; i++) {
        await act(async () => {
          vi.advanceTimersByTime(5000);
          await Promise.resolve();
        });
      }

      // Stopped retrying, no new EventSource created
      expect(MockEventSource.instances.length).toBe(1);

      // Disconnected message displayed
      expect(screen.getByText('연결이 끊겼습니다')).toBeDefined();
      expect(screen.getByText('연결이 끊겼습니다. 새로고침해 주세요.')).toBeDefined();
    });

    it('(c) does not reconnect EventSource when fetched state is terminal (expired)', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      // Mount: drafting
      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-203',
        status: 'drafting',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-203']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(MockEventSource.instances.length).toBe(1);
      const sse1 = MockEventSource.instances[0];

      // Reconnect query returns terminal (expired)
      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-203',
        status: 'expired',
        violation_type: 'center_line',
        regenerate_left: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      // Trigger error
      act(() => {
        sse1.onerror!(new Event('error'));
      });

      await act(async () => {
        vi.advanceTimersByTime(5000);
        await Promise.resolve();
      });

      // No new EventSource created
      expect(MockEventSource.instances.length).toBe(1);
      // Expired error view displayed
      expect(
        screen.getByText('분석 유효 시간이 만료되었습니다. 처음부터 다시 작성해 주세요.')
      ).toBeDefined();
    });

    it('(d) refetches analysis when receiving frames_ready and awaiting_inputs events', async () => {
      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis');

      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-204',
        status: 'awaiting_inputs',
        violation_type: 'center_line',
        candidate_frames: [],
        recommended_times: [],
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-204']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(MockEventSource.instances.length).toBe(1);
      const sse = MockEventSource.instances[0];

      getAnalysisSpy.mockClear();

      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-204',
        status: 'awaiting_inputs',
        violation_type: 'center_line',
        candidate_frames: [{ frame_no: 1, time: 1.0 }],
        recommended_times: [],
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      // Emit frames_ready
      await act(async () => {
        sse.emit('frames_ready', { frames_count: 1 });
        await Promise.resolve();
      });

      expect(getAnalysisSpy).toHaveBeenCalledTimes(1);

      getAnalysisSpy.mockResolvedValueOnce({
        id: 'ana-204',
        status: 'awaiting_inputs',
        violation_type: 'center_line',
        candidate_frames: [{ frame_no: 1, time: 1.0 }],
        recommended_times: [1.0],
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      } as any);

      // Emit awaiting_inputs
      await act(async () => {
        sse.emit('awaiting_inputs', { recommended_times: [1.0] });
        await Promise.resolve();
      });

      expect(getAnalysisSpy).toHaveBeenCalledTimes(2);
    });
  });

  describe('2. Kakao Map & Location Search in IntakeStep', () => {
    it('searches address via kakaoMap, updates road address, and displays map container', async () => {
      const searchSpy = vi.spyOn(kakaoMap, 'searchKakaoLocation').mockResolvedValue({
        roadAddress: '서울특별시 중구 세종대로 110',
        lat: 37.5665,
        lng: 126.9780,
      });

      const renderMapSpy = vi.spyOn(kakaoMap, 'renderKakaoMap').mockResolvedValue({} as any);

      render(
        <MemoryRouter>
          <IntakeStep
            analysisId="ana-104"
            initialViolationType="center_line"
            previewMode={false}
          />
        </MemoryRouter>
      );

      // Q1 -> Q2
      fireEvent.click(screen.getByRole('button', { name: '중앙선 침범' }));

      // Q2 -> Q3
      const dateInput = screen.getByLabelText('발생 일시');
      fireEvent.change(dateInput, { target: { value: '2026-10-18T15:20' } });
      fireEvent.click(screen.getByRole('button', { name: '다음' }));

      // Q3: Location input
      const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
      fireEvent.change(locInput, { target: { value: '세종대로' } });

      const searchBtn = screen.getByRole('button', { name: '검색' });
      fireEvent.click(searchBtn);

      await waitFor(() => {
        expect(searchSpy).toHaveBeenCalledWith('세종대로');
      });

      await waitFor(() => {
        expect(locInput.value).toBe('서울특별시 중구 세종대로 110');
        expect(document.getElementById('kakao-map-container')).not.toBeNull();
      });
    });

    it('gracefully degrades to text-only input when search fails or key missing', async () => {
      vi.spyOn(kakaoMap, 'searchKakaoLocation').mockRejectedValue(
        new Error('VITE_KAKAO_JS_KEY가 설정되지 않았습니다.')
      );

      const handleComplete = vi.fn();

      render(
        <MemoryRouter>
          <IntakeStep
            analysisId="ana-105"
            initialViolationType="center_line"
            previewMode={false}
            onComplete={handleComplete}
          />
        </MemoryRouter>
      );

      // Q1 -> Q2
      fireEvent.click(screen.getByRole('button', { name: '중앙선 침범' }));

      // Q2 -> Q3
      const dateInput = screen.getByLabelText('발생 일시');
      fireEvent.change(dateInput, { target: { value: '2026-10-18T15:20' } });
      fireEvent.click(screen.getByRole('button', { name: '다음' }));

      // Q3: Location input
      const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
      fireEvent.change(locInput, { target: { value: '세종대로 110' } });

      // Click search
      const searchBtn = screen.getByRole('button', { name: '검색' });
      fireEvent.click(searchBtn);

      // Shows guide message without breaking
      await waitFor(() => {
        expect(
          screen.getByText('지도 서비스를 불러올 수 없어 텍스트로 진행합니다. 도로명 주소를 직접 입력해 주세요.')
        ).toBeDefined();
      });

      // Map container is not rendered
      expect(document.getElementById('kakao-map-container')).toBeNull();

      // User clicks [다음] with text input
      const nextBtn = screen.getByRole('button', { name: '다음' });
      fireEvent.click(nextBtn);

      // Proceeds to Q4 without error
      expect(screen.getByText('위반 차량의 번호를 알고 계신가요?')).toBeDefined();
    });
  });
});
