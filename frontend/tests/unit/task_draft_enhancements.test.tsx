/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import { AnalysisPage } from '../../src/pages/AnalysisPage';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { api } from '../../src/lib/api';

vi.mock('../../src/context/UploadContext', () => ({
  useUpload: () => ({ selectedFile: null }),
}));

vi.mock('../../src/context/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'u1', nickname: '사용자' } }),
}));

class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  listeners: Record<string, ((e: any) => void)[]> = {};
  onmessage: ((e: any) => void) | null = null;
  onerror: ((e: any) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(event: string, callback: (e: any) => void) {
    if (!this.listeners[event]) this.listeners[event] = [];
    this.listeners[event].push(callback);
  }

  removeEventListener(event: string, callback: (e: any) => void) {
    if (this.listeners[event]) {
      this.listeners[event] = this.listeners[event].filter((cb) => cb !== callback);
    }
  }

  emit(event: string, data: any) {
    const msg = { data: JSON.stringify(data) };
    if (this.listeners[event]) {
      this.listeners[event].forEach((cb) => cb(msg));
    }
    if (event === 'message' && this.onmessage) {
      this.onmessage(msg as any);
    }
  }

  close() {
    this.closed = true;
  }
}

describe('Draft Enhancements Tests', () => {
  const originalEventSource = global.EventSource;

  beforeEach(() => {
    MockEventSource.instances = [];
    (global as any).EventSource = MockEventSource;
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    global.EventSource = originalEventSource;
    vi.useRealTimers();
  });

  describe('1. AnalysisPage SSE awaiting_review & Refresh Button', () => {
    it('moves to review step on receiving awaiting_review SSE event', async () => {
      vi.spyOn(api, 'getAnalysis').mockResolvedValue({
        id: 'ana-001',
        status: 'drafting',
        violation_type: 'center_line',
        ai_supported: true,
        recommended_times: [5.0],
        candidate_frames: [],
        draft: null,
        regenerate_left: 1,
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-001']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(screen.getByText('신고 초안 생성 중')).toBeDefined();
      expect(MockEventSource.instances.length).toBe(1);
      const sse = MockEventSource.instances[0];

      // Emit awaiting_review event
      act(() => {
        sse.emit('awaiting_review', {
          draft: {
            title: '테스트 초안 제목',
            body: '테스트 본문 내용입니다.\n\n두번째 문단입니다.\n\n세번째 문단입니다.\n\n네번째 문단입니다.',
            legal_basis: [{ chunk_id: 'c1', citation: '도로교통법 제13조 제3항', summary: '중앙선 침범 규정' }],
          },
          regenerate_left: 1,
        });
      });

      // Should automatically transition to review step
      expect(screen.getByText('신고 작성을 돕는 초안입니다. 위반 여부와 처분은 경찰이 판단합니다. 제출 전에 내용을 확인해 주세요.')).toBeDefined();
    });

    it('shows refresh button after 20 seconds and navigates to review if draft is completed', async () => {
      vi.useFakeTimers();

      const getAnalysisSpy = vi.spyOn(api, 'getAnalysis').mockResolvedValue({
        id: 'ana-002',
        status: 'drafting',
        violation_type: 'center_line',
        ai_supported: true,
        recommended_times: [5.0],
        candidate_frames: [],
        draft: null,
        regenerate_left: 1,
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-002']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await act(async () => {
        await Promise.resolve();
      });

      // Before 20s: no refresh button
      expect(screen.queryByTestId('refresh-button')).toBeNull();

      // Advance 20 seconds
      await act(async () => {
        vi.advanceTimersByTime(20000);
        await Promise.resolve();
      });

      // Refresh button should appear
      const refreshBtn = screen.getByTestId('refresh-button');
      expect(refreshBtn).toBeDefined();
      expect(refreshBtn.textContent).toBe('새로고침');

      // Click refresh button when analysis is now awaiting_review
      getAnalysisSpy.mockResolvedValue({
        id: 'ana-002',
        status: 'awaiting_review',
        violation_type: 'center_line',
        draft: {
          title: '새로고침 완료 제목',
          body: '본문1\n\n본문2\n\n본문3\n\n본문4',
          legal_basis: [],
        },
        regenerate_left: 1,
      } as any);

      await act(async () => {
        fireEvent.click(refreshBtn);
        for (let i = 0; i < 10; i++) {
          await Promise.resolve();
        }
      });

      expect(
        screen.getByText(
          '신고 작성을 돕는 초안입니다. 위반 여부와 처분은 경찰이 판단합니다. 제출 전에 내용을 확인해 주세요.'
        )
      ).toBeDefined();
    });
  });

  describe('2. ReviewStep Multiple Legal Basis Accordions', () => {
    it('renders all legal_basis items with the first one expanded', () => {
      const draft = {
        title: '중앙선 침범 신고',
        body: '1문단\n\n2문단\n\n3문단\n\n4문단',
        legal_basis: [
          { chunk_id: 'c1', citation: '도로교통법 제13조 제3항', summary: '중앙선 통행 요지 설명 1' },
          { chunk_id: 'c2', citation: '도로교통법 제14조 제5항', summary: '진로변경 금지 요지 설명 2' },
        ],
      };

      render(
        <MemoryRouter>
          <ReviewStep
            draft={draft as any}
            violationType="center_line"
            evidenceTimes={[5.0, 6.0]}
            previewMode={true}
          />
        </MemoryRouter>
      );

      // Both citations rendered
      expect(screen.getByText('관련 조항 · 도로교통법 제13조 제3항')).toBeDefined();
      expect(screen.getByText('관련 조항 · 도로교통법 제14조 제5항')).toBeDefined();

      // First item summary visible (expanded by default)
      expect(screen.getByText('중앙선 통행 요지 설명 1')).toBeDefined();

      // Second item summary initially hidden
      expect(screen.queryByText('진로변경 금지 요지 설명 2')).toBeNull();

      // Click second item accordion button to expand
      const secondBtn = screen.getByText('관련 조항 · 도로교통법 제14조 제5항');
      fireEvent.click(secondBtn);

      // Now second summary is visible
      expect(screen.getByText('진로변경 금지 요지 설명 2')).toBeDefined();
    });
  });

  describe('3. ScenesStep Recommendation Guidance Text', () => {
    it('shows "AI가 찾은 장면은 미리 골라 두었고…" when AI recommendation is selected', () => {
      render(
        <MemoryRouter>
          <ScenesStep
            candidateFrames={[
              { frame_no: 1, time: 5.0 },
              { frame_no: 2, time: 6.0 },
            ]}
            recommendedTimes={[5.0]}
            aiSupported={true}
            previewMode={true}
          />
        </MemoryRouter>
      );

      expect(
        screen.getByText(
          '최대 4장까지 고를 수 있습니다. AI가 찾은 장면은 미리 골라 두었고, 눌러서 바꿀 수 있습니다.'
        )
      ).toBeDefined();
    });

    it('shows "장면을 직접 골라 주세요." when AI recommendations are empty or unselected', () => {
      render(
        <MemoryRouter>
          <ScenesStep
            candidateFrames={[
              { frame_no: 1, time: 1.0 },
              { frame_no: 2, time: 2.0 },
            ]}
            recommendedTimes={[]}
            aiSupported={true}
            previewMode={false}
          />
        </MemoryRouter>
      );

      expect(
        screen.getByText('최대 4장까지 고를 수 있습니다. 장면을 직접 골라 주세요.')
      ).toBeDefined();
    });
  });
});
