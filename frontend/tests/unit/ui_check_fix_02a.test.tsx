// @vitest-environment jsdom
import React, { useEffect } from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { IntakeStep, formatKoreanSummaryDateTime } from '../../src/components/analysis/IntakeStep';
import { DoneStep } from '../../src/components/analysis/DoneStep';
import { UploadPage } from '../../src/pages/UploadPage';
import { AnalysisPage } from '../../src/pages/AnalysisPage';
import { AuthContext } from '../../src/context/AuthContext';
import { UploadProvider, useUpload } from '../../src/context/UploadContext';
import { api } from '../../src/lib/api';

const SeededAnalysisRoute: React.FC<{ file: File }> = ({ file }) => {
  const { selectedFile, setSelectedFile } = useUpload();
  useEffect(() => {
    if (!selectedFile) {
      setSelectedFile(file, 5);
    }
  }, [selectedFile, setSelectedFile, file]);
  if (!selectedFile) return null;
  return <AnalysisPage />;
};

describe('UI Check 2nd Round-A Regression Tests', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it('① prevents AnalysisPage from reverting scenes step back to intake when status=running arrives via frames_ready', async () => {
    let eventSourceInstance: any = null;
    class MockEventSource {
      listeners: Record<string, Function[]> = {};
      close = vi.fn();
      constructor(_url: string) {
        eventSourceInstance = this;
      }
      addEventListener(type: string, cb: Function) {
        this.listeners[type] = this.listeners[type] || [];
        this.listeners[type].push(cb);
      }
      emit(type: string, data: any) {
        (this.listeners[type] || []).forEach((cb) => cb({ data: JSON.stringify(data) }));
      }
    }
    (globalThis as any).EventSource = MockEventSource;

    vi.spyOn(api, 'getViolationTypes').mockResolvedValue([
      { code: 'center_line', display_name: '중앙선 침범', ai_supported: true, chips: [] },
    ]);
    vi.spyOn(api, 'createAnalysis').mockResolvedValue({ analysis_id: 'a-race-1' } as any);
    vi.spyOn(api, 'getAnalysis').mockResolvedValue({
      analysis_id: 'a-race-1',
      status: 'running',
      violation_type: 'center_line',
      ai_supported: true,
      candidate_frames: [{ frame_no: 0, time: 0.0 }],
      recommended_times: [],
      report_mode: 'single',
    } as any);

    const mockFile = new File(['dummy'], 'test.mp4', { type: 'video/mp4' });
    render(
      <AuthContext.Provider
        value={{
          user: { id: 'u1', provider: 'kakao', nickname: '테스터', daily_remaining: 9 },
          isLoading: false,
          setUser: vi.fn(),
          refreshUser: vi.fn().mockResolvedValue(null),
          logout: vi.fn(),
        }}
      >
        <UploadProvider>
          <MemoryRouter initialEntries={['/analyses/new']}>
            <Routes>
              <Route path="/analyses/new" element={<SeededAnalysisRoute file={mockFile} />} />
              <Route path="/" element={<div>home</div>} />
            </Routes>
          </MemoryRouter>
        </UploadProvider>
      </AuthContext.Provider>
    );

    // Step 1: select violation type -> creates analysis and moves to step 2
    fireEvent.click(await screen.findByRole('button', { name: /중앙선 침범/ }));
    // Step 2: datetime
    const dtInput = await screen.findByLabelText(/발생 일시/);
    fireEvent.change(dtInput, { target: { value: '2026-12-01T08:30' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));
    // Step 3: location
    const locInput = await screen.findByPlaceholderText('도로명 주소를 입력해 주세요');
    fireEvent.change(locInput, { target: { value: '서울시청 인근' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));
    // Step 4: plate unknown
    fireEvent.click(await screen.findByRole('button', { name: '모르겠어요' }));
    // Step 5: submit extra note -> transitions to ScenesStep
    fireEvent.click(await screen.findByRole('button', { name: '없어요' }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: '이 장면으로 초안 만들기' })).toBeDefined();
    });

    // Now simulate frames_ready SSE arriving while backend getAnalysis still returns status: 'running'
    expect(eventSourceInstance).not.toBeNull();
    await act(async () => {
      eventSourceInstance.emit('frames_ready', { candidate_frames: [{ frame_no: 0, time: 0.0 }] });
    });

    // Must remain on ScenesStep, NOT revert to IntakeStep!
    expect(screen.getByRole('button', { name: '이 장면으로 초안 만들기' })).toBeDefined();
    expect(screen.queryByText('어떤 위반이었나요?')).toBeNull();
  });

  it('③ UI-05: IntakeStep has no pre-selected violation type and summary shows "-" until user selects one', () => {
    render(
      <MemoryRouter>
        <IntakeStep
          videoFile={new File(['x'], 'v.mp4', { type: 'video/mp4' })}
          violationTypes={[
            { code: 'center_line', display_name: '중앙선 침범', ai_supported: true, chips: [] },
            { code: 'lane_change', display_name: '진로변경 위반', ai_supported: true, chips: [] },
          ]}
        />
      </MemoryRouter>
    );

    const centerBtn = screen.getByRole('button', { name: /중앙선 침범/ });
    expect(centerBtn.getAttribute('aria-pressed')).not.toBe('true');
    expect(centerBtn.style.background).not.toBe('rgb(236, 242, 254)');
    expect(screen.getByText('위반 유형을 먼저 선택해 주세요')).toBeDefined();
    const dt = screen.getByText('유형');
    expect(dt.nextElementSibling?.textContent).toBe('-');
  });

  it('④ UI-06: UploadPage shows dynamic daily_remaining, blocks Next at 0, and avoids fake number on fetch failure', async () => {
    const refresh9 = vi.fn().mockResolvedValue({ id: 'u1', provider: 'kakao', nickname: '테스터', daily_remaining: 9 });
    const { rerender } = render(
      <AuthContext.Provider
        value={{
          user: { id: 'u1', provider: 'kakao', nickname: '테스터', daily_remaining: 9 },
          isLoading: false,
          setUser: vi.fn(),
          refreshUser: refresh9,
          logout: vi.fn(),
        }}
      >
        <UploadProvider>
          <MemoryRouter>
            <UploadPage />
          </MemoryRouter>
        </UploadProvider>
      </AuthContext.Provider>
    );

    expect(refresh9).toHaveBeenCalled();
    expect(screen.getByTestId('remaining-analysis-info').textContent).toContain('9회');

    rerender(
      <AuthContext.Provider
        value={{
          user: { id: 'u1', provider: 'kakao', nickname: '테스터', daily_remaining: 0 },
          isLoading: false,
          setUser: vi.fn(),
          refreshUser: vi.fn().mockResolvedValue(null),
          logout: vi.fn(),
        }}
      >
        <UploadProvider>
          <MemoryRouter>
            <UploadPage />
          </MemoryRouter>
        </UploadProvider>
      </AuthContext.Provider>
    );
    expect(screen.getByTestId('remaining-analysis-info').textContent).toContain('0회');
    expect((screen.getByRole('button', { name: '다음' }) as HTMLButtonElement).disabled).toBe(true);

    rerender(
      <AuthContext.Provider
        value={{
          user: { id: 'u1', provider: 'kakao', nickname: '테스터' },
          isLoading: false,
          setUser: vi.fn(),
          refreshUser: vi.fn().mockResolvedValue(null),
          logout: vi.fn(),
        }}
      >
        <UploadProvider>
          <MemoryRouter>
            <UploadPage />
          </MemoryRouter>
        </UploadProvider>
      </AuthContext.Provider>
    );
    const failText = screen.getByTestId('remaining-analysis-info').textContent || '';
    expect(failText).toContain('확인할 수 없습니다');
    expect(failText).not.toContain('10회');
  });

  it('⑤ UI-08: hides "영상을 확인하고 있습니다" spinner when 409 ANALYSIS_IN_PROGRESS occurs', async () => {
    const err409: any = new Error('이미 진행 중인 분석이 있습니다.');
    err409.status = 409;
    err409.code = 'ANALYSIS_IN_PROGRESS';
    err409.analysisId = 'prev-123';
    vi.spyOn(api, 'createAnalysis').mockRejectedValue(err409);

    render(
      <MemoryRouter>
        <IntakeStep
          videoFile={new File(['x'], 'v.mp4', { type: 'video/mp4' })}
          violationTypes={[
            { code: 'center_line', display_name: '중앙선 침범', ai_supported: true, chips: [] },
          ]}
        />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: /중앙선 침범/ }));
    await waitFor(() => {
      expect(screen.getByText('진행 중인 분석이 있어 대기 중입니다')).toBeDefined();
    });
    expect(screen.queryByText('영상을 확인하고 있습니다')).toBeNull();
  });

  it('⑥ & ⑦ UI-10 & retention: Korean datetime format, no "인근 부근" duplicate, consistent DoneStep count and photos4 copy', () => {
    expect(formatKoreanSummaryDateTime('2026-12-01T08:30')).toBe('2026.12.01 08:30');

    render(
      <MemoryRouter>
        <IntakeStep
          initialStep={3}
          initialViolationType="center_line"
          initialIntake={{
            occurred_at: '2026-12-01T08:30',
            location: { road_address: '서울시청 인근' },
          }}
        />
      </MemoryRouter>
    );
    expect(screen.getAllByText('2026.12.01 08:30').length).toBeGreaterThanOrEqual(1);
    const locInput = screen.getByPlaceholderText('도로명 주소를 입력해 주세요') as HTMLInputElement;
    fireEvent.change(locInput, { target: { value: '서울시청 인근' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));
    expect(screen.queryByText('서울시청 인근 부근')).toBeNull();
    expect(screen.getAllByText('서울시청 인근').length).toBeGreaterThanOrEqual(1);

    render(
      <MemoryRouter>
        <DoneStep
          analysisId="done-1"
          evidenceCount={3}
          evidenceMode="photos4"
          title="제목"
          body="본문"
        />
      </MemoryRouter>
    );
    expect(screen.getByTestId('evidence-mode-display').textContent).toContain('사진 3장');
    expect(screen.queryByText('신고에 첨부할 사진 3장')).toBeNull();
    expect(screen.queryByText('확정 후 30분이 지나면 영상과 사진이 모두 삭제돼요. 그 전에 받아 주세요.')).toBeNull();
  });
});
