/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';
import { AnalysisPage } from '../../src/pages/AnalysisPage';
import { api, ApiException } from '../../src/lib/api';

vi.mock('../../src/context/UploadContext', () => ({
  useUpload: () => ({ selectedFile: null }),
}));

vi.mock('../../src/context/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'u1', nickname: '사용자' } }),
}));

describe('Task: Video Delay Defense & Input Validation & Previous Buttons', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  describe('(g) & (h) 409 ANALYSIS_RUNNING auto-retry and 150s retry button', () => {
    it('shows waiting banner on 409 and auto-retries every 3 seconds until success', async () => {
      vi.useFakeTimers();

      let callCount = 0;
      const submitSpy = vi.spyOn(api, 'submitInputs').mockImplementation(async () => {
        callCount++;
        if (callCount < 3) {
          throw new ApiException('ANALYSIS_RUNNING', 'AI 영상 분석이 아직 진행 중입니다.', 409);
        }
        return { status: 'drafting' };
      });

      const onCompleteMock = vi.fn();

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-test-409"
            candidateFrames={[{ frame_no: 1, time: 5.0 }]}
            recommendedTimes={[5.0]}
            aiSupported={true}
            onComplete={onCompleteMock}
          />
        </MemoryRouter>
      );

      const submitBtn = screen.getByText('이 장면으로 초안 만들기');
      await act(async () => {
        fireEvent.click(submitBtn);
        await Promise.resolve();
      });

      expect(submitSpy).toHaveBeenCalledTimes(1);

      // Should show waiting banner without error words
      expect(
        screen.getByText(/AI 분석이 끝나는 대로 자동으로 이어서 진행합니다/)
      ).toBeDefined();

      // Advance 3 seconds -> retry 1 (callCount = 2, still 409)
      await act(async () => {
        vi.advanceTimersByTime(3000);
        await Promise.resolve();
      });
      expect(submitSpy).toHaveBeenCalledTimes(2);
      expect(onCompleteMock).not.toHaveBeenCalled();

      // Advance 3 seconds -> retry 2 (callCount = 3, succeeds)
      await act(async () => {
        vi.advanceTimersByTime(3000);
        await Promise.resolve();
      });
      expect(submitSpy).toHaveBeenCalledTimes(3);
      expect(onCompleteMock).toHaveBeenCalledWith([5.0]);
    });

    it('shows "다시 시도" button after 150 seconds without error words', async () => {
      vi.useFakeTimers();

      vi.spyOn(api, 'submitInputs').mockRejectedValue(
        new ApiException('ANALYSIS_RUNNING', 'AI 영상 분석 진행 중', 409)
      );

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-test-150s"
            candidateFrames={[{ frame_no: 1, time: 5.0 }]}
            recommendedTimes={[5.0]}
            aiSupported={true}
          />
        </MemoryRouter>
      );

      const submitBtn = screen.getByText('이 장면으로 초안 만들기');
      await act(async () => {
        fireEvent.click(submitBtn);
        await Promise.resolve();
      });

      // Advance 150 seconds
      await act(async () => {
        vi.advanceTimersByTime(150000);
        await Promise.resolve();
      });

      const retryBtn = screen.getByTestId('retry-submit-button');
      expect(retryBtn).toBeDefined();
      expect(retryBtn.textContent).toBe('다시 시도');
    });
  });

  describe('(i) ai_status unavailable badge', () => {
    it('shows "AI 추천을 쓸 수 없습니다. 직접 골라 주세요." when aiStatus is unavailable', () => {
      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-unavailable"
            candidateFrames={[{ frame_no: 1, time: 1.0 }, { frame_no: 2, time: 2.0 }]}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="unavailable"
          />
        </MemoryRouter>
      );

      const badge = screen.getByTestId('ai-status-badge');
      expect(badge.textContent).toBe('AI 추천을 쓸 수 없습니다. 직접 골라 주세요.');
    });
  });

  describe('(j) Occurred At real-time validation and blocking [다음]', () => {
    it('shows error on future datetime and blocks next step', () => {
      render(
        <MemoryRouter>
          <IntakeStep
            analysisId="ana-occurred"
            previewMode={false}
            initialViolationType="center_line"
          />
        </MemoryRouter>
      );

      // Advance from Q1 to Q2
      fireEvent.click(screen.getByRole('button', { name: '중앙선 침범' }));

      const dateInput = screen.getByLabelText('발생 일시');
      expect(dateInput).toBeDefined();

      // Enter future datetime (+1 hour local)
      const d = new Date(Date.now() + 60 * 60 * 1000);
      const future = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
      fireEvent.change(dateInput, { target: { value: future } });

      expect(screen.getByTestId('occurred-at-error').textContent).toBe(
        '현재보다 이후 시각은 입력할 수 없습니다.'
      );

      // Click next
      const nextBtn = screen.getByText('다음');
      fireEvent.click(nextBtn);

      // Should remain at step 2, not navigate to step 3 (road address)
      expect(screen.queryByLabelText('발생 장소 (도로명 주소)')).toBeNull();
    });

    it('shows error on datetime older than 1 year and blocks next step', () => {
      render(
        <MemoryRouter>
          <IntakeStep
            analysisId="ana-occurred-past"
            previewMode={false}
            initialViolationType="center_line"
          />
        </MemoryRouter>
      );

      fireEvent.click(screen.getByRole('button', { name: '중앙선 침범' }));

      const dateInput = screen.getByLabelText('발생 일시');
      // Enter date 2 years ago
      const past = new Date(Date.now() - 730 * 24 * 60 * 60 * 1000).toISOString().slice(0, 16);
      fireEvent.change(dateInput, { target: { value: past } });

      expect(screen.getByTestId('occurred-at-error').textContent).toBe('올바른 일시를 입력해 주세요.');

      const nextBtn = screen.getByText('다음');
      fireEvent.click(nextBtn);

      expect(screen.queryByLabelText('발생 장소 (도로명 주소)')).toBeNull();
    });
  });

  describe('(k) Intake Previous button pops chat message and preserves answers', () => {
    it('goes back to previous question on clicking 이전 and removes chat message pair', () => {
      render(
        <MemoryRouter>
          <IntakeStep
            analysisId="ana-prev"
            previewMode={false}
            initialViolationType="center_line"
          />
        </MemoryRouter>
      );

      fireEvent.click(screen.getByRole('button', { name: '중앙선 침범' }));

      // Currently at step 2 (occurred_at)
      const dateInput = screen.getByLabelText('발생 일시');
      const validDate = new Date(Date.now() - 3600000).toISOString().slice(0, 16);
      fireEvent.change(dateInput, { target: { value: validDate } });

      fireEvent.click(screen.getByText('다음'));

      // Now at step 3 (location)
      expect(screen.getByLabelText('발생 장소 (도로명 주소)')).toBeDefined();

      // Click 이전
      const prevBtn = screen.getByText('이전');
      fireEvent.click(prevBtn);

      // Back at step 2
      expect(screen.getByLabelText('발생 일시')).toBeDefined();
      expect((screen.getByLabelText('발생 일시') as HTMLInputElement).value).toBe(validDate);
    });
  });

  describe('(l) ScenesStep -> Intake return and state preservation', () => {
    it('calls onBackToIntake when clicking 이전(문진 수정) button', () => {
      const onBackMock = vi.fn();

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-back"
            candidateFrames={[{ frame_no: 1, time: 5.0 }]}
            recommendedTimes={[5.0]}
            onBackToIntake={onBackMock}
          />
        </MemoryRouter>
      );

      const backBtn = screen.getByTestId('back-to-intake-button');
      expect(backBtn).toBeDefined();
      fireEvent.click(backBtn);

      expect(onBackMock).toHaveBeenCalledTimes(1);
    });
  });

  describe('(n) INVALID_STATUS recovers to matching screen', () => {
    it('triggers onRecoverStatus on 409 INVALID_STATUS', async () => {
      const onRecoverMock = vi.fn();
      vi.spyOn(api, 'submitInputs').mockRejectedValue(
        new ApiException('INVALID_STATUS', '문진 입력을 기다리는 상태가 아닙니다.', 409)
      );

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-invalid-status"
            candidateFrames={[{ frame_no: 1, time: 5.0 }]}
            recommendedTimes={[5.0]}
            onRecoverStatus={onRecoverMock}
          />
        </MemoryRouter>
      );

      const submitBtn = screen.getByText('이 장면으로 초안 만들기');
      await act(async () => {
        fireEvent.click(submitBtn);
        await Promise.resolve();
      });

      expect(onRecoverMock).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/현재 상태와 일치하지 않아 화면을 최신 상태로 이동합니다/)).toBeDefined();
    });
  });

  describe('(c) ReviewStep has no "장면 바꾸기" and has inline restart confirmation with abort', () => {
    it('does NOT have "장면 바꾸기" and aborts and redirects on confirm', async () => {
      const abortSpy = vi.spyOn(api, 'submitReview').mockResolvedValue({ status: 'aborted' });
      const onAbortMock = vi.fn();

      render(
        <MemoryRouter>
          <ReviewStep
            analysisId="ana-rev-test"
            previewMode={false}
            draft={{
              title: '신고 초안 제목',
              body: '신고 내용 본문입니다.',
              legal_basis: [],
            }}
            evidenceTimes={[5.0]}
            onAbort={onAbortMock}
          />
        </MemoryRouter>
      );

      // 1. "장면 바꾸기" must NOT exist
      expect(screen.queryByText('장면 바꾸기')).toBeNull();

      // 2. Guide text & button exist
      expect(screen.getByText('장면을 바꾸려면 처음부터 다시 작성해 주세요')).toBeDefined();
      const restartBtn = screen.getByTestId('restart-analysis-button');
      expect(restartBtn).toBeDefined();

      // 3. Click restart button -> shows inline confirmation box
      fireEvent.click(restartBtn);
      expect(screen.getByText('지금까지 작성한 내용이 사라집니다. 계속할까요?')).toBeDefined();
      const continueBtn = screen.getByTestId('restart-confirm-continue');
      const cancelBtn = screen.getByTestId('restart-confirm-cancel');

      // 4. Click cancel -> returns to normal state
      fireEvent.click(cancelBtn);
      expect(screen.queryByText('지금까지 작성한 내용이 사라집니다. 계속할까요?')).toBeNull();
      expect(screen.getByTestId('restart-analysis-button')).toBeDefined();

      // 5. Click restart again -> click continue -> calls abort and onAbort
      fireEvent.click(screen.getByTestId('restart-analysis-button'));
      await act(async () => {
        fireEvent.click(screen.getByTestId('restart-confirm-continue'));
        await Promise.resolve();
      });

      expect(abortSpy).toHaveBeenCalledWith('ana-rev-test', { action: 'abort' });
      expect(onAbortMock).toHaveBeenCalledTimes(1);
    });
  });

  describe('(d) StrictMode single retry call and intake error recovery', () => {
    it('retries exactly once per 3s interval when wrapped in StrictMode', async () => {
      vi.useFakeTimers();

      const submitSpy = vi.spyOn(api, 'submitInputs').mockRejectedValue(
        new ApiException('ANALYSIS_RUNNING', 'AI 영상 분석 진행 중', 409)
      );

      render(
        <React.StrictMode>
          <MemoryRouter>
            <ScenesStep
              analysisId="ana-strict-mode"
              candidateFrames={[{ frame_no: 1, time: 5.0 }]}
              recommendedTimes={[5.0]}
              aiSupported={true}
            />
          </MemoryRouter>
        </React.StrictMode>
      );

      const submitBtn = screen.getByText('이 장면으로 초안 만들기');
      await act(async () => {
        fireEvent.click(submitBtn);
        await Promise.resolve();
      });

      // Initial call
      expect(submitSpy).toHaveBeenCalledTimes(1);

      // Advance 3s -> exactly 2 calls (initial + 1 retry, NOT duplicated by StrictMode)
      await act(async () => {
        vi.advanceTimersByTime(3000);
        await Promise.resolve();
      });
      expect(submitSpy).toHaveBeenCalledTimes(2);

      // Advance 3s -> exactly 3 calls
      await act(async () => {
        vi.advanceTimersByTime(3000);
        await Promise.resolve();
      });
      expect(submitSpy).toHaveBeenCalledTimes(3);
    });

    it('returns to matching intake step on server intake validation 400 errors', async () => {
      const onBackMock = vi.fn();

      vi.spyOn(api, 'submitInputs').mockRejectedValue(
        new ApiException('LOCATION_TOO_LONG', '발생 장소는 100자 이하로 입력해 주세요.', 400)
      );

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-loc-err"
            candidateFrames={[{ frame_no: 1, time: 5.0 }]}
            recommendedTimes={[5.0]}
            onBackToIntake={onBackMock}
          />
        </MemoryRouter>
      );

      const submitBtn = screen.getByText('이 장면으로 초안 만들기');
      await act(async () => {
        fireEvent.click(submitBtn);
        await Promise.resolve();
      });

      // Step 3 is location
      expect(onBackMock).toHaveBeenCalledWith(3, '발생 장소는 100자 이하로 입력해 주세요.');
    });
  });

  describe('Candidate Frames format validation and undefined guard (c)', () => {
    it('ScenesStep filters out malformed frames lacking numeric frame_no and prevents key warnings & undefined frame requests', () => {
      const consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
      const getFrameUrlSpy = vi.spyOn(api, 'getFrameUrl');

      // Candidate frames with raw backend format (index, path, t_sec) or missing frame_no
      const malformedFrames = [
        { index: 1, path: '/server/path/frame_1.jpg', t_sec: 1.0 } as any,
        { frame_no: 2, time: 2.0 },
        { frame_no: 'invalid' as any, time: 3.0 },
        { time: 4.0 } as any,
      ];

      render(
        <MemoryRouter>
          <ScenesStep
            analysisId="ana-test-frames-guard"
            candidateFrames={malformedFrames}
            recommendedTimes={[2.0]}
            aiSupported={true}
          />
        </MemoryRouter>
      );

      // Only frame_no: 2 should be rendered as a thumbnail button
      const frameButtons = screen.getAllByRole('button', { name: /^\d+:\d{2} 장면/ });
      expect(frameButtons).toHaveLength(1);
      expect(frameButtons[0].getAttribute('aria-label')).toContain('0:02');

      // The malformed items (t=1.0, 3.0, 4.0) must NOT be rendered
      expect(screen.queryByLabelText(/0:01 장면/)).toBeNull();
      expect(screen.queryByLabelText(/0:03 장면/)).toBeNull();
      expect(screen.queryByLabelText(/0:04 장면/)).toBeNull();

      // api.getFrameUrl should only be called with numeric frame_no, never undefined
      for (const call of getFrameUrlSpy.mock.calls) {
        expect(typeof call[1]).toBe('number');
        expect(isNaN(call[1])).toBe(false);
      }

      // No React unique key warnings should be logged
      const keyWarnings = consoleErrorSpy.mock.calls.filter((args) =>
        args.some((arg) => typeof arg === 'string' && arg.includes('Each child in a list should have a unique "key" prop'))
      );
      expect(keyWarnings).toHaveLength(0);

      consoleErrorSpy.mockRestore();
    });

    it('AnalysisPage ignores malformed candidate_frames from awaiting_inputs event and relies on fetchAnalysis', async () => {
      let sseInstance: any = null;
      class TestEventSource {
        url: string;
        listeners: Record<string, Function[]> = {};
        constructor(url: string) {
          this.url = url;
          sseInstance = this;
        }
        addEventListener(type: string, listener: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(listener);
        }
        removeEventListener(type: string, listener: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((l) => l !== listener);
          }
        }
        close() {}
      }
      vi.stubGlobal('EventSource', TestEventSource);

      const fetchSpy = vi.spyOn(api, 'getAnalysis').mockResolvedValue({
        id: 'ana-test-event-guard',
        status: 'awaiting_inputs',
        violation_type: 'lane_change',
        candidate_frames: [{ frame_no: 1, time: 2.5 }],
        recommended_times: [2.5],
        occurred_at: '2026-10-20T10:00:00Z',
        regenerate_left: 1,
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-test-event-guard']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      await waitFor(() => {
        expect(fetchSpy).toHaveBeenCalled();
      });

      // Emit awaiting_inputs with raw backend frames (missing frame_no/time or with path/index)
      act(() => {
        if (sseInstance && sseInstance.listeners['awaiting_inputs']) {
          sseInstance.listeners['awaiting_inputs'].forEach((l: Function) =>
            l({
              data: JSON.stringify({
                candidate_frames: [
                  { index: 1, path: '/tmp/leak.jpg', t_sec: 1.0 },
                  { index: 2, path: '/tmp/leak2.jpg', t_sec: 2.0 },
                ],
                recommended_times: [1.0],
              }),
            })
          );
        }
      });

      // fetchAnalysis should be called to fetch clean data
      expect(fetchSpy).toHaveBeenCalledTimes(2);

      // State should not have the raw leak path
      const img = screen.queryByRole('img');
      if (img) {
        expect(img.getAttribute('src')).not.toContain('/tmp/leak');
      }

      vi.unstubAllGlobals();
    });
  });
});
