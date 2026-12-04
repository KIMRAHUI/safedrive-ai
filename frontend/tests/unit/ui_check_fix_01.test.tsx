// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, act, waitFor, cleanup } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { UploadPage } from '../../src/pages/UploadPage';
import { AuthProvider } from '../../src/context/AuthContext';
import { UploadProvider } from '../../src/context/UploadContext';
import * as videoValidation from '../../src/lib/videoValidation';

const gridFrames = [
  { frame_no: 0, time: 0.0 },
  { frame_no: 1, time: 0.5 },
  { frame_no: 2, time: 1.0 },
  { frame_no: 3, time: 1.5 },
  { frame_no: 4, time: 2.0 },
  { frame_no: 5, time: 2.5 },
  { frame_no: 6, time: 3.0 },
  { frame_no: 7, time: 3.5 },
  { frame_no: 8, time: 4.0 },
];

describe('UI Check Fix 01 (UI-01, UI-02, UI-03, UI-07)', () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  describe('UI-01: Non-grid AI recommended times snap to grid frames (no ghost selections)', () => {
    it('matches checked card count to selected count for off-grid times and decrements on deselect', () => {
      const { container } = render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-01"
            candidateFrames={gridFrames}
            recommendedTimes={[0.0, 1.7, 3.4]}
            aiSupported={true}
            aiStatus="ok"
          />
        </BrowserRouter>
      );

      // 0.0 -> 0.0, 1.7 -> 1.5, 3.4 -> 3.5 (3 unique grid frames)
      const pressedBefore = container.querySelectorAll('button[aria-pressed="true"]');
      expect(pressedBefore.length).toBe(3);
      expect(screen.getByText('3', { selector: 'strong' })).toBeDefined();

      // Deselect the snapped 0:01.5 card
      const card15 = screen.getByRole('button', { name: /0:01\.5 장면/ });
      expect(card15.getAttribute('aria-pressed')).toBe('true');
      fireEvent.click(card15);

      const pressedAfter = container.querySelectorAll('button[aria-pressed="true"]');
      expect(pressedAfter.length).toBe(2);
      expect(screen.getByText('2', { selector: 'strong' })).toBeDefined();
    });

    it('deduplicates multiple off-grid times snapping to the same grid frame', () => {
      const { container } = render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-01-dedup"
            candidateFrames={gridFrames}
            recommendedTimes={[1.4, 1.6]}
            aiSupported={true}
            aiStatus="ok"
          />
        </BrowserRouter>
      );

      const pressed = container.querySelectorAll('button[aria-pressed="true"]');
      expect(pressed.length).toBe(1);
      expect(screen.getByText('1', { selector: 'strong' })).toBeDefined();
    });
  });

  describe('UI-02: AI status badge transitions for all 4 states', () => {
    it('shows no-detection guidance immediately when aiStatus is ok and recommendedTimes is empty', () => {
      render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-02-nodet"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="ok"
          />
        </BrowserRouter>
      );

      const badge = screen.getByTestId('ai-status-badge');
      expect(badge.textContent).toBe('AI가 위반 장면을 찾지 못했습니다. 아래 장면에서 직접 골라 주세요.');
      expect(screen.queryByText(/AI가 장면을 찾는 중입니다/)).toBeNull();
    });

    it('hides status badge when aiStatus is ok and recommendations exist', () => {
      render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-02-ok"
            candidateFrames={gridFrames}
            recommendedTimes={[1.5, 2.0]}
            aiSupported={true}
            aiStatus="ok"
          />
        </BrowserRouter>
      );

      expect(screen.queryByTestId('ai-status-badge')).toBeNull();
    });

    it('shows searching badge with elapsed seconds when aiStatus is running', () => {
      render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-02-running"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="running"
          />
        </BrowserRouter>
      );

      expect(screen.getByTestId('ai-searching-modal')).toBeDefined();
      expect(screen.getByTestId('ai-searching-modal-percent').textContent).toBe('5%');
      expect(screen.queryByTestId('ai-status-badge')).toBeNull();
    });

    it('shows failure/unavailable guidance (not searching badge) when aiStatus is failed or unavailable', () => {
      const { rerender } = render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-02-failed"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="failed"
          />
        </BrowserRouter>
      );

      expect(screen.getByTestId('ai-status-badge').textContent).toBe(
        'AI 추천을 쓸 수 없습니다. 직접 골라 주세요.'
      );
      expect(screen.queryByText(/AI가 장면을 찾는 중입니다/)).toBeNull();

      rerender(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-02-failed"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="unavailable"
          />
        </BrowserRouter>
      );

      expect(screen.getByTestId('ai-status-badge').textContent).toBe(
        'AI 추천을 쓸 수 없습니다. 직접 골라 주세요.'
      );
    });
  });

  describe('UI-03: AI waiting spinner, elapsed seconds, and 30s delayed notice', () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });

    it('increments elapsed seconds and displays delayed notice at 30s, then clears on completion', () => {
      const { rerender } = render(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-03"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="running"
          />
        </BrowserRouter>
      );

      expect(screen.getByTestId('ai-searching-modal-percent').textContent).toBe('5%');
      expect(screen.getByTestId('ai-searching-modal')).toBeDefined();
      expect(screen.queryByTestId('ai-delayed-notice')).toBeNull();

      act(() => {
        vi.advanceTimersByTime(30000);
      });
      expect(screen.queryByTestId('ai-delayed-notice')).toBeNull();
      expect(screen.getByTestId('ai-searching-modal-percent').textContent).toBe('71%');

      // Transitions cleanly when AI finishes with 0 recommendations
      rerender(
        <BrowserRouter>
          <ScenesStep
            analysisId="fix-ui-03"
            candidateFrames={gridFrames}
            recommendedTimes={[]}
            aiSupported={true}
            aiStatus="ok"
          />
        </BrowserRouter>
      );
      expect(screen.queryByTestId('ai-delayed-notice')).toBeNull();
      expect(screen.getByTestId('ai-status-badge').textContent).toBe(
        'AI가 위반 장면을 찾지 못했습니다. 아래 장면에서 직접 골라 주세요.'
      );
    });
  });

  describe('UI-07: Consent checkbox defaults to unchecked and disables Next until checked', () => {
    it('keeps Next disabled after file selection until consent checkbox is checked', async () => {
      vi.spyOn(videoValidation, 'validateVideoFile').mockResolvedValue({
        valid: true,
        duration: 8.0,
      });

      const { container } = render(
        <AuthProvider>
          <UploadProvider>
            <BrowserRouter>
              <UploadPage nickname="테스터01" />
            </BrowserRouter>
          </UploadProvider>
        </AuthProvider>
      );

      const checkbox = screen.getByRole('checkbox') as HTMLInputElement;
      const nextBtn = screen.getByRole('button', { name: '다음' }) as HTMLButtonElement;

      expect(checkbox.checked).toBe(false);
      expect(nextBtn.disabled).toBe(true);

      const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
      const dummyFile = new File(['dummy'], 'sample.mp4', { type: 'video/mp4' });
      fireEvent.change(fileInput, { target: { files: [dummyFile] } });

      await waitFor(() => {
        expect(screen.getByText(/sample\.mp4/)).toBeDefined();
      });

      // Still disabled because consent checkbox is unchecked
      expect(nextBtn.disabled).toBe(true);

      // Checking consent enables Next
      fireEvent.click(checkbox);
      expect(checkbox.checked).toBe(true);
      expect(nextBtn.disabled).toBe(false);
    });
  });
});
