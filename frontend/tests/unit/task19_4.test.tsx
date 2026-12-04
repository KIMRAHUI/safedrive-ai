/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { render, screen, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { DoneStep } from '../../src/components/analysis/DoneStep';
import { api } from '../../src/lib/api';

describe('T19-4: Evidence Mode, ZIP Download, Expiration Timer, and Emoji Removal', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  /* -------------------------------------------------------------------------- */
  /* (A) ScenesStep: Radio, Selection Limits, Notice, 150MB Handling            */
  /* -------------------------------------------------------------------------- */
  it('defaults to "photos4" mode and allows 4 selections', async () => {
    const onCompleteMock = vi.fn();

    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="ana-19-4-1"
          previewMode={true}
          onComplete={onCompleteMock}
        />
      </MemoryRouter>
    );

    const photosRadio = screen.getByRole('radio', { name: /사진 4장/i }) as HTMLInputElement;
    const videoRadio = screen.getByRole('radio', { name: /영상 1개 \+ 사진 3장/i }) as HTMLInputElement;

    expect(photosRadio.checked).toBe(true);
    expect(videoRadio.checked).toBe(false);

    // Default preview has 2 selected (5.0, 6.0)
    // Select 3rd (1.0) and 4th (1.5) using exact aria-label regex
    fireEvent.click(screen.getByRole('button', { name: /^0:01 장면/ }));
    fireEvent.click(screen.getByRole('button', { name: /^0:01\.5 장면/ }));

    // Try selecting 5th (2.0) -> warning for 4 limit
    fireEvent.click(screen.getByRole('button', { name: /^0:02 장면/ }));
    expect(screen.getByText('최대 4장까지 고를 수 있습니다. 이미 선택한 장면을 누르면 취소됩니다.')).toBeDefined();

    // Confirm submit with 4 photos
    const completeBtn = screen.getByRole('button', { name: '이 장면으로 초안 만들기' });
    fireEvent.click(completeBtn);

    expect(onCompleteMock).toHaveBeenCalledWith(expect.arrayContaining([5.0, 6.0, 1.0, 1.5]));
  });

  it('switches to video mode, shows 30min notice, trims 4th selection to 3, and passes video_photos3 to submitInputs', async () => {
    const onCompleteMock = vi.fn();
    const submitSpy = vi.spyOn(api, 'submitInputs').mockResolvedValue({ status: 'drafting' } as any);

    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="ana-19-4-2"
          previewMode={false}
          candidateFrames={[
            { frame_no: 1, time: 1.0 },
            { frame_no: 2, time: 2.0 },
            { frame_no: 3, time: 3.0 },
            { frame_no: 4, time: 4.0 },
            { frame_no: 5, time: 5.0 },
          ]}
          recommendedTimes={[1.0, 2.0]}
          onComplete={onCompleteMock}
        />
      </MemoryRouter>
    );

    // Select 4 scenes first in photos mode (1.0 and 2.0 already recommended/selected)
    fireEvent.click(screen.getByRole('button', { name: /^0:03 장면/ }));
    fireEvent.click(screen.getByRole('button', { name: /^0:04 장면/ }));

    // Switch to video mode
    const videoRadio = screen.getByRole('radio', { name: /영상 1개 \+ 사진 3장/i });
    fireEvent.click(videoRadio);

    // Check notice
    const noticeEl = screen.getByTestId('video-mode-notice');
    expect(noticeEl.textContent).toContain('사진 전용을 고르면 원본 영상은 장면 생성 뒤 바로 삭제되고');
    expect(noticeEl.textContent).toContain('안전신문고 첨부는 영상·사진 합쳐 4개까지예요.');
    // Check no emoji
    expect(noticeEl.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);

    // Trimmed alert notice
    const trimmedNotice = screen.getByTestId('mode-deselection-notice');
    expect(trimmedNotice.textContent).toContain('영상 모드에서는 사진을 최대 3장까지 선택할 수 있어 마지막 선택이 해제되었습니다.');
    expect(trimmedNotice.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);

    // Right header should display 선택 3 / 3
    expect(screen.getByText('영상 장면')).toBeDefined();

    // Confirm submit with 3 photos in video mode
    const completeBtn = screen.getByRole('button', { name: '이 장면으로 초안 만들기' });
    fireEvent.click(completeBtn);

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith('ana-19-4-2', {
        action: 'continue',
        intake: undefined,
        times: [1.0, 2.0, 3.0],
        evidence_mode: 'video_photos3',
      });
      expect(onCompleteMock).toHaveBeenCalledWith([1.0, 2.0, 3.0]);
    });
  });

  it('disables video mode and shows notice when videoFileSize exceeds 150MB', () => {
    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="ana-19-4-3"
          previewMode={true}
          videoFileSize={160 * 1024 * 1024} // 160MB
        />
      </MemoryRouter>
    );

    const videoRadio = screen.getByRole('radio', { name: /영상 1개 \+ 사진 3장/i }) as HTMLInputElement;
    expect(videoRadio.disabled).toBe(true);

    const sizeNotice = screen.getByTestId('attachment-too-large-warning');
    expect(sizeNotice.textContent).toContain('첨부 자료 용량이 150MB를 초과하여 영상 모드를 선택할 수 없습니다.');
    expect(sizeNotice.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);
  });

  /* -------------------------------------------------------------------------- */
  /* (B) DoneStep: Mode Display, Countdown, ZIP Download, and Expiry Handling   */
  /* -------------------------------------------------------------------------- */
  it('displays chosen receive mode, timer countdown, and notices without emojis', () => {
    // 20 minutes in the future
    const futureDate = new Date(Date.now() + 20 * 60 * 1000).toISOString();

    render(
      <MemoryRouter>
        <DoneStep
          analysisId="ana-19-4-done"
          evidenceCount={3}
          evidenceMode="video_photos3"
          evidenceExpiresAt={futureDate}
          title="안전지대 위반 신고"
          body="첨부한 영상과 증거1.jpg, 증거2.jpg, 증거3.jpg를 참조해 주십시오."
        />
      </MemoryRouter>
    );

    // Selected receive mode display
    const modeDisplay = screen.getByTestId('evidence-mode-display');
    expect(modeDisplay.textContent).toContain('영상 1개 + 사진 3장');
    expect(modeDisplay.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);

    // Countdown timer
    const timerEl = screen.getByTestId('countdown-timer');
    expect(timerEl.textContent).toContain('남은 보관 시간:');
    // Notice text
    expect(screen.getByText('확정 후 30분이 지나면 영상과 사진이 모두 삭제돼요. 그 전에 받아 주세요.')).toBeDefined();

    // Primary ZIP button and secondary individual button
    const zipBtn = screen.getByTestId('download-zip-button');
    expect(zipBtn).toBeDefined();
    expect(zipBtn.textContent).toBe('한 번에 받기(ZIP)');

    const indBtn = screen.getByTestId('download-individual-button');
    expect(indBtn).toBeDefined();
    expect(indBtn.textContent).toBe('내려받기 (3장)');
  });

  it('triggers ZIP download via api.getEvidenceZipUrl', async () => {
    const analysisId = 'ana-19-4-zip';
    const futureDate = new Date(Date.now() + 15 * 60 * 1000).toISOString();

    const fetchMock = vi.fn().mockResolvedValue({
      status: 200,
      ok: true,
      blob: async () => new Blob(['fake-zip-bytes'], { type: 'application/zip' }),
    });
    global.fetch = fetchMock;

    render(
      <MemoryRouter>
        <DoneStep
          analysisId={analysisId}
          evidenceCount={4}
          evidenceMode="photos4"
          evidenceExpiresAt={futureDate}
        />
      </MemoryRouter>
    );

    const modeDisplay = screen.getByTestId('evidence-mode-display');
    expect(modeDisplay.textContent).toContain('사진 4장');

    const zipBtn = screen.getByTestId('download-zip-button');
    fireEvent.click(zipBtn);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        api.getEvidenceZipUrl(analysisId),
        expect.objectContaining({ method: 'GET', credentials: 'include' })
      );
    });
  });

  it('hides download buttons and displays "보관 기간이 지났어요" when expired', () => {
    // 5 minutes in the past
    const pastDate = new Date(Date.now() - 5 * 60 * 1000).toISOString();

    render(
      <MemoryRouter>
        <DoneStep
          analysisId="ana-19-4-expired"
          evidenceCount={4}
          evidenceMode="photos4"
          evidenceExpiresAt={pastDate}
        />
      </MemoryRouter>
    );

    // Download buttons must be hidden
    expect(screen.queryByTestId('download-zip-button')).toBeNull();
    expect(screen.queryByTestId('download-individual-button')).toBeNull();

    // Expired notice displayed
    const expiredEl = screen.getByTestId('expired-notice');
    expect(expiredEl).toBeDefined();
    expect(expiredEl.textContent).toBe('보관 기간이 지났어요');
    expect(expiredEl.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);
  });

  it('transitions to expired state when ZIP download returns 410', async () => {
    const analysisId = 'ana-19-4-410';
    const futureDate = new Date(Date.now() + 10 * 1000).toISOString();

    const fetchMock = vi.fn().mockResolvedValue({
      status: 410,
      ok: false,
    });
    global.fetch = fetchMock;

    render(
      <MemoryRouter>
        <DoneStep
          analysisId={analysisId}
          evidenceCount={3}
          evidenceMode="video_photos3"
          evidenceExpiresAt={futureDate}
        />
      </MemoryRouter>
    );

    const zipBtn = screen.getByTestId('download-zip-button');
    fireEvent.click(zipBtn);

    await waitFor(() => {
      expect(screen.getByTestId('expired-notice').textContent).toBe('보관 기간이 지났어요');
      expect(screen.queryByTestId('download-zip-button')).toBeNull();
    });
  });

  it('(e) DoneStep shows guidance and changes mode label when evidenceVideoAvailable is false', () => {
    const futureDate = new Date(Date.now() + 20 * 60 * 1000).toISOString();

    render(
      <MemoryRouter>
        <DoneStep
          analysisId="ana-19-4-video-unavailable"
          evidenceCount={3}
          evidenceMode="video_photos3"
          evidenceExpiresAt={futureDate}
          evidenceVideoAvailable={false}
          title="진로변경 위반 의심 신고"
          body="첨부한 증거 사진을 확인해 주십시오."
        />
      </MemoryRouter>
    );

    // 1. Notice when video is unavailable
    const noticeEl = screen.getByTestId('video-unavailable-notice');
    expect(noticeEl).toBeDefined();
    expect(noticeEl.textContent).toContain('영상 보관 시간이 지나 영상은 받을 수 없어요. 사진과 신고서만 받을 수 있어요.');
    expect(noticeEl.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);

    // 2. Mode label should be adjusted factually
    const modeDisplay = screen.getByTestId('evidence-mode-display');
    expect(modeDisplay.textContent).toContain('사진 3장');
    expect(modeDisplay.textContent).not.toContain('영상 1개');
    expect(modeDisplay.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);
  });
});
