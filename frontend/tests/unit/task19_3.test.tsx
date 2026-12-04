/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';
import { DoneStep } from '../../src/components/analysis/DoneStep';
import { copyTextWithFallback } from '../../src/lib/clipboard';

describe('T19-3: Deadline Warning Caption, Notice Modal, and Single Copy Button', () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  /* -------------------------------------------------------------------------- */
  /* (A) Caption always visible, changes to warning on expired, doesn't block   */
  /* -------------------------------------------------------------------------- */
  it('(A) caption is always visible under question 2 and switches to warning when expired without blocking next step', async () => {
    // Reference now: 2026-10-25 12:00:00 KST
    const testNow = new Date('2026-10-25T12:00:00+09:00');

    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-19-3-a"
          initialStep={2}
          currentNow={testNow}
        />
      </MemoryRouter>
    );

    // Initial caption: standard informative guidance
    const captionEl = screen.getByTestId('deadline-caption');
    expect(captionEl).toBeDefined();
    expect(captionEl.textContent).toContain('교통위반은 위반일 다음날부터 2일 이내에 제보한 건만 처분될 수 있어요');
    expect(captionEl.textContent).toContain('2일째가 주말이면 다음 평일까지예요(공휴일은 반영하지 않아요)');

    // 1. Enter a recent date within deadline: 2026-10-24 10:00 (Saturday, deadline is Mon 10/26)
    const dateInput = screen.getByLabelText('발생 일시');
    fireEvent.change(dateInput, { target: { value: '2026-10-24T10:00' } });

    // Caption remains standard
    expect(captionEl.textContent).toContain('교통위반은 위반일 다음날부터 2일 이내에 제보한 건만 처분될 수 있어요');

    // 2. Enter an expired date: 2026-10-20 10:00 (Tuesday, deadline was Thursday 10/22)
    fireEvent.change(dateInput, { target: { value: '2026-10-20T10:00' } });

    // Caption switches to highlighted warning
    expect(captionEl.textContent).toContain('처분 가능 기간(약 10월 22일까지)이 지났을 수 있어요');
    expect(captionEl.textContent).toContain('그래도 작성은 할 수 있지만 처분이 어려울 수 있어요');
    expect(captionEl.textContent).not.toContain('⚠️');

    // 3. Ensure the user is NOT blocked and can proceed to Question 3
    const nextBtn = screen.getByRole('button', { name: '다음' });
    fireEvent.click(nextBtn);

    await waitFor(() => {
      expect(screen.getByText('어디에서 있었나요? 정확하지 않아도 그 부근을 찍어 주세요.')).toBeDefined();
      expect(screen.getByLabelText('발생 장소 (도로명 주소)')).toBeDefined();
    });
  });

  /* -------------------------------------------------------------------------- */
  /* (B) Notice modal opens once per analysis, closes, reopens via link         */
  /* -------------------------------------------------------------------------- */
  it('(B) notice modal shows on first intake entry per analysis, closes with [확인], and reopens via link', async () => {
    const analysisId = 'ana-19-3-b';

    const { unmount } = render(
      <MemoryRouter>
        <IntakeStep
          analysisId={analysisId}
          initialStep={1}
        />
      </MemoryRouter>
    );

    // Modal is opened initially
    expect(screen.getByText('교통위반 제보 안내')).toBeDefined();
    const modalContent = screen.getByTestId('notice-modal-content');
    expect(modalContent.textContent).toContain('증거주의 원칙');
    expect(modalContent.textContent).toContain('필수 기재 항목 4가지');
    expect(modalContent.textContent).toContain('사진·영상 내 일시 표시 필수');
    expect(modalContent.textContent).toContain('제보 기한 (2일 이내)');
    expect(modalContent.textContent).toContain('허위 신고 금지 및 안전운전');
    expect(modalContent.textContent).toContain('서비스 역할 및 안전신문고 직접 접수');
    expect(modalContent.textContent).not.toMatch(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u);

    // Click [확인] button to close
    const confirmBtn = screen.getByRole('button', { name: '확인' });
    fireEvent.click(confirmBtn);

    await waitFor(() => {
      expect(screen.queryByTestId('notice-modal-content')).toBeNull();
      // Flag stored in sessionStorage
      expect(sessionStorage.getItem(`sd_notice_seen_${analysisId}`)).toBe('1');
    });

    unmount();

    // Re-mount the component with the same analysisId -> modal should NOT open automatically
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId={analysisId}
          initialStep={1}
        />
      </MemoryRouter>
    );

    expect(screen.queryByTestId('notice-modal-content')).toBeNull();

    // Click "신고 안내 다시 보기" link
    const reopenBtn = screen.getByTestId('reopen-notice-modal');
    fireEvent.click(reopenBtn);

    // Modal reopens!
    expect(screen.getByTestId('notice-modal-content')).toBeDefined();
  });

  /* -------------------------------------------------------------------------- */
  /* (C) Single copy button copies "title + \n\n + body", handles edits & fallback */
  /* -------------------------------------------------------------------------- */
  it('(C) DoneStep single copy button copies "title\\n\\nbody" and shows toast', async () => {
    let copiedText = '';
    const writeTextMock = vi.fn().mockImplementation((text: string) => {
      copiedText = text;
      return Promise.resolve();
    });

    Object.assign(navigator, {
      clipboard: {
        writeText: writeTextMock,
      },
    });

    render(
      <MemoryRouter>
        <DoneStep
          title="중앙선 침범 위반 의심 차량 신고"
          body="2026년 10월 20일 세종대로 부근에서 중앙선 침범 상황을 목격하였습니다."
        />
      </MemoryRouter>
    );

    const copyBtn = screen.getByTestId('copy-draft-button-done');
    expect(copyBtn.textContent).toBe('복사');

    fireEvent.click(copyBtn);

    await waitFor(() => {
      expect(writeTextMock).toHaveBeenCalledTimes(1);
      expect(copiedText).toBe(
        '중앙선 침범 위반 의심 차량 신고\n\n2026년 10월 20일 세종대로 부근에서 중앙선 침범 상황을 목격하였습니다.'
      );
      expect(screen.getByTestId('copy-toast-done').textContent).toBe('제목과 본문을 복사했어요');
      expect(copyBtn.textContent).toBe('복사됨');
    });
  });

  it('(C) ReviewStep copy button copies user-edited title and body', async () => {
    let copiedText = '';
    const writeTextMock = vi.fn().mockImplementation((text: string) => {
      copiedText = text;
      return Promise.resolve();
    });

    Object.assign(navigator, {
      clipboard: {
        writeText: writeTextMock,
      },
    });

    render(
      <MemoryRouter>
        <ReviewStep
          draft={{
            title: '원래 제목',
            body: '원래 본문 1\n\n원래 본문 2',
          } as any}
        />
      </MemoryRouter>
    );

    // 1. Click "직접 수정"
    fireEvent.click(screen.getByRole('button', { name: '직접 수정' }));

    // 2. Edit title and body
    const titleTextarea = screen.getByLabelText('제목') as HTMLTextAreaElement;
    expect(titleTextarea.tagName).toBe('TEXTAREA');
    fireEvent.change(titleTextarea, { target: { value: '수정된 제목' } });

    const bodyTextarea = screen.getByLabelText('신고 내용') as HTMLTextAreaElement;
    fireEvent.change(bodyTextarea, { target: { value: '수정된 본문 내용' } });

    // 3. Click [복사] button
    const copyBtn = screen.getByTestId('copy-draft-button-review');
    fireEvent.click(copyBtn);

    await waitFor(() => {
      expect(writeTextMock).toHaveBeenCalledTimes(1);
      // Ensures user's latest edited text is copied!
      expect(copiedText).toBe('수정된 제목\n\n수정된 본문 내용');
      expect(screen.getByTestId('copy-toast-review').textContent).toBe('제목과 본문을 복사했어요');
    });
  });

  it('(D) ReviewStep title textarea displays value, allows editing only in edit mode, enforces 60-char limit, and prevents Enter newline', () => {
    const initialTitle = '서울특별시 중구 세종대로 110 부근 중앙선 침범 의심 신고';
    render(
      <MemoryRouter>
        <ReviewStep
          draft={{
            title: initialTitle,
            body: '본문 1\n\n본문 2',
          } as any}
        />
      </MemoryRouter>
    );

    const titleTextarea = screen.getByLabelText('제목') as HTMLTextAreaElement;
    expect(titleTextarea.tagName).toBe('TEXTAREA');
    expect(titleTextarea.id).toBe('title');
    expect(titleTextarea.value).toBe(initialTitle);
    expect(titleTextarea.maxLength).toBe(60);

    // 1. Read-only before clicking "직접 수정"
    expect(titleTextarea.readOnly).toBe(true);
    fireEvent.change(titleTextarea, { target: { value: '수정 시도' } });
    expect(titleTextarea.value).toBe(initialTitle);

    // 2. Click "직접 수정" to enable editing
    fireEvent.click(screen.getByRole('button', { name: '직접 수정' }));
    expect(titleTextarea.readOnly).toBe(false);

    // 3. Edit value normally
    fireEvent.change(titleTextarea, { target: { value: '새로운 제목입니다' } });
    expect(titleTextarea.value).toBe('새로운 제목입니다');

    // 4. Prevent Enter key from inserting a newline
    const enterEvent = new KeyboardEvent('keydown', {
      key: 'Enter',
      code: 'Enter',
      bubbles: true,
      cancelable: true,
    });
    const notCancelled = titleTextarea.dispatchEvent(enterEvent);
    expect(notCancelled).toBe(false);

    // Also strip newline if pasted via change
    fireEvent.change(titleTextarea, { target: { value: '첫째줄\n둘째줄\r\n셋째줄' } });
    expect(titleTextarea.value).toBe('첫째줄둘째줄셋째줄');
    expect(titleTextarea.value).not.toContain('\n');

    // 5. Enforce 60-character limit
    const over60 = '가'.repeat(75);
    fireEvent.change(titleTextarea, { target: { value: over60 } });
    expect(titleTextarea.value.length).toBe(60);
    expect(titleTextarea.value).toBe('가'.repeat(60));
  });

  it('(E) IntakeStep applies auto height and 260px minHeight to chat log on 390px while preserving 720px on 1280px', () => {
    const origWidth = window.innerWidth;
    try {
      window.innerWidth = 390;
      const { container, unmount } = render(
        <MemoryRouter>
          <IntakeStep previewMode={true} />
        </MemoryRouter>
      );

      const section390 = container.querySelector('section') as HTMLElement;
      const chatLog390 = container.querySelector('.sd-chatlog') as HTMLElement;
      expect(section390.style.height).toBe('auto');
      expect(section390.style.minHeight).toBe('720px');
      expect(chatLog390.style.minHeight).toBe('260px');
      unmount();

      window.innerWidth = 1280;
      const { container: container1280 } = render(
        <MemoryRouter>
          <IntakeStep previewMode={true} />
        </MemoryRouter>
      );
      const section1280 = container1280.querySelector('section') as HTMLElement;
      const chatLog1280 = container1280.querySelector('.sd-chatlog') as HTMLElement;
      expect(section1280.style.height).toBe('720px');
      expect(chatLog1280.style.minHeight).toBe('0px');
    } finally {
      window.innerWidth = origWidth;
    }
  });

  it('(C) copyTextWithFallback works with textarea execCommand when navigator.clipboard fails', async () => {
    // Force clipboard API to reject
    Object.assign(navigator, {
      clipboard: {
        writeText: vi.fn().mockRejectedValue(new Error('Clipboard denied')),
      },
    });

    let execCommandCalledWith = '';
    document.execCommand = vi.fn().mockImplementation((cmd: string) => {
      execCommandCalledWith = cmd;
      return true;
    });

    const success = await copyTextWithFallback('폴백 텍스트 테스트');
    expect(success).toBe(true);
    expect(document.execCommand).toHaveBeenCalledWith('copy');
    expect(execCommandCalledWith).toBe('copy');
  });
});
