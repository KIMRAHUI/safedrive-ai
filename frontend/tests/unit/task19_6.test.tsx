/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';

describe('T19-6: Occurred-at Notice Caption', () => {
  const EMOJI_REGEX = /[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u;

  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('renders occurred-at notice caption under datetime question with exact text and no emoji', () => {
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-19-6-1"
          initialStep={2}
        />
      </MemoryRouter>
    );

    const noticeCaption = screen.getByTestId('occurred-at-notice-caption');
    expect(noticeCaption).toBeDefined();
    expect(noticeCaption.textContent).toBe(
      '블랙박스 화면에 찍힌 시각과 같게 입력해 주세요. 증거 사진에 입력한 일시가 표시돼요.'
    );
    expect(EMOJI_REGEX.test(noticeCaption.textContent || '')).toBe(false);
  });

  it('displays both deadline caption and occurred-at notice caption simultaneously without collision', () => {
    const testNow = new Date('2026-10-25T12:00:00+09:00');

    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-19-6-2"
          initialStep={2}
          currentNow={testNow}
        />
      </MemoryRouter>
    );

    const deadlineCaption = screen.getByTestId('deadline-caption');
    const noticeCaption = screen.getByTestId('occurred-at-notice-caption');

    expect(deadlineCaption).toBeDefined();
    expect(noticeCaption).toBeDefined();
    expect(deadlineCaption.textContent).toContain('교통위반은 위반일 다음날부터 2일 이내');
    expect(noticeCaption.textContent).toContain('블랙박스 화면에 찍힌 시각과 같게 입력해 주세요');

    // Also check when deadline warning triggers
    const dateInput = screen.getByLabelText('발생 일시');
    fireEvent.change(dateInput, { target: { value: '2026-10-20T10:00' } });

    expect(deadlineCaption.textContent).toContain('처분 가능 기간(약 10월 22일까지)이 지났을 수 있어요');
    expect(noticeCaption.textContent).toBe(
      '블랙박스 화면에 찍힌 시각과 같게 입력해 주세요. 증거 사진에 입력한 일시가 표시돼요.'
    );
  });

  it('does not block input and allows proceeding to the next step', async () => {
    const testNow = new Date('2026-10-25T12:00:00+09:00');

    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-19-6-3"
          initialStep={2}
          currentNow={testNow}
        />
      </MemoryRouter>
    );

    const dateInput = screen.getByLabelText('발생 일시');
    fireEvent.change(dateInput, { target: { value: '2026-10-20T10:00' } });

    const nextBtn = screen.getByRole('button', { name: '다음' });
    fireEvent.click(nextBtn);

    await waitFor(() => {
      expect(screen.getByText('어디에서 있었나요? 정확하지 않아도 그 부근을 찍어 주세요.')).toBeDefined();
      expect(screen.getByLabelText('발생 장소 (도로명 주소)')).toBeDefined();
    });
  });

  it('displays occurred-at notice caption regardless of violation mode (single vs multi-violation)', () => {
    // Multi-violation mode initial state
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-19-6-4"
          initialStep={2}
          initialData={{
            violation_type: 'other',
            report_mode: 'multi',
          } as any}
        />
      </MemoryRouter>
    );

    const noticeCaption = screen.getByTestId('occurred-at-notice-caption');
    expect(noticeCaption).toBeDefined();
    expect(noticeCaption.textContent).toContain('블랙박스 화면에 찍힌 시각과 같게 입력해 주세요');
  });
});
