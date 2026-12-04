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
import { api } from '../../src/lib/api';

describe('T19-5: Multi-violation Report Feature', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  const EMOJI_REGEX = /[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u;

  it('renders "복합 위반 신고" button alongside "그 밖의 위반" and shows description caption', () => {
    render(
      <MemoryRouter>
        <IntakeStep previewMode={true} initialStep={1} />
      </MemoryRouter>
    );

    const otherBtn = screen.getByText('그 밖의 위반');
    const multiBtn = screen.getByRole('button', { name: '복합 위반 신고' });
    const caption = screen.getByTestId('multi-violation-caption');

    expect(otherBtn).toBeDefined();
    expect(multiBtn).toBeDefined();
    expect(caption.textContent).toContain('위반이 여러 개이거나 위 목록에 없는 경우, 설명을 바탕으로 관련 조문을 찾아드려요.');

    // 이모지 부재 검증
    expect(EMOJI_REGEX.test(multiBtn.textContent || '')).toBe(false);
    expect(EMOJI_REGEX.test(caption.textContent || '')).toBe(false);
  });

  it('calls createAnalysis with violation_type=other and report_mode=multi when "복합 위반 신고" is clicked', async () => {
    const createSpy = vi.spyOn(api, 'createAnalysis').mockResolvedValue({ analysis_id: 'test-multi-123' } as any);
    const mockFile = new File(['mock'], 'video.mp4', { type: 'video/mp4' });

    render(
      <MemoryRouter>
        <IntakeStep
          previewMode={false}
          initialStep={1}
          videoFile={mockFile}
        />
      </MemoryRouter>
    );

    const multiBtn = screen.getByRole('button', { name: '복합 위반 신고' });
    fireEvent.click(multiBtn);

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
    });

    const formData = createSpy.mock.calls[0][0] as FormData;
    expect(formData.get('violation_type')).toBe('other');
    expect(formData.get('report_mode')).toBe('multi');
  });

  it('requires explanation in step 5 when report_mode is multi, showing error on empty input', async () => {
    const onCompleteMock = vi.fn();

    render(
      <MemoryRouter>
        <IntakeStep
          previewMode={true}
          analysisId="ana-multi-step5"
          initialStep={1}
          onComplete={onCompleteMock}
        />
      </MemoryRouter>
    );

    // 1. 복합 위반 신고 클릭
    const multiBtn = screen.getByRole('button', { name: '복합 위반 신고' });
    fireEvent.click(multiBtn);

    // Step 2: 발생 일시
    const dtInput = screen.getByLabelText('발생 일시');
    fireEvent.change(dtInput, { target: { value: '2026-10-22T10:00' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));

    // Step 3: 발생 장소
    const locInput = screen.getByLabelText(/발생 장소/);
    fireEvent.change(locInput, { target: { value: '서울시 강남구 테헤란로 123' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));

    // Step 4: 차량 번호
    fireEvent.click(screen.getByRole('button', { name: '모르겠어요' }));

    // Step 5: 위반 설명 (복합 위반 시 필수)
    expect(screen.getByText('위반 상황 설명 (필수)')).toBeDefined();

    // "없어요" 버튼은 복합 위반 모드에서 노출되지 않음
    expect(screen.queryByRole('button', { name: '없어요' })).toBeNull();

    // 빈 채로 다음 클릭 시 에러 발생
    const submitBtn = screen.getByRole('button', { name: '다음' });
    fireEvent.click(submitBtn);

    expect(screen.getByText('위반 상황에 대한 설명을 입력해 주세요')).toBeDefined();
    expect(onCompleteMock).not.toHaveBeenCalled();

    // 입력 후 제출
    const textarea = screen.getByRole('textbox', { name: /위반 상황 설명/i });
    fireEvent.change(textarea, { target: { value: '신호위반과 중앙선 침범을 연속으로 했습니다.' } });
    fireEvent.click(submitBtn);

    expect(onCompleteMock).toHaveBeenCalledWith(
      'ana-multi-step5',
      expect.objectContaining({
        extra_note: '신호위반과 중앙선 침범을 연속으로 했습니다.',
        description: '신호위반과 중앙선 침범을 연속으로 했습니다.',
      }),
      'other',
      'multi'
    );
  });

  it('renders automatic retrieval notice in ReviewStep when reportMode is multi', () => {
    const mockDraft = {
      title: '테헤란로 부근 교통법규 위반 의심 차량 신고',
      body: '신고 본문 내용입니다.',
      legal_basis: [
        {
          chunk_id: 'road_traffic_act:13:3:0',
          citation: '도로교통법 제13조 제3항',
          summary: '차마의 우측 통행 규정입니다.',
        },
      ],
      report_mode: 'multi' as const,
    };

    render(
      <MemoryRouter>
        <ReviewStep
          analysisId="review-multi-1"
          draft={mockDraft}
          violationType="other"
          reportMode="multi"
          previewMode={true}
        />
      </MemoryRouter>
    );

    const notice = screen.getByTestId('multi-retrieval-notice');
    expect(notice.textContent).toContain('근거 조문은 자동 검색 결과예요. 제출 전에 직접 확인해 주세요.');
    expect(screen.getByText('관련 조항 · 도로교통법 제13조 제3항')).toBeDefined();
    expect(EMOJI_REGEX.test(notice.textContent || '')).toBe(false);
  });

  it('renders automatic retrieval notice in ReviewStep even when legal_basis is empty (0 citations)', () => {
    const mockDraft = {
      title: '테헤란로 부근 교통법규 위반 의심 차량 신고',
      body: '신고 본문 내용입니다.',
      legal_basis: [],
      report_mode: 'multi' as const,
    };

    render(
      <MemoryRouter>
        <ReviewStep
          analysisId="review-multi-empty"
          draft={mockDraft}
          violationType="other"
          reportMode="multi"
          previewMode={true}
        />
      </MemoryRouter>
    );

    const notice = screen.getByTestId('multi-retrieval-notice');
    expect(notice.textContent).toContain('근거 조문은 자동 검색 결과예요. 제출 전에 직접 확인해 주세요.');
    expect(screen.getByText(/검색된 관련 조문이 없습니다/)).toBeDefined();
  });

  it('renders automatic retrieval notice in DoneStep when reportMode is multi', () => {
    render(
      <MemoryRouter>
        <DoneStep
          analysisId="done-multi-1"
          reportMode="multi"
          previewMode={true}
        />
      </MemoryRouter>
    );

    const notice = screen.getByTestId('multi-retrieval-notice-done');
    expect(notice.textContent).toContain('근거 조문은 자동 검색 결과예요. 제출 전에 직접 확인해 주세요.');
    expect(EMOJI_REGEX.test(notice.textContent || '')).toBe(false);
  });
});
