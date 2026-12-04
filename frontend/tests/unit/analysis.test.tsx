/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { ScenesStep, CandidateImage } from '../../src/components/analysis/ScenesStep';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';
import { DoneStep } from '../../src/components/analysis/DoneStep';
import { api } from '../../src/lib/api';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('Analysis 4-step Unit Tests', () => {
  // 1. 유형 칩 → POST 호출
  it('calls POST /analyses when a violation type chip is clicked', async () => {
    const createAnalysisSpy = vi.spyOn(api, 'createAnalysis').mockResolvedValue({
      analysis_id: 'mock-analysis-123',
    });

    const mockFile = new File(['dummy video content'], 'test.mp4', { type: 'video/mp4' });

    render(
      <BrowserRouter>
        <IntakeStep videoFile={mockFile} />
      </BrowserRouter>
    );

    const chip = screen.getByRole('button', { name: '중앙선 침범' });
    fireEvent.click(chip);

    await waitFor(() => {
      expect(createAnalysisSpy).toHaveBeenCalledTimes(1);
    });

    const formData = createAnalysisSpy.mock.calls[0][0];
    expect(formData.get('violation_type')).toBe('center_line');
    expect(formData.get('video')).toBe(mockFile);
  });

  // 2. other에서 추가 설명 없으면 [다음] 막힘
  it('blocks [다음] and shows error message when extra_note is empty for other violation type', async () => {
    const handleComplete = vi.fn();

    render(
      <BrowserRouter>
        <IntakeStep
          analysisId="mock-analysis-123"
          initialViolationType="other"
          previewMode={false}
          onComplete={handleComplete}
        />
      </BrowserRouter>
    );

    // Answer Q1
    const otherChip = screen.getByRole('button', { name: '그 밖의 위반' });
    fireEvent.click(otherChip);

    // Q2: 일시 입력
    const dateInput = screen.getByLabelText('발생 일시');
    fireEvent.change(dateInput, { target: { value: '2026-10-18T15:20' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));


    // Q3: 장소 입력
    const locInput = screen.getByLabelText('발생 장소 (도로명 주소)');
    fireEvent.change(locInput, { target: { value: '서울시 중구 세종대로 110' } });
    fireEvent.click(screen.getByRole('button', { name: '다음' }));

    // Q4: 차량번호 입력 (모르겠어요)
    fireEvent.click(screen.getByRole('button', { name: '모르겠어요' }));

    // Q5: [없어요] button should NOT exist for 'other'
    expect(screen.queryByRole('button', { name: '없어요' })).toBeNull();

    // Q5: Empty extra_note and click [다음]
    const nextBtn = screen.getByRole('button', { name: '다음' });
    fireEvent.click(nextBtn);

    // Verification: onComplete should NOT have been called, error message shown
    expect(handleComplete).not.toHaveBeenCalled();
    expect(screen.getByText('무슨 위반이었는지 적어 주세요')).toBeDefined();
  });

  const mockFrames = [
    { frame_no: 1, time: 1.0 },
    { frame_no: 2, time: 1.5 },
    { frame_no: 3, time: 2.0 },
    { frame_no: 4, time: 2.5 },
    { frame_no: 5, time: 3.0 },
  ];

  // 3. 장면 최대 4장·0장 막힘
  it('blocks [다음] when 0 frames are selected and warns when clicking a 5th frame', async () => {
    const handleComplete = vi.fn();

    render(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          aiSupported={false}
          onComplete={handleComplete}
        />
      </BrowserRouter>
    );

    const submitBtn = screen.getByRole('button', { name: '이 장면으로 초안 만들기' }) as HTMLButtonElement;
    // 0 selected initially when aiSupported is false
    expect(submitBtn.disabled).toBe(true);

    // Select 4 frames
    const btn1 = screen.getByRole('button', { name: '0:01 장면' });
    const btn2 = screen.getByRole('button', { name: '0:01.5 장면' });
    const btn3 = screen.getByRole('button', { name: '0:02 장면' });
    const btn4 = screen.getByRole('button', { name: '0:02.5 장면' });
    const btn5 = screen.getByRole('button', { name: '0:03 장면' });

    fireEvent.click(btn1);
    fireEvent.click(btn2);
    fireEvent.click(btn3);
    fireEvent.click(btn4);

    expect(screen.getByText('4')).toBeDefined();
    expect(submitBtn.disabled).toBe(false);

    // Click 5th frame
    fireEvent.click(btn5);

    // Warning message should be displayed
    expect(
      screen.getByText('최대 4장까지 고를 수 있습니다. 이미 선택한 장면을 누르면 취소됩니다.')
    ).toBeDefined();

    // Still exactly 4 selected
    expect(screen.getByText('4')).toBeDefined();
  });

  // 4. ai_supported false일 때 배지·미리 선택 없음
  it('does not display AI recommended badges or preselect frames when ai_supported is false', () => {
    render(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          aiSupported={false}
          recommendedTimes={[5.0, 6.0]}
        />
      </BrowserRouter>
    );

    // Notice banner should be shown
    expect(
      screen.getByText(
        '최대 4장까지 고를 수 있습니다. 이 유형은 AI가 장면을 찾지 않습니다. 위반이 보이는 장면을 직접 골라 주세요.'
      )
    ).toBeDefined();

    // No "AI 추천" badge should exist
    expect(screen.queryByText('AI 추천')).toBeNull();

    // 0 frames should be selected
    expect(screen.getByText('0')).toBeDefined();
  });

  // 5. regenerate_left 0이면 비활성
  it('disables "다시 추천받기" button when regenerate_left is 0', () => {
    render(
      <BrowserRouter>
        <ReviewStep
          analysisId="mock-analysis-123"
          regenerateLeft={0}
          draft={{
            title: '테스트 제목',
            body: '테스트 내용',
            legal_basis: [],
          }}
        />
      </BrowserRouter>
    );

    const regenBtn = screen.getByRole('button', { name: '다시 추천받기' }) as HTMLButtonElement;
    expect(regenBtn.disabled).toBe(true);
    expect(screen.getByText('다시 추천받기는 1회 제공됩니다')).toBeDefined();
  });

  // 6. 복사 버튼 글자 바뀜 (T19-3: 제목+본문 복사 버튼 하나)
  it('changes copy button text to "복사됨" and copies combined title and body when clicked', async () => {
    // Mock navigator.clipboard
    const writeTextMock = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, {
      clipboard: {
        writeText: writeTextMock,
      },
    });

    render(
      <BrowserRouter>
        <DoneStep
          analysisId="mock-analysis-123"
          title="신고 제목"
          body="신고 내용"
        />
      </BrowserRouter>
    );

    // Old individual copy buttons must not exist
    expect(screen.queryByRole('button', { name: '제목 복사' })).toBeNull();
    expect(screen.queryByRole('button', { name: '내용 복사' })).toBeNull();

    const copyBtn = screen.getByRole('button', { name: '복사' });
    fireEvent.click(copyBtn);

    expect(writeTextMock).toHaveBeenCalledWith('신고 제목\n\n신고 내용');
    await waitFor(() => {
      expect(screen.getByRole('button', { name: '복사됨' })).toBeDefined();
    });
  });

  // 7. 내려받지 않고 이동 시 모달 및 30분 안내 문구
  it('shows confirmation modal and 30-min notice when clicking "안전신문고로 이동" without downloading evidence', () => {
    render(
      <BrowserRouter>
        <DoneStep
          analysisId="mock-analysis-123"
          evidenceCount={2}
          title="신고 제목"
          body="신고 내용"
        />
      </BrowserRouter>
    );

    expect(
      screen.getByText('아래 순서대로 안전신문고에서 신고를 마무리해 주세요.')
    ).toBeDefined();

    const moveBtn = screen.getByRole('button', { name: '안전신문고로 이동' });
    fireEvent.click(moveBtn);

    // Modal should be open
    expect(screen.getByText('증거 사진을 내려받으셨나요?')).toBeDefined();
    expect(
      screen.getAllByText('장면 사진은 확정 후 30분 동안만 내려받을 수 있고, 그 뒤 서버에서 삭제됩니다.').length
    ).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole('button', { name: '증거 사진 내려받기' })).toBeDefined();
  });

  // 8. 후보 프레임 없을 때 "장면 사진을 준비하고 있습니다" 및 "AI가 장면을 찾는 중입니다" 표시
  it('shows placeholder when candidateFrames is empty and badge when AI is finding scenes', () => {
    render(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={[]}
          recommendedTimes={[]}
          aiSupported={true}
        />
      </BrowserRouter>
    );

    expect(screen.getByText('장면 사진을 준비하고 있습니다')).toBeDefined();
    expect(screen.getAllByText(/잠시만 기다려 주세요/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByTestId('ai-searching-modal')).toBeDefined();
    expect(screen.queryByText('장면 사진은 확정 후 30분 동안만 내려받을 수 있고, 그 뒤 서버에서 삭제됩니다.')).toBeNull();
  });

  // 9. 추천 시각 도착 시 자동 선택 및 사용자 선택 미덮어쓰기
  it('auto-selects arriving recommendedTimes if unselected, but preserves user selection if already chosen', () => {
    const { rerender } = render(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          recommendedTimes={[]}
          aiSupported={true}
        />
      </BrowserRouter>
    );

    // Initially 0 selected
    expect(screen.getByText('0')).toBeDefined();

    // Recommended times arrive
    rerender(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          recommendedTimes={[1.5, 2.0]}
          aiSupported={true}
        />
      </BrowserRouter>
    );

    // Auto-selected 2 frames
    expect(screen.getByText('2')).toBeDefined();

    // Now test user selection preservation
    cleanup();
    const { rerender: rerender2 } = render(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          recommendedTimes={[]}
          aiSupported={true}
        />
      </BrowserRouter>
    );

    // User chooses 0:01
    const btn1 = screen.getByRole('button', { name: '0:01 장면' });
    fireEvent.click(btn1);
    expect(screen.getByText('1')).toBeDefined();

    // Recommended times arrive later
    rerender2(
      <BrowserRouter>
        <ScenesStep
          analysisId="mock-analysis-123"
          candidateFrames={mockFrames}
          recommendedTimes={[2.0, 2.5]}
          aiSupported={true}
        />
      </BrowserRouter>
    );

    // User's choice of 1 frame is preserved, not overwritten to 2
    expect(screen.getByText('1')).toBeDefined();
  });

  // 10. CandidateImage 이미지 1회 재시도(?retry=1) 후 실패 시 회색 fallback
  it('retries image load once with ?retry=1 and renders fallback on second failure', () => {
    render(<CandidateImage src="/api/analyses/1/frames/1" alt="테스트 장면" />);

    const img = screen.getByAltText('테스트 장면') as HTMLImageElement;
    expect(img.src).toContain('/api/analyses/1/frames/1');

    // First error -> should retry with ?retry=1
    fireEvent.error(img);
    expect(img.src).toContain('retry=1');

    // Second error -> should render fallback
    fireEvent.error(img);
    expect(screen.getByTestId('image-fallback')).toBeDefined();
    expect(screen.getByText('이미지 없음')).toBeDefined();
  });

  // 11. ReviewStep evidenceTimes 없을 때 빈 상태 / DoneStep evidenceCount 반영
  it('handles ReviewStep empty evidenceTimes and DoneStep evidenceCount accurately', () => {
    render(
      <BrowserRouter>
        <ReviewStep
          analysisId="mock-analysis-123"
          evidenceTimes={[]}
          draft={{ title: '제목', body: '본문', legal_basis: [] }}
        />
      </BrowserRouter>
    );

    // When evidenceTimes is empty array, it should NOT render "첨부할 장면 2장"
    expect(screen.queryByText('첨부할 장면 2장')).toBeNull();

    cleanup();

    // DoneStep with evidenceCount=3
    render(
      <BrowserRouter>
        <DoneStep
          analysisId="mock-analysis-123"
          evidenceCount={3}
          title="제목"
          body="본문"
        />
      </BrowserRouter>
    );

    expect(screen.getByTestId('evidence-mode-display').textContent).toContain('사진 3장');
    expect(screen.getByRole('button', { name: '내려받기 (3장)' })).toBeDefined();
  });
});
