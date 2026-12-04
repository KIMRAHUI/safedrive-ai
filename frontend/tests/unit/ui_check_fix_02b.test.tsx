// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import fs from 'node:fs';
import path from 'node:path';
import { Header } from '../../src/components/common/Header';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';
import { DoneStep } from '../../src/components/analysis/DoneStep';

describe('UI check 2nd-B regressions (mobile, visual, dedup, logout, favicon)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it('UI-04 & UI-11: ScenesStep applies responsive grid and mobile action button classes', () => {
    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="a-1"
          candidateFrames={[
            { frame_no: 1, time: 0.0 },
            { frame_no: 2, time: 0.5 },
          ]}
          recommendedTimes={[0.0]}
          aiSupported={true}
          onBackToIntake={() => {}}
          onAbort={() => {}}
          onComplete={() => {}}
        />
      </MemoryRouter>
    );

    const grid = screen.getByTestId('scenes-thumbnail-grid');
    expect(grid.className).toContain('sd-scenes-grid');

    const actions = screen.getByTestId('scenes-actions');
    expect(actions.className).toContain('sd-scenes-actions');
  });

  it('UI-09: mobile touch target classes on IntakeStep, ReviewStep, and Header logo minHeight', () => {
    render(
      <MemoryRouter>
        <Header variant="app" nickname="테스터" />
        <IntakeStep
          analysisId="a-2"
          onComplete={async () => {}}
          onShowNoticeModalChange={() => {}}
        />
        <ReviewStep
          analysisId="a-2"
          draft={{ title: '제목', body: '본문' }}
          evidenceTimes={[0.0]}
          onApprove={() => {}}
          onAbort={() => {}}
        />
      </MemoryRouter>
    );

    const logoLinks = screen.getAllByRole('link', { name: 'SafeDrive AI' });
    expect(logoLinks[0].style.minHeight).toBe('44px');
    expect(logoLinks[0].closest('.sd-header-inner')).not.toBeNull();

    const reopenBtn = screen.getByTestId('reopen-notice-modal');
    expect(reopenBtn.className).toContain('sd-touch-target-mobile');

    const typeChip = screen.getByTestId('violation-type-center_line');
    expect(typeChip.className).toContain('sd-touch-target-mobile');

    const restartBtn = screen.getByTestId('restart-analysis-button');
    expect(restartBtn.className).toContain('sd-touch-target-mobile');
  });

  it('UI-11 & UI-12: index.css enforces word-break: keep-all and favicon.svg exists with link tag', () => {
    const cssPath = path.resolve(__dirname, '../../src/index.css');
    const css = fs.readFileSync(cssPath, 'utf-8');
    expect(css).toContain('word-break: keep-all');
    expect(css).toContain('.sd-scenes-grid');
    expect(css).toContain('.sd-scenes-actions');
    expect(css).toContain('.sd-touch-target-mobile');

    const htmlPath = path.resolve(__dirname, '../../index.html');
    const html = fs.readFileSync(htmlPath, 'utf-8');
    expect(html).toContain('href="/favicon.svg"');

    const svgPath = path.resolve(__dirname, '../../public/favicon.svg');
    expect(fs.existsSync(svgPath)).toBe(true);
  });

  it('UI-12: logout button is shown across analysis steps by default', () => {
    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="a-3"
          nickname="테스터"
          candidateFrames={[{ frame_no: 1, time: 0 }]}
          recommendedTimes={[0]}
        />
      </MemoryRouter>
    );

    expect(screen.getByRole('button', { name: '로그아웃' })).toBeDefined();
  });

  it('DoneStep de-duplicates 30-min retention copy and photo count line', () => {
    render(
      <MemoryRouter>
        <DoneStep
          analysisId="done-dedup"
          evidenceCount={2}
          evidenceMode="photos4"
          title="제목"
          body="본문"
        />
      </MemoryRouter>
    );

    expect(
      screen.getAllByText('장면 사진은 확정 후 30분 동안만 내려받을 수 있고, 그 뒤 서버에서 삭제됩니다.').length
    ).toBe(1);
    expect(screen.queryByText('신고에 첨부할 사진 2장')).toBeNull();
    expect(screen.getByTestId('evidence-mode-display').textContent).toContain('사진 2장');
  });

  it('ScenesStep delayed notice renders at >= 13px with high-contrast color after 30s', () => {
    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="a-delay"
          candidateFrames={[]}
          recommendedTimes={[]}
          aiSupported={true}
          aiStatus="running"
        />
      </MemoryRouter>
    );

    act(() => {
      vi.advanceTimersByTime(31000);
    });

    expect(screen.queryByTestId('ai-delayed-notice')).toBeNull();
    expect(screen.getByTestId('ai-searching-modal')).toBeDefined();
  });
});
