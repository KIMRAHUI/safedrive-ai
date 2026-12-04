// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, act, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import fs from 'node:fs';
import path from 'node:path';
import { LandingPage } from '../../src/pages/LandingPage';
import { HistoryPage } from '../../src/pages/HistoryPage';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { ScenesStep } from '../../src/components/analysis/ScenesStep';
import { AuthContext } from '../../src/context/AuthContext';
import { scoreHangulMatch } from '../../src/lib/hangulSearch';

describe('UI/UX Polish 2026-12-04', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it('LandingPage omits "카카오·네이버 계정으로 시작" next to CTA', () => {
    render(
      <AuthContext.Provider
        value={{
          user: null,
          isLoading: false,
          setUser: () => {},
          refreshUser: async () => null,
          logout: async () => {},
        }}
      >
        <MemoryRouter>
          <LandingPage />
        </MemoryRouter>
      </AuthContext.Provider>
    );

    expect(screen.getByRole('link', { name: '신고 초안 작성하기' })).toBeDefined();
    expect(screen.queryByText('카카오·네이버 계정으로 시작')).toBeNull();
    expect(screen.queryByText(/위반 장면 앞뒤 3~15초 영상과 다섯 가지 답이면 충분합니다/)).toBeNull();
    expect(document.querySelectorAll('.landing-seg').length).toBe(0);
  });

  it('HistoryPage supports hashtag filters, latest-first default sort, and progressive Hangul/choseong search', () => {
    expect(scoreHangulMatch('부산 사상구 모라동', 'ㅂ')).toBeGreaterThan(0);
    expect(scoreHangulMatch('부산 사상구 모라동', '부')).toBeGreaterThan(0);
    expect(scoreHangulMatch('강남역 인근', '가')).toBeGreaterThan(0);
    expect(scoreHangulMatch('서울 중구', 'ㅂ')).toBe(0);

    const mockReports = [
      {
        id: 'r-old',
        violation_type: 'center_line',
        occurred_at: '2026-10-13T12:37:00Z',
        created_at: '2026-10-13T12:37:00Z',
        address_road: '서울 중구 정동 5-8 부근',
        title: '서울 중구 정동 중앙선 침범 의심 신고',
        body: '중앙선 침범 신고 내용',
      },
      {
        id: 'r-new',
        violation_type: 'lane_change',
        occurred_at: '2026-12-04T13:58:00Z',
        created_at: '2026-12-04T13:58:00Z',
        address_road: '부산 사상구 모라동 산 14-1 부근',
        title: '부산 사상구 진로변경 의심 신고',
        body: '진로변경 위반 신고 내용',
      },
    ];

    render(
      <MemoryRouter>
        <HistoryPage initialReports={mockReports} initialTotal={2} nickname="테스터" />
      </MemoryRouter>
    );

    // Default latest-first order
    const items = screen.getAllByRole('listitem');
    expect(items[0].textContent).toContain('부산 사상구 모라동');
    expect(items[1].textContent).toContain('서울 중구 정동');

    // Filter chips without '#' prefix
    expect(screen.getByTestId('hashtag-chip-all').textContent).toBe('전체 (2)');
    expect(screen.getByTestId('hashtag-chip-center_line').textContent).toBe('중앙선 침범 (1)');

    // Hashtag filter
    fireEvent.click(screen.getByTestId('hashtag-chip-center_line'));
    expect(screen.getAllByRole('listitem').length).toBe(1);
    expect(screen.getByText('서울 중구 정동 5-8 부근')).toBeDefined();

    // Reset to #전체 and test progressive choseong -> syllable search
    fireEvent.click(screen.getByTestId('hashtag-chip-all'));
    const searchInput = screen.getByTestId('history-search-input');
    fireEvent.change(searchInput, { target: { value: 'ㅂㅅ' } });
    expect(screen.getAllByRole('listitem').length).toBe(1);
    expect(screen.getByText('부산 사상구 모라동 산 14-1 부근')).toBeDefined();

    fireEvent.change(searchInput, { target: { value: '부사' } });
    expect(screen.getAllByRole('listitem').length).toBe(1);
    expect(screen.getByText('부산 사상구 모라동 산 14-1 부근')).toBeDefined();
  });

  it('HistoryPage keeps fixed card minHeight and paginates beyond 5 items', () => {
    const manyReports = Array.from({ length: 7 }, (_, idx) => ({
      id: `r-${idx + 1}`,
      user_id: 'user-1',
      analysis_id: `a-${idx + 1}`,
      violation_type: 'lane_change',
      occurred_at: `2026-12-0${(idx % 7) + 1}T10:00:00Z`,
      created_at: `2026-12-0${(idx % 7) + 1}T10:00:00Z`,
      address_road: `테스트 도로 ${idx + 1}`,
      title: `테스트 신고 ${idx + 1}`,
      body: `신고 내용 ${idx + 1}`,
    }));

    render(
      <MemoryRouter>
        <HistoryPage initialReports={manyReports} initialTotal={7} nickname="테스터" />
      </MemoryRouter>
    );

    const card = screen.getByTestId('history-card');
    expect(card.style.minHeight).toBe('860px');
    expect(screen.getAllByRole('listitem').length).toBe(5);
    const pagination = screen.getByTestId('history-pagination');
    expect(pagination).toBeDefined();

    fireEvent.click(screen.getByRole('button', { name: '2' }));
    expect(screen.getAllByRole('listitem').length).toBe(2);
  });

  it('IntakeStep notice modal hides scrollbar and index.css removes button focus outline', () => {
    render(
      <MemoryRouter>
        <IntakeStep analysisId="a-notice" onComplete={async () => {}} />
      </MemoryRouter>
    );

    const content = screen.getByTestId('notice-modal-content');
    expect(content.className).toContain('sd-hide-scrollbar');

    const css = fs.readFileSync(path.resolve(__dirname, '../../src/index.css'), 'utf-8');
    expect(css).toContain('.sd-hide-scrollbar');
    expect(css).toContain('button:focus');
    expect(css).toContain('outline: none');
  });

  it('ScenesStep shows AI searching modal, updates message at 40s, and allows manual bypass', () => {
    render(
      <MemoryRouter>
        <ScenesStep
          analysisId="a-search"
          candidateFrames={[{ frame_no: 1, time: 0.0 }]}
          recommendedTimes={[]}
          aiSupported={true}
          aiStatus="running"
        />
      </MemoryRouter>
    );

    expect(screen.getByTestId('ai-searching-modal')).toBeDefined();
    expect(screen.getByText('AI가 위반 장면을 고르고 있습니다')).toBeDefined();
    expect(screen.getByTestId('ai-searching-modal-progressbar')).toBeDefined();
    expect(screen.getByTestId('ai-searching-modal-percent').textContent).toBe('5%');

    act(() => {
      vi.advanceTimersByTime(40000);
    });

    expect(screen.getByText(/응답이 평소보다 오래 걸리고 있습니다\./)).toBeDefined();
    expect(screen.getByText(/영상 화면에서 직접 장면을 골라 주세요\./)).toBeDefined();
    expect(screen.getByTestId('ai-searching-modal-percent').textContent).toBe('82%');

    fireEvent.click(screen.getByTestId('ai-searching-manual-bypass'));
    expect(screen.queryByTestId('ai-searching-modal')).toBeNull();
  });
});
