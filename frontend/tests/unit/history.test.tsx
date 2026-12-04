/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { HistoryPage, formatKoreanDate } from '../../src/pages/HistoryPage';

import { UploadPage } from '../../src/pages/UploadPage';
import { AuthProvider } from '../../src/context/AuthContext';
import { UploadProvider } from '../../src/context/UploadContext';
import { api, ReportItemDto } from '../../src/lib/api';

const MOCK_REPORTS: ReportItemDto[] = [
  {
    id: 'report-1',
    user_id: 'user-1',
    analysis_id: 'analysis-1',
    title: '중앙선 침범 의심 신고',
    body: '중앙선을 침범하여 주행한 차량을 신고합니다.',
    violation_type: 'center_line',
    occurred_at: '2026. 10. 12. 오후 3:20',
    address_road: '서울특별시 중구 세종대로 110 부근',
    created_at: '2026-10-12T15:20:00Z',
    legal_basis: [
      {
        chunk_id: 'road_traffic_act:13:3:0',
        citation: '도로교통법 제13조 제3항',
        summary: '차마의 운전자는 중앙선의 우측 부분을 통행하여야 한다.',
      },
    ],
  },
  {
    id: 'report-2',
    user_id: 'user-1',
    analysis_id: 'analysis-2',
    title: '진로변경 위반 의심 신고',
    body: '실선 구간에서 진로를 변경한 차량을 신고합니다.',
    violation_type: 'lane_change',
    occurred_at: '2026. 10. 9. 오전 8:45',
    address_road: '서울터널 내부 부근',
    created_at: '2026-10-09T08:45:00Z',
    legal_basis: [],
  },
  {
    id: 'report-3',
    user_id: 'user-1',
    analysis_id: 'analysis-3',
    title: '방향지시등 미점등 의심 신고',
    body: '좌회전 시 방향지시등을 켜지 않고 회전한 차량을 신고합니다.',
    violation_type: 'turn_signal',
    occurred_at: '2026. 10. 3. 오후 6:10',
    address_road: '강남대로 교차로 부근',
    created_at: '2026-10-03T18:10:00Z',
    legal_basis: [],
  },
];

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('HistoryPage & Privacy Consent Unit Tests', () => {
  it('renders report list with correct badges, date, location and snippet', () => {
    render(
      <BrowserRouter>
        <HistoryPage
          previewMode={true}
          initialReports={MOCK_REPORTS}
          initialTotal={3}
          nickname="테스터"
        />
      </BrowserRouter>
    );

    expect(screen.getByText('총 3건 · 본인만 볼 수 있습니다')).toBeTruthy();
    expect(screen.getByText('중앙선 침범')).toBeTruthy();
    expect(screen.getByText('진로변경 위반')).toBeTruthy();
    expect(screen.getByText('방향지시등 미점등')).toBeTruthy();
    expect(screen.getByText('서울특별시 중구 세종대로 110 부근')).toBeTruthy();
    expect(screen.getByText('서울터널 내부 부근')).toBeTruthy();
    expect(screen.getByText('강남대로 교차로 부근')).toBeTruthy();
  });

  it('renders empty state when there are no reports', () => {
    render(
      <BrowserRouter>
        <HistoryPage
          previewMode={true}
          initialReports={[]}
          initialTotal={0}
          nickname="테스터"
        />
      </BrowserRouter>
    );

    expect(screen.getByText('아직 만든 신고서가 없어요')).toBeTruthy();
    const createBtn = screen.getByRole('link', { name: '신고서 만들기' });
    expect(createBtn).toBeTruthy();
  });

  it('opens detail modal and supports copying title and body', async () => {
    // Mock clipboard
    Object.assign(navigator, {
      clipboard: {
        writeText: vi.fn().mockImplementation(() => Promise.resolve()),
      },
    });

    render(
      <BrowserRouter>
        <HistoryPage
          previewMode={false}
          initialReports={MOCK_REPORTS}
          initialTotal={3}
          nickname="테스터"
        />
      </BrowserRouter>
    );

    const viewButtons = screen.getAllByRole('button', { name: '초안 보기' });
    fireEvent.click(viewButtons[0]);

    // Detail modal content
    expect(screen.getByText('신고서 상세')).toBeTruthy();
    expect(screen.getByText('중앙선 침범 의심 신고')).toBeTruthy();
    expect(screen.getByText('도로교통법 제13조 제3항')).toBeTruthy();

    // Copy title
    const copyTitleBtn = screen.getByRole('button', { name: '제목 복사' });
    fireEvent.click(copyTitleBtn);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith('중앙선 침범 의심 신고');

    // Copy body
    const copyBodyBtn = screen.getByRole('button', { name: '본문 복사' });
    fireEvent.click(copyBodyBtn);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      '중앙선을 침범하여 주행한 차량을 신고합니다.'
    );
  });

  it('formatKoreanDate formats datetime accurately to Asia/Seoul timezone', () => {
    // KST ISO: 15:20 should be 오후 3:20
    expect(formatKoreanDate('2026-10-18T15:20:00+09:00')).toBe('2026. 10. 18. 오후 3:20');
    // UTC ISO: 06:20Z is 15:20 KST (+9h) -> should be 오후 3:20
    expect(formatKoreanDate('2026-10-18T06:20:00Z')).toBe('2026. 10. 18. 오후 3:20');
    // Already formatted Korean string
    expect(formatKoreanDate('2026. 10. 12. 오후 3:20')).toBe('2026. 10. 12. 오후 3:20');
    // Null / empty
    expect(formatKoreanDate(null)).toBe('');
    expect(formatKoreanDate('')).toBe('');
  });



  it('opens delete modal and removes item on confirm', async () => {
    const deleteSpy = vi.spyOn(api, 'deleteReport').mockResolvedValue({ status: 'deleted' });

    render(
      <BrowserRouter>
        <HistoryPage
          previewMode={false}
          initialReports={MOCK_REPORTS}
          initialTotal={3}
          nickname="테스터"
        />
      </BrowserRouter>
    );

    const deleteButtons = screen.getAllByRole('button', { name: '삭제' });
    fireEvent.click(deleteButtons[0]);

    // Modal pops up
    expect(screen.getByText('신고서를 삭제하시겠습니까? 삭제된 신고서는 복구할 수 없습니다.')).toBeTruthy();

    // Confirm deletion inside modal (last '삭제' button)
    const allDeleteBtns = screen.getAllByRole('button', { name: '삭제' });
    const confirmDeleteBtn = allDeleteBtns[allDeleteBtns.length - 1];
    fireEvent.click(confirmDeleteBtn);

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith('report-1');
    });

    // report-1 should be removed from DOM
    await waitFor(() => {
      expect(screen.queryByText('서울특별시 중구 세종대로 110 부근')).toBeNull();
    });
    expect(screen.getByText('총 2건 · 본인만 볼 수 있습니다')).toBeTruthy();
  });

  it('verifies privacy consent text in UploadPage', async () => {
    vi.spyOn(api, 'getMe').mockResolvedValue({
      id: 'u1',
      provider: 'kakao',
      nickname: '안전운전123',
    });

    render(
      <AuthProvider>
        <UploadProvider>
          <BrowserRouter>
            <UploadPage />
          </BrowserRouter>
        </UploadProvider>
      </AuthProvider>
    );

    await waitFor(() => {
      expect(
        screen.getByText(/영상에 다른 사람의 정보\(차량번호 등\)가 담길 수 있으며, 신고서 작성 목적으로만 분석하는 데 동의합니다/)
      ).toBeTruthy();
      expect(screen.queryByText(/Google Gemini API\(무료 등급\)/)).toBeNull();
      expect(screen.queryByText(/만 18세 이상만 이용할 수 있습니다/)).toBeNull();
    });
  });
});
