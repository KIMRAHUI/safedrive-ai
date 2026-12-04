import React from 'react';
import { HistoryPage } from '../HistoryPage';
import { ReportItemDto } from '../../lib/api';

const PREVIEW_REPORTS: ReportItemDto[] = [
  {
    id: 'preview-report-1',
    user_id: 'user-1',
    analysis_id: 'analysis-1',
    title: '서울특별시 중구 세종대로 110 부근 중앙선 침범 의심 신고',
    body: '2026년 10월 12일 오후 3시 20분경 서울특별시 중구 세종대로 110 부근에서 차량번호 12가 3456 차량이 앞차를 추월하려고 중앙선을 넘어 진행하는 모습이 블랙박스 영상에 촬영되었습니다.',
    violation_type: 'center_line',
    occurred_at: '2026. 10. 12. 오후 3:20',
    address_road: '서울특별시 중구 세종대로 110 부근',
    created_at: '2026-10-12T15:20:00Z',
    legal_basis: [
      {
        chunk_id: 'road_traffic_act:13:3:0',
        citation: '도로교통법 제13조 제3항',
        summary:
          '③ 차마의 운전자는 도로(보도와 차도가 구분된 도로에서는 차도를 말한다)의 중앙(중앙선이 설치되어 있는 경우에는 그 중앙선을 말한다. 이하 같다) 우측 부분을 통행하여야 한다.',
      },
    ],
  },
  {
    id: 'preview-report-2',
    user_id: 'user-1',
    analysis_id: 'analysis-2',
    title: '[장소 예시] 터널 안 부근 진로변경 위반 의심 신고',
    body: '2026년 10월 9일 오전 8시 45분경 [장소 예시] 터널 안 부근에서 차량번호 미확인 차량이 백색 실선 구간에서 진로를 변경하는 모습이 블랙박스 영상에 촬영되었습니다.',
    violation_type: 'lane_change',
    occurred_at: '2026. 10. 9. 오전 8:45',
    address_road: '[장소 예시] 터널 안 부근',
    created_at: '2026-10-09T08:45:00Z',
    legal_basis: [
      {
        chunk_id: 'road_traffic_act:14:5:0',
        citation: '도로교통법 제14조 제5항',
        summary:
          '⑤ 차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 되며, 특히 진로변경 금지표시가 있는 곳에서는 진로를 변경하여서는 아니 된다.',
      },
    ],
  },
  {
    id: 'preview-report-3',
    user_id: 'user-1',
    analysis_id: 'analysis-3',
    title: '[장소 예시] 교차로 부근 중앙선 침범 의심 신고',
    body: '2026년 10월 3일 오후 6시 10분경 [장소 예시] 교차로 부근에서 차량이 중앙선을 넘어 유턴하는 모습이 블랙박스 영상에 촬영되었습니다.',
    violation_type: 'center_line',
    occurred_at: '2026. 10. 3. 오후 6:10',
    address_road: '[장소 예시] 교차로 부근',
    created_at: '2026-10-03T18:10:00Z',
    legal_basis: [
      {
        chunk_id: 'road_traffic_act:13:3:0',
        citation: '도로교통법 제13조 제3항',
        summary:
          '③ 차마의 운전자는 도로(보도와 차도가 구분된 도로에서는 차도를 말한다)의 중앙(중앙선이 설치되어 있는 경우에는 그 중앙선을 말한다. 이하 같다) 우측 부분을 통행하여야 한다.',
      },
    ],
  },
];

export const WebHistoryPreview: React.FC = () => {
  return (
    <HistoryPage
      previewMode={true}
      nickname="안전운전123"
      initialReports={PREVIEW_REPORTS}
      initialTotal={3}
    />
  );
};

export default WebHistoryPreview;
