import React from 'react';
import { DoneStep } from '../../components/analysis/DoneStep';

const PREVIEW_TITLE = '서울특별시 중구 세종대로 110 부근 중앙선 침범 의심 신고';
const PREVIEW_BODY = `2026년 10월 12일 오후 3시 20분경 서울특별시 중구 세종대로 110 부근에서 차량번호 12가 3456 차량이 앞차를 추월하려고 중앙선을 넘어 진행하는 모습이 블랙박스 영상에 촬영되었습니다.

영상 0:05~0:06 장면에서 해당 차량이 황색 실선의 중앙선을 넘어 반대 방향 차로로 들어간 것으로 보입니다.

이는 차마의 운전자가 도로의 중앙선 우측 부분을 통행하도록 한 도로교통법 제13조 제3항을 지키지 않은 것으로 보입니다.

첨부한 장면 사진을 살펴보시고 사실관계를 확인해 주시기 바랍니다.`;

export const WebDonePreview: React.FC = () => {
  return (
    <DoneStep
      previewMode={true}
      nickname="안전운전123"
      evidenceCount={2}
      title={PREVIEW_TITLE}
      body={PREVIEW_BODY}
    />
  );
};

export default WebDonePreview;
