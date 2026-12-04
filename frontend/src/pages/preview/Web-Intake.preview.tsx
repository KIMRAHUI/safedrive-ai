import React from 'react';
import { IntakeStep, ChatMessage } from '../../components/analysis/IntakeStep';
import { ViolationTypeDto } from '../../lib/api';

const PREVIEW_CHAT_MESSAGES: ChatMessage[] = [
  { sender: 'bot', text: '어떤 위반이었나요?' },
  { sender: 'user', text: '중앙선 침범' },
  { sender: 'bot', text: '언제 있었던 일인가요?' },
  { sender: 'user', text: '10월 12일(일) 오후 3시 20분' },
  { sender: 'bot', text: '어디에서 있었나요? 정확하지 않아도 그 부근을 찍어 주세요.' },
  { sender: 'user', text: '서울특별시 중구 세종대로 110 부근' },
  { sender: 'bot', text: '위반 차량의 번호를 알고 계신가요?' },
  { sender: 'user', text: '12가 3456' },
  { sender: 'bot', text: '추가로 설명해 주실 것이 있나요?' },
];

const PREVIEW_INTAKE = {
  occurred_at: '10월 12일 오후 3시 20분',
  location: { road_address: '서울특별시 중구 세종대로 110 부근' },
  plate_number: '12가 3456',
  extra_note: '앞차를 추월하려고 넘어왔어요.',
};

const PREVIEW_VIOLATION_TYPES: ViolationTypeDto[] = [
  {
    code: 'lane_change',
    display_name: '진로변경 위반',
    ai_supported: true,
    chips: [
      '방향지시등을 켜지 않았어요',
      '터널 안 실선 구간이었어요',
      '교차로 앞 실선 구간이었어요',
      '갑자기 끼어들어 급제동했어요',
    ],
  },
  {
    code: 'center_line',
    display_name: '중앙선 침범',
    ai_supported: true,
    chips: [
      '앞차를 추월하려고 넘어왔어요',
      '중앙선을 넘어 유턴했어요',
      '중앙선을 넘어 좌회전했어요',
      '마주 오던 차와 부딪힐 뻔했어요',
    ],
  },
  {
    code: 'turn_signal',
    display_name: '방향지시등 미점등',
    ai_supported: false,
    chips: ['방향지시등을 켜지 않고 차로를 바꿨어요', '방향지시등 없이 끼어들었어요'],
  },
  {
    code: 'night_lights',
    display_name: '야간 등화 미점등',
    ai_supported: false,
    chips: ['밤인데 등을 모두 끈 채 달렸어요', '미등이 꺼져 있어 잘 보이지 않았어요'],
  },
  {
    code: 'highway_lane',
    display_name: '고속도로 지정차로 위반',
    ai_supported: false,
    chips: ['화물차가 1차로로 계속 달렸어요', '1차로에서 비켜 주지 않고 계속 달렸어요'],
  },
  {
    code: 'other',
    display_name: '그 밖의 위반',
    ai_supported: false,
    chips: [],
  },
];

export const WebIntakePreview: React.FC = () => {
  return (
    <IntakeStep
      previewMode={true}
      nickname="안전운전123"
      initialViolationType="center_line"
      initialIntake={PREVIEW_INTAKE}
      previewChatMessages={PREVIEW_CHAT_MESSAGES}
      violationTypes={PREVIEW_VIOLATION_TYPES}
      aiSupported={true}
    />
  );
};

export default WebIntakePreview;
