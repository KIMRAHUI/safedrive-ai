import React, { useState } from 'react';
import {
  Button,
  TextInput,
  Checkbox,
  FieldMessage,
  Surface,
  Header,
  Footer,
  Spinner,
  Modal,
  PageLoading,
  LogoIcon,
  KakaoIcon,
  NaverIcon,
  CheckIcon,
  UploadCloudIcon,
} from '../../components/common';

export const ComponentsPreview: React.FC = () => {
  const [modalOpen, setModalOpen] = useState(false);
  const [dangerModalOpen, setDangerModalOpen] = useState(false);
  const [inputText, setInputText] = useState('입력 예시');

  return (
    <div style={{ minHeight: '100vh', background: '#f4f5f6', fontFamily: "'Pretendard GOV', sans-serif" }}>
      <Header variant="landing" />

      <main style={{ maxWidth: '1120px', margin: '0 auto', padding: '40px 24px', display: 'flex', flexDirection: 'column', gap: '32px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 700, margin: 0 }}>SafeDrive AI 공통 컴포넌트 미리보기</h1>

        {/* Buttons */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>Button 컴포넌트</h2>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'center' }}>
            <Button variant="primary">Primary (lg)</Button>
            <Button variant="primary" size="md">Primary (md)</Button>
            <Button variant="primary" loading>Primary Loading</Button>
            <Button variant="secondary">Secondary (lg)</Button>
            <Button variant="secondary" size="md">Secondary (md)</Button>
            <Button variant="secondary" loading>Secondary Loading</Button>
            <Button variant="danger">Danger (lg)</Button>
            <Button variant="kakao">
              <KakaoIcon size={18} />
              카카오 로그인
            </Button>
            <Button variant="naver">
              <NaverIcon size={16} />
              네이버 로그인
            </Button>
          </div>
        </Surface>

        {/* Form Controls */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>Form 입력 컴포넌트</h2>
          <div style={{ maxWidth: '400px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div>
              <label style={{ fontSize: '15px', fontWeight: 700, display: 'block', marginBottom: '6px' }}>일반 입력창</label>
              <TextInput value={inputText} onChange={(e) => setInputText(e.target.value)} />
            </div>
            <div>
              <label style={{ fontSize: '15px', fontWeight: 700, display: 'block', marginBottom: '6px' }}>오류 입력창</label>
              <TextInput error defaultValue="잘못된 닉네임" />
            </div>
            <Checkbox id="c1" label="개인정보 및 영상 분석 목적 동의" defaultChecked />
            <Checkbox id="c2" label="비활성 체크박스" disabled />
          </div>
        </Surface>

        {/* Field Messages */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>FieldMessage 컴포넌트</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <FieldMessage type="default">2~16자, 한글·영문·숫자·밑줄(_)</FieldMessage>
            <FieldMessage type="success">사용할 수 있는 닉네임입니다</FieldMessage>
            <FieldMessage type="error">이미 사용 중인 닉네임입니다.</FieldMessage>
          </div>
        </Surface>

        {/* Spinners & Loading */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>Spinner & Loading</h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: '24px' }}>
            <Spinner size={16} />
            <Spinner size={24} />
            <Spinner size={24} color="#bd2c0f" />
          </div>
          <div style={{ border: '1px solid #e6e8ea', borderRadius: '8px', padding: '16px', background: '#ffffff' }}>
            <PageLoading message="데이터를 불러오는 중입니다" />
          </div>
        </Surface>

        {/* Icons */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>SVG Icons</h2>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '16px', alignItems: 'center' }}>
            <LogoIcon size={28} />
            <KakaoIcon size={24} />
            <NaverIcon size={24} />
            <CheckIcon size={24} />
            <UploadCloudIcon size={32} />
          </div>
        </Surface>

        {/* Modal Triggers */}
        <Surface style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ fontSize: '19px', fontWeight: 700, margin: 0 }}>Modal 대화상자</h2>
          <div style={{ display: 'flex', gap: '12px' }}>
            <Button variant="primary" size="md" onClick={() => setModalOpen(true)}>
              일반 모달 열기
            </Button>
            <Button variant="danger" size="md" onClick={() => setDangerModalOpen(true)}>
              위험형 모달 열기
            </Button>
          </div>
        </Surface>
      </main>

      <Footer />

      <Modal
        isOpen={modalOpen}
        title="장면 사진을 내려받으셨나요?"
        description="이 화면을 벗어나면 장면 사진을 다시 받을 수 없습니다. 사진은 서버에 남지 않습니다."
        confirmText="장면 사진 내려받기"
        cancelText="받지 않고 이동"
        onConfirm={() => setModalOpen(false)}
        onClose={() => setModalOpen(false)}
      />

      <Modal
        isOpen={dangerModalOpen}
        title="신고 이력을 삭제하시겠습니까?"
        description="삭제된 신고 이력은 다시 복구할 수 없습니다."
        confirmText="삭제하기"
        cancelText="취소"
        variant="danger"
        onConfirm={() => setDangerModalOpen(false)}
        onClose={() => setDangerModalOpen(false)}
      />
    </div>
  );
};

export default ComponentsPreview;
