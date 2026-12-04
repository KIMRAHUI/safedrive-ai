import React from 'react';
import { Header } from '../components/common/Header';
import { Footer } from '../components/common/Footer';
import { useAuth } from '../context/AuthContext';

export const AnalysesPlaceholderPage: React.FC = () => {
  const { user, logout } = useAuth();

  return (
    <div
      style={{
        minHeight: '900px',
        background: '#f4f5f6',
        color: '#1e2124',
        fontFamily: "'Pretendard GOV', sans-serif",
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <Header
        variant="app"
        nickname={user?.nickname || '사용자'}
        onLogout={logout}
      />
      <main
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '48px 16px',
        }}
      >
        <div
          style={{
            maxWidth: '520px',
            textAlign: 'center',
            background: '#ffffff',
            padding: '40px 32px',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
          }}
        >
          <h1 style={{ fontSize: '24px', fontWeight: 700, margin: '0 0 12px' }}>
            문진 및 분석 화면 준비 중
          </h1>
          <p style={{ fontSize: '17px', color: '#464c53', margin: 0, lineHeight: 1.6 }}>
            문진 대화와 장면 고르기, 초안 검토 기능은 다음 단계(T15)에서 연결됩니다.
          </p>
        </div>
      </main>
      <Footer background="#f4f5f6" />
    </div>
  );
};

export const HistoryPlaceholderPage: React.FC = () => {
  const { user, logout } = useAuth();

  return (
    <div
      style={{
        minHeight: '900px',
        background: '#f4f5f6',
        color: '#1e2124',
        fontFamily: "'Pretendard GOV', sans-serif",
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <Header
        variant="app"
        nickname={user?.nickname || '사용자'}
        onLogout={logout}
      />
      <main
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '48px 16px',
        }}
      >
        <div
          style={{
            maxWidth: '520px',
            textAlign: 'center',
            background: '#ffffff',
            padding: '40px 32px',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
          }}
        >
          <h1 style={{ fontSize: '24px', fontWeight: 700, margin: '0 0 12px' }}>
            신고 이력 준비 중
          </h1>
          <p style={{ fontSize: '17px', color: '#464c53', margin: 0, lineHeight: 1.6 }}>
            신고 이력 조회 및 관리 기능은 다음 단계(T16)에서 연결됩니다.
          </p>
        </div>
      </main>
      <Footer background="#f4f5f6" />
    </div>
  );
};
