import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Header } from '../common/Header';

export interface AnalysisErrorViewProps {
  title?: string;
  message?: string;
  nickname?: string;
}

export const AnalysisErrorView: React.FC<AnalysisErrorViewProps> = ({
  title = '분석을 불러올 수 없습니다',
  message = '분석이 만료되었거나 찾을 수 없습니다. 다시 시도해 주세요.',
  nickname = '사용자',
}) => {
  const navigate = useNavigate();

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
      <Header variant="app" nickname={nickname} />
      <main
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          alignItems: 'center',
          padding: '40px 16px',
          boxSizing: 'border-box',
        }}
      >
        <div
          style={{
            width: '100%',
            maxWidth: '540px',
            padding: '32px',
            boxSizing: 'border-box',
            display: 'flex',
            flexDirection: 'column',
            gap: '20px',
            alignItems: 'center',
            textAlign: 'center',
            background: '#ffffff',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
          }}
        >
          <div
            style={{
              width: '56px',
              height: '56px',
              borderRadius: '50%',
              background: '#f4f5f6',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <svg
              aria-hidden="true"
              width="28"
              height="28"
              viewBox="0 0 24 24"
              fill="none"
              stroke="#58616a"
              strokeWidth="2"
              strokeLinecap="round"
            >
              <circle cx="12" cy="12" r="9" />
              <path d="M12 8v4M12 16h.01" />
            </svg>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <h1 style={{ margin: 0, fontSize: '20px', fontWeight: 700 }}>{title}</h1>
            <p style={{ margin: 0, fontSize: '15px', color: '#58616a', lineHeight: 1.6 }}>{message}</p>
          </div>
          <button
            type="button"
            onClick={() => navigate('/')}
            style={{
              minHeight: '48px',
              padding: '0 24px',
              borderRadius: '6px',
              background: '#256ef4',
              color: '#ffffff',
              border: 0,
              fontSize: '17px',
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            처음으로
          </button>
        </div>
      </main>
    </div>
  );
};
