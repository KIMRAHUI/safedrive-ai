import React from 'react';
import { useSearchParams } from 'react-router-dom';
import { KakaoIcon, NaverIcon } from '../components/common/Icons';
import { Header } from '../components/common/Header';
import { Footer } from '../components/common/Footer';
import { KAKAO_LOGIN_URL, NAVER_LOGIN_URL } from '../lib/api';

export interface LoginPageProps {
  kakaoLoginUrl?: string;
  naverLoginUrl?: string;
  previewMode?: boolean;
  errorCode?: string;
}

export const getLoginErrorMessage = (errorParam: string | null | undefined): string | null => {
  if (!errorParam) return null;
  if (errorParam === 'cancelled') {
    return '로그인이 취소되었습니다. 다시 시도해 주세요.';
  }
  if (errorParam === 'state' || errorParam === 'code') {
    return '로그인 정보가 만료되었거나 올바르지 않습니다. 다시 시도해 주세요.';
  }
  return '로그인 중 문제가 생겼습니다. 잠시 후 다시 시도해 주세요.';
};

export const LoginPage: React.FC<LoginPageProps> = ({
  kakaoLoginUrl = KAKAO_LOGIN_URL,
  naverLoginUrl = NAVER_LOGIN_URL,
  previewMode = false,
  errorCode,
}) => {
  const [searchParams] = useSearchParams();
  const errorParam = errorCode !== undefined ? errorCode : searchParams.get('error');
  const errorMessage = getLoginErrorMessage(errorParam);

  const handleOAuthClick = () => {
    try {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.setItem('sd_oauth_pending', '1');
      }
    } catch {
      // Ignore
    }
  };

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
      <Header variant="login" />
      <main
        style={{
          flex: 1,
          padding: '48px 16px',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
        }}
      >
        <div
          className="sd-card"
          style={{
            width: '100%',
            maxWidth: '440px',
            boxSizing: 'border-box',
            padding: '40px 32px',
            background: '#ffffff',
            borderRadius: '12px',
            display: 'flex',
            flexDirection: 'column',
            gap: '24px',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>로그인</h1>
            <p style={{ margin: 0, fontSize: '17px', lineHeight: 1.6, color: '#464c53' }}>
              카카오 또는 네이버 계정으로 시작합니다. 이름, 이메일, 전화번호는 받지 않습니다.
            </p>
          </div>
          {errorMessage && (
            <div
              role="alert"
              style={{
                padding: '12px 16px',
                background: '#fef3f2',
                border: '1px solid #fee4e2',
                borderRadius: '6px',
                color: '#bd2c0f',
                fontSize: '15px',
                lineHeight: 1.5,
                fontWeight: 500,
              }}
            >
              {errorMessage}
            </div>
          )}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {previewMode ? (
              <a
                href="#kakao"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  minHeight: '52px',
                  borderRadius: '6px',
                  background: '#fee500',
                  color: '#191919',
                  textDecoration: 'none',
                  fontSize: '17px',
                  fontWeight: 500,
                }}
              >
                <KakaoIcon size={18} />
                카카오 로그인
              </a>
            ) : (
              <a
                href={kakaoLoginUrl}
                onClick={handleOAuthClick}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  minHeight: '52px',
                  borderRadius: '6px',
                  background: '#fee500',
                  color: '#191919',
                  textDecoration: 'none',
                  fontSize: '17px',
                  fontWeight: 500,
                }}
              >
                <KakaoIcon size={18} />
                카카오 로그인
              </a>
            )}
            {previewMode ? (
              <a
                href="#naver"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  minHeight: '52px',
                  borderRadius: '6px',
                  background: '#03c75a',
                  color: '#ffffff',
                  textDecoration: 'none',
                  fontSize: '17px',
                  fontWeight: 500,
                }}
              >
                <NaverIcon size={16} />
                네이버 로그인
              </a>
            ) : (
              <a
                href={naverLoginUrl}
                onClick={handleOAuthClick}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  minHeight: '52px',
                  borderRadius: '6px',
                  background: '#03c75a',
                  color: '#ffffff',
                  textDecoration: 'none',
                  fontSize: '17px',
                  fontWeight: 500,
                }}
              >
                <NaverIcon size={16} />
                네이버 로그인
              </a>
            )}
          </div>
          <p style={{ margin: 0, fontSize: '13px', lineHeight: 1.6, color: '#58616a' }}>
            카카오와 네이버 계정은 서로 다른 계정으로 관리됩니다. 처음 로그인하면 닉네임을 정합니다.
          </p>
        </div>
      </main>
      <Footer />
    </div>
  );
};
