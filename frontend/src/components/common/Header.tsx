import React from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { LogoIcon } from './Icons';
import { api } from '../../lib/api';

export type HeaderVariant = 'landing' | 'login' | 'nickname' | 'app';

export interface HeaderProps {
  variant?: HeaderVariant;
  nickname?: string;
  onLogout?: () => void;
  className?: string;
  activeTab?: 'upload' | 'history';
  showLogout?: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  variant = 'app',
  nickname,
  onLogout,
  className = '',
  activeTab,
  showLogout = true,
}) => {
  const location = useLocation();
  const navigate = useNavigate();

  const handleLogoutClick = async () => {
    if (onLogout) {
      await onLogout();
      return;
    }
    try {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.removeItem('sd_tab_session');
        window.sessionStorage.removeItem('sd_oauth_pending');
      }
      await api.logout();
    } catch {
      // ignore logout errors
    }
    navigate('/');
  };

  if (variant === 'landing') {
    return (
      <header
        style={{
          background: '#ffffff',
          borderBottom: '1px solid #e6e8ea',
        }}
        className={className}
      >
        <div
          style={{
            maxWidth: '1120px',
            margin: '0 auto',
            padding: '0 24px',
            minHeight: '64px',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            boxSizing: 'content-box',
          }}
        >
          <Link
            to="/home"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              minHeight: '44px',
              gap: '10px',
              textDecoration: 'none',
            }}
          >
            <LogoIcon size={28} />
            <span style={{ fontSize: '19px', fontWeight: 700, color: '#052561' }}>SafeDrive AI</span>
          </Link>
          <Link
            to="/login"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              minHeight: '44px',
              padding: '0 16px',
              border: '1px solid #cdd1d5',
              borderRadius: '6px',
              background: '#ffffff',
              color: '#33363d',
              textDecoration: 'none',
              fontSize: '15px',
              fontWeight: 500,
            }}
          >
            로그인
          </Link>
        </div>
      </header>
    );
  }

  if (variant === 'login') {
    return (
      <header
        style={{
          borderBottom: '1px solid #e6e8ea',
          background: '#ffffff',
        }}
        className={className}
      >
        <div
          style={{
            maxWidth: '1120px',
            margin: '0 auto',
            padding: '0 24px',
            minHeight: '64px',
            display: 'flex',
            alignItems: 'center',
            boxSizing: 'content-box',
          }}
        >
          <Link
            to="/home"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              minHeight: '44px',
              fontSize: '19px',
              fontWeight: 700,
              color: '#052561',
              textDecoration: 'none',
            }}
          >
            SafeDrive AI
          </Link>
        </div>
      </header>
    );
  }

  if (variant === 'nickname') {
    return (
      <header
        style={{
          borderBottom: '1px solid #e6e8ea',
          background: '#ffffff',
        }}
        className={className}
      >
        <div
          style={{
            maxWidth: '1120px',
            margin: '0 auto',
            padding: '0 24px',
            minHeight: '64px',
            display: 'flex',
            alignItems: 'center',
            boxSizing: 'content-box',
          }}
        >
          <Link
            to="/home"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              minHeight: '44px',
              fontSize: '19px',
              fontWeight: 700,
              color: '#052561',
              textDecoration: 'none',
            }}
          >
            SafeDrive AI
          </Link>
        </div>
      </header>
    );
  }

  // variant === 'app'
  const isHistoryActive =
    activeTab === 'history' ||
    (!activeTab &&
      (location.pathname.startsWith('/reports') ||
        (Boolean(import.meta.env.DEV) && location.pathname.includes('Web-History'))));
  const isUploadActive =
    activeTab === 'upload' ||
    (!activeTab &&
      !isHistoryActive &&
      (location.pathname === '/' ||
        location.pathname.startsWith('/analyses') ||
        (Boolean(import.meta.env.DEV) && location.pathname.startsWith('/__preview/Web-'))));

  return (
    <header
      style={{
        borderBottom: '1px solid #e6e8ea',
        background: '#ffffff',
      }}
      className={className}
    >
      <div
        className="sd-header-inner"
        style={{
          maxWidth: '1120px',
          margin: '0 auto',
          padding: '0 24px',
          minHeight: '64px',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          gap: '8px 32px',
          boxSizing: 'content-box',
        }}
      >
        <Link
          to="/home"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '10px',
            minHeight: '44px',
            fontSize: '19px',
            fontWeight: 700,
            letterSpacing: '-0.01em',
            color: '#052561',
            textDecoration: 'none',
          }}
        >
          <LogoIcon size={26} />
          SafeDrive AI
        </Link>
        <nav style={{ display: 'flex', gap: '24px', alignSelf: 'stretch' }}>
          <Link
            to="/"
            style={{
              display: 'flex',
              alignItems: 'center',
              minHeight: '44px',
              fontSize: '17px',
              fontWeight: isUploadActive ? 700 : 500,
              color: isUploadActive ? '#0b50d0' : '#464c53',
              textDecoration: 'none',
              borderBottom: isUploadActive ? '2px solid #0b50d0' : '2px solid transparent',
              boxSizing: 'content-box',
            }}
          >
            신고 작성
          </Link>
          <Link
            to="/reports"
            style={{
              display: 'flex',
              alignItems: 'center',
              minHeight: '44px',
              fontSize: '17px',
              fontWeight: isHistoryActive ? 700 : 500,
              color: isHistoryActive ? '#0b50d0' : '#464c53',
              textDecoration: 'none',
              borderBottom: isHistoryActive ? '2px solid #0b50d0' : '2px solid transparent',
              boxSizing: 'content-box',
            }}
          >
            신고 이력
          </Link>
        </nav>
        {!showLogout ? (
          <div style={{ marginLeft: 'auto', fontSize: '15px', color: '#464c53' }}>
            {nickname ? `${nickname} 님` : ''}
          </div>
        ) : (
          <div
            style={{
              marginLeft: 'auto',
              display: 'flex',
              alignItems: 'center',
              gap: '16px',
              fontSize: '15px',
              color: '#464c53',
            }}
          >
            <span>{nickname ? `${nickname} 님` : ''}</span>
            <button
              onClick={handleLogoutClick}
              className="sd-btn-secondary"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                minHeight: '36px',
                padding: '0 12px',
                color: '#464c53',
                background: '#ffffff',
                border: '1px solid #e6e8ea',
                borderRadius: '6px',
                cursor: 'pointer',
                fontFamily: 'inherit',
                fontSize: '14px',
                fontWeight: 500,
              }}
            >
              로그아웃
            </button>
          </div>
        )}
      </div>
    </header>
  );
};
