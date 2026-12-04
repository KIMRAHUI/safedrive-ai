import React, { createContext, useContext, useEffect, useState } from 'react';
import { api, User, onApiError } from '../lib/api';
import { Modal } from '../components/common/Modal';

// Clean up legacy localStorage tokens once on app initialization
try {
  if (typeof window !== 'undefined' && window.localStorage) {
    window.localStorage.removeItem('token');
    window.localStorage.removeItem('sd_token');
    window.localStorage.removeItem('sd_session');
    window.localStorage.removeItem('access_token');
  }
} catch {
  // Ignore in restricted environments
}

interface AuthContextValue {
  user: User | null;
  isLoading: boolean;
  setUser: React.Dispatch<React.SetStateAction<User | null>>;
  refreshUser: () => Promise<User | null>;
  logout: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [modalError, setModalError] = useState<{ title: string; message: string } | null>(null);

  // Requirement: Clean up legacy localStorage tokens on app start
  useEffect(() => {
    if (typeof window !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.removeItem('token');
        window.localStorage.removeItem('sd_session');
      } catch {
        // ignore storage errors
      }
    }
  }, []);

  // 한계: 쿠키는 브라우저 전체 종료까지 유효하므로, 탭을 닫으면 화면은 로그아웃되지만 같은 브라우저에서 쿠키는 남아 있다. 서버 쪽 세션 무효화는 하지 않는다.
  const refreshUser = async (): Promise<User | null> => {
    // Purge any legacy localStorage tokens
    if (typeof window !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.removeItem('token');
        window.localStorage.removeItem('sd_session');
      } catch {
        // ignore
      }
    }

    // 플래그(sd_tab_session === '1') 또는 sd_oauth_pending이 있을 때만 /me를 호출
    const hasSession =
      typeof window !== 'undefined' &&
      Boolean(
        window.sessionStorage?.getItem('sd_tab_session') === '1' ||
        window.sessionStorage?.getItem('sd_oauth_pending')
      );

    if (!hasSession) {
      setUser(null);
      setIsLoading(false);
      return null;
    }

    try {
      const data = await api.getMe();
      setUser(data);
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.setItem('sd_tab_session', '1');
        window.sessionStorage.removeItem('sd_oauth_pending');
      }
      return data;
    } catch {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.removeItem('sd_tab_session');
        window.sessionStorage.removeItem('sd_oauth_pending');
      }
      setUser(null);
      return null;
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (import.meta.env.DEV && typeof window !== 'undefined' && window.location.pathname.startsWith('/__preview')) {
      setIsLoading(false);
      return;
    }

    refreshUser();

    const unsubscribe = onApiError((err) => {
      setModalError(err);
    });

    return unsubscribe;
  }, []);

  const logout = async () => {
    try {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.removeItem('sd_tab_session');
        window.sessionStorage.removeItem('sd_oauth_pending');
      }
      await api.logout();
    } catch {
      // Ignore logout errors
    } finally {
      setUser(null);
    }
  };

  return (
    <AuthContext.Provider value={{ user, isLoading, setUser, refreshUser, logout }}>
      {children}
      <Modal
        isOpen={!!modalError}
        title={modalError?.title || '오류'}
        description={modalError?.message}
        confirmText="확인"
        onConfirm={() => setModalError(null)}
        onClose={() => setModalError(null)}
      />
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

export const useOptionalAuth = () => {
  return useContext(AuthContext);
};
