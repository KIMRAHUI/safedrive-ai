/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act, waitFor, cleanup } from '@testing-library/react';
import { MemoryRouter, Routes, Route, useNavigate } from 'react-router-dom';
import { LoginPage } from '../../src/pages/LoginPage';
import { ScrollToTop } from '../../src/components/common/ScrollToTop';
import { Header } from '../../src/components/common/Header';
import { LandingPage } from '../../src/pages/LandingPage';
import { AnalysisPage } from '../../src/pages/AnalysisPage';
import { api } from '../../src/lib/api';

// Mock contexts for AnalysisPage
vi.mock('../../src/context/UploadContext', () => ({
  useUpload: () => ({ selectedFile: null }),
}));

vi.mock('../../src/context/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'u1', nickname: '안전운전123' }, logout: vi.fn() }),
  useOptionalAuth: () => ({ user: { id: 'u1', nickname: '안전운전123' }, logout: vi.fn() }),
}));

class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  onmessage: ((ev: MessageEvent) => any) | null = null;
  onerror: ((ev: any) => any) | null = null;
  listeners: Record<string, Function[]> = {};
  closed: boolean = false;

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: Function) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(listener);
  }

  removeEventListener(type: string, listener: Function) {
    if (!this.listeners[type]) return;
    this.listeners[type] = this.listeners[type].filter((l) => l !== listener);
  }

  emit(type: string, data: any) {
    const event = { data: JSON.stringify(data) } as MessageEvent;
    if (this.listeners[type]) {
      this.listeners[type].forEach((l) => l(event));
    }
    if (type === 'message' && this.onmessage) {
      this.onmessage(event);
    }
  }

  close() {
    this.closed = true;
  }
}

describe('Task 3/3 Enhancements Unit Tests', () => {
  beforeEach(() => {
    MockEventSource.instances = [];
    (global as any).EventSource = MockEventSource;
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  // 1. LoginPage error handling
  describe('LoginPage error banner', () => {
    it('renders cancelled error message when ?error=cancelled', () => {
      render(
        <MemoryRouter initialEntries={['/login?error=cancelled']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.getByRole('alert').textContent).toContain('로그인이 취소되었습니다. 다시 시도해 주세요.');
    });

    it('renders provider error message when ?error=provider', () => {
      render(
        <MemoryRouter initialEntries={['/login?error=provider']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.getByRole('alert').textContent).toContain('로그인 중 문제가 생겼습니다. 잠시 후 다시 시도해 주세요.');
    });

    it('renders state error message when ?error=state', () => {
      render(
        <MemoryRouter initialEntries={['/login?error=state']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.getByRole('alert').textContent).toContain('로그인 정보가 만료되었거나 올바르지 않습니다. 다시 시도해 주세요.');
    });

    it('renders code error message when ?error=code', () => {
      render(
        <MemoryRouter initialEntries={['/login?error=code']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.getByRole('alert').textContent).toContain('로그인 정보가 만료되었거나 올바르지 않습니다. 다시 시도해 주세요.');
    });

    it('renders provider message when ?error=unknown_error', () => {
      render(
        <MemoryRouter initialEntries={['/login?error=unknown_error']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.getByRole('alert').textContent).toContain('로그인 중 문제가 생겼습니다. 잠시 후 다시 시도해 주세요.');
    });

    it('does not render alert when there is no error query', () => {
      render(
        <MemoryRouter initialEntries={['/login']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </MemoryRouter>
      );
      expect(screen.queryByRole('alert')).toBeNull();
    });
  });

  // 2. ScrollToTop
  describe('ScrollToTop', () => {
    it('calls window.scrollTo(0, 0) when pathname changes, but not on query param change', () => {
      const scrollToSpy = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});

      let navigateFn: any;
      const NavigationHelper = () => {
        const navigate = useNavigate();
        navigateFn = navigate;
        return <div>Navigation Test</div>;
      };

      render(
        <MemoryRouter initialEntries={['/first']}>
          <ScrollToTop />
          <NavigationHelper />
        </MemoryRouter>
      );

      expect(scrollToSpy).toHaveBeenCalledWith(0, 0);
      scrollToSpy.mockClear();

      // Change search query only
      act(() => {
        navigateFn('/first?tab=2');
      });
      expect(scrollToSpy).not.toHaveBeenCalled();

      // Change pathname
      act(() => {
        navigateFn('/second');
      });
      expect(scrollToSpy).toHaveBeenCalledWith(0, 0);
    });
  });

  // 3. Logo & LandingPage CTA
  describe('Logo click and LandingPage CTA', () => {
    it('Header logos link to /home in landing, app, and login variants', () => {
      const { unmount } = render(
        <MemoryRouter>
          <Header variant="app" nickname="홍길동" />
        </MemoryRouter>
      );
      const appLogo = screen.getByRole('link', { name: 'SafeDrive AI' });
      expect(appLogo.getAttribute('href')).toBe('/home');
      unmount();

      render(
        <MemoryRouter>
          <Header variant="landing" />
        </MemoryRouter>
      );
      const landingLogo = screen.getByRole('link', { name: 'SafeDrive AI' });
      expect(landingLogo.getAttribute('href')).toBe('/home');
    });

    it('LandingPage CTA links to / when logged in, and /login when not', () => {
      const loggedInUser = { id: 'u1', provider: 'kakao', nickname: '길동이' };

      const { unmount } = render(
        <MemoryRouter>
          <LandingPage user={loggedInUser} />
        </MemoryRouter>
      );
      const ctaLoggedIn = screen.getByRole('link', { name: '신고 초안 작성하기' });
      expect(ctaLoggedIn.getAttribute('href')).toBe('/');
      unmount();

      render(
        <MemoryRouter>
          <LandingPage user={null} />
        </MemoryRouter>
      );
      const ctaLoggedOut = screen.getByRole('link', { name: '신고 초안 작성하기' });
      expect(ctaLoggedOut.getAttribute('href')).toBe('/login');
    });
  });

  // 4. Drafting Stages and Timer
  describe('Drafting progress stages and timer', () => {
    it('transitions stages on node SSE events and displays delay warning after 60 seconds', async () => {
      vi.useFakeTimers();

      vi.spyOn(api, 'getAnalysis').mockResolvedValue({
        id: 'ana-drafting-1',
        status: 'drafting',
        violation_type: 'center_line',
        video_meta: { duration_sec: 10, fps: 5 },
      } as any);

      render(
        <MemoryRouter initialEntries={['/analyses/ana-drafting-1']}>
          <Routes>
            <Route path="/analyses/:id" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      );

      // Wait for analysis to load into drafting step
      await act(async () => {
        await Promise.resolve();
      });

      expect(screen.getByText('신고 초안 생성 중')).toBeDefined();

      // Check initial stage statuses
      const stage1 = screen.getByTestId('drafting-stage-build_evidence');
      const stage2 = screen.getByTestId('drafting-stage-retrieve_law');
      const stage3 = screen.getByTestId('drafting-stage-generate_draft');
      const stage4 = screen.getByTestId('drafting-stage-verify_draft');

      expect(stage1.getAttribute('data-status')).toBe('active');
      expect(stage2.getAttribute('data-status')).toBe('waiting');
      expect(stage3.getAttribute('data-status')).toBe('waiting');
      expect(stage4.getAttribute('data-status')).toBe('waiting');

      expect(screen.getByTestId('elapsed-timer').textContent).toContain('0초 경과');
      expect(screen.queryByTestId('delayed-notice')).toBeNull();

      // Advance timer by 5 seconds
      act(() => {
        vi.advanceTimersByTime(5000);
      });
      expect(screen.getByTestId('elapsed-timer').textContent).toContain('5초 경과');
      expect(screen.queryByTestId('delayed-notice')).toBeNull();

      // Simulate SSE node event: build_evidence done
      const sse = MockEventSource.instances[0];
      expect(sse).toBeDefined();

      act(() => {
        sse.emit('node', { step: 'build_evidence', status: 'done' });
      });

      // Stage 1 should be done, Stage 2 should be active
      expect(stage1.getAttribute('data-status')).toBe('done');
      expect(stage2.getAttribute('data-status')).toBe('active');
      expect(stage3.getAttribute('data-status')).toBe('waiting');

      // Simulate SSE node event: retrieve_law done
      act(() => {
        sse.emit('node', { step: 'retrieve_law', status: 'done' });
      });
      expect(stage2.getAttribute('data-status')).toBe('done');
      expect(stage3.getAttribute('data-status')).toBe('active');

      // Advance time past 60 seconds (total 65s)
      act(() => {
        vi.advanceTimersByTime(60000);
      });
      expect(screen.getByTestId('elapsed-timer').textContent).toContain('65초 경과');
      expect(screen.getByTestId('delayed-notice').textContent).toContain('평소보다 오래 걸리고 있습니다. 잠시만 더 기다려 주세요.');
    });
  });
});
