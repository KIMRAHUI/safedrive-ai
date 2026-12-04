/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { render, screen, fireEvent, waitFor, act, cleanup, within } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { IntakeStep } from '../../src/components/analysis/IntakeStep';
import { AuthProvider, useAuth } from '../../src/context/AuthContext';
import { api } from '../../src/lib/api';
import {
  setKakaoMapMock,
  resetKakaoMapLoader,
} from '../../src/lib/kakaoMap';

describe('T19-1: Location Picker & Session Auth Unit Tests', () => {
  let mapEventHandlers: { [key: string]: (evt?: any) => void } = {};
  let markerEventHandlers: { [key: string]: (evt?: any) => void } = {};
  let mockMarkerPos: { lat: number; lng: number } = { lat: 37.5665, lng: 126.9780 };
  let coord2AddressMockFn: any;
  let addressSearchMockFn: any;

  beforeEach(() => {
    mapEventHandlers = {};
    markerEventHandlers = {};
    mockMarkerPos = { lat: 37.5665, lng: 126.9780 };
    sessionStorage.clear();
    localStorage.clear();

    coord2AddressMockFn = vi.fn((lng: number, lat: number, callback: Function) => {
      if (lat >= 33.0 && lat <= 38.9 && lng >= 124.5 && lng <= 132.0) {
        callback(
          [
            {
              road_address: { address_name: `서울특별시 중구 세종대로 ${Math.round(lat * 10)}` },
              address: { address_name: '서울특별시 중구 태평로1가 31' },
            },
          ],
          'OK'
        );
      } else {
        callback([], 'ZERO_RESULT');
      }
    });

    addressSearchMockFn = vi.fn((keyword: string, callback: Function) => {
      callback(
        [
          {
            road_address: { address_name: '서울특별시 중구 세종대로 110' },
            address_name: '서울특별시 중구 태평로1가 31',
            x: '126.9780',
            y: '37.5665',
          },
        ],
        'OK'
      );
    });

    const mockMaps = {
      LatLng: function (lat: number, lng: number) {
        return {
          lat,
          lng,
          getLat: () => lat,
          getLng: () => lng,
        };
      },
      Map: vi.fn().mockImplementation(() => ({
        setCenter: vi.fn(),
        relayout: vi.fn(),
      })),
      Marker: vi.fn().mockImplementation((opts: any) => {
        if (opts?.position) {
          mockMarkerPos = {
            lat: typeof opts.position.getLat === 'function' ? opts.position.getLat() : opts.position.lat,
            lng: typeof opts.position.getLng === 'function' ? opts.position.getLng() : opts.position.lng,
          };
        }
        return {
          setMap: vi.fn(),
          setDraggable: vi.fn(),
          setPosition: vi.fn((pos: any) => {
            mockMarkerPos = {
              lat: typeof pos.getLat === 'function' ? pos.getLat() : pos.lat,
              lng: typeof pos.getLng === 'function' ? pos.getLng() : pos.lng,
            };
          }),
          getPosition: vi.fn(() => ({
            lat: mockMarkerPos.lat,
            lng: mockMarkerPos.lng,
            getLat: () => mockMarkerPos.lat,
            getLng: () => mockMarkerPos.lng,
          })),
        };
      }),
      event: {
        addListener: vi.fn((target: any, type: string, cb: Function) => {
          if (type === 'click') {
            mapEventHandlers['click'] = cb;
          }
          if (type === 'dragend') {
            markerEventHandlers['dragend'] = cb;
          }
        }),
      },
      services: {
        Status: { OK: 'OK', ZERO_RESULT: 'ZERO_RESULT', ERROR: 'ERROR' },
        Geocoder: vi.fn().mockImplementation(() => ({
          coord2Address: coord2AddressMockFn,
          addressSearch: addressSearchMockFn,
        })),
        Places: vi.fn().mockImplementation(() => ({
          keywordSearch: vi.fn((kw: string, cb: Function) => {
            cb(
              [
                {
                  road_address_name: '서울특별시 중구 세종대로 110',
                  address_name: '서울특별시 중구 세종대로 110',
                  x: '126.9780',
                  y: '37.5665',
                },
              ],
              'OK'
            );
          }),
        })),
      },
    };

    setKakaoMapMock(mockMaps);
  });

  afterEach(() => {
    cleanup();
    resetKakaoMapLoader();
    vi.restoreAllMocks();
  });

  /* -------------------------------------------------------------------------- */
  /* (a) Map click -> coord2Address called and fills address input               */
  /* -------------------------------------------------------------------------- */
  it('(a) updates location input when map is clicked using coord2Address', async () => {
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-map-1"
          initialStep={3}
          previewMode={false}
        />
      </MemoryRouter>
    );

    // Initial search to display map
    const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
    fireEvent.change(locInput, { target: { value: '세종대로' } });
    fireEvent.click(screen.getByRole('button', { name: '검색' }));

    await waitFor(() => {
      expect(document.getElementById('kakao-map-container')).not.toBeNull();
      expect(mapEventHandlers['click']).toBeDefined();
    });

    // Simulate clicking on the map at coordinates (lat: 37.5670, lng: 126.9785)
    await act(async () => {
      mapEventHandlers['click']({
        latLng: {
          lat: 37.5670,
          lng: 126.9785,
          getLat: () => 37.5670,
          getLng: () => 126.9785,
        },
      });
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(coord2AddressMockFn).toHaveBeenCalledWith(126.9785, 37.5670, expect.any(Function));
      expect(locInput.value).toBe('서울특별시 중구 세종대로 376');
    });
  });

  /* -------------------------------------------------------------------------- */
  /* (b) Marker drag -> coordinates change and update address                  */
  /* -------------------------------------------------------------------------- */
  it('(b) updates location coordinates and address on marker dragend', async () => {
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-map-2"
          initialStep={3}
          previewMode={false}
        />
      </MemoryRouter>
    );

    const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
    fireEvent.change(locInput, { target: { value: '세종대로' } });
    fireEvent.click(screen.getByRole('button', { name: '검색' }));

    await waitFor(() => {
      expect(markerEventHandlers['dragend']).toBeDefined();
    });

    // Move marker position and fire dragend
    mockMarkerPos = { lat: 37.5680, lng: 126.9790 };
    await act(async () => {
      markerEventHandlers['dragend']();
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(coord2AddressMockFn).toHaveBeenCalledWith(126.9790, 37.5680, expect.any(Function));
      expect(locInput.value).toBe('서울특별시 중구 세종대로 376');
    });
  });

  /* -------------------------------------------------------------------------- */
  /* (c) coord2Address failure -> shows friendly error and preserves address    */
  /* -------------------------------------------------------------------------- */
  it('(c) shows friendly error message and preserves previous input when coord2Address fails', async () => {
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-map-3"
          initialStep={3}
          previewMode={false}
        />
      </MemoryRouter>
    );

    const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
    fireEvent.change(locInput, { target: { value: '세종대로' } });
    fireEvent.click(screen.getByRole('button', { name: '검색' }));

    await waitFor(() => {
      expect(locInput.value).toBe('서울특별시 중구 세종대로 110');
      expect(mapEventHandlers['click']).toBeDefined();
    });

    // Simulate clicking in the ocean/overseas (out of Korea range: lat: 10.0, lng: 50.0)
    await act(async () => {
      mapEventHandlers['click']({
        latLng: {
          lat: 10.0,
          lng: 50.0,
          getLat: () => 10.0,
          getLng: () => 50.0,
        },
      });
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(screen.getByText('주소를 찾을 수 없는 위치입니다.')).toBeDefined();
      // Address input is preserved!
      expect(locInput.value).toBe('서울특별시 중구 세종대로 110');
    });
  });

  /* -------------------------------------------------------------------------- */
  /* (d) LocationPickerModal -> opens, selects location, delivers to main input */
  /* -------------------------------------------------------------------------- */
  it('(d) opens LocationPickerModal, selects a location, and delivers to main address input', async () => {
    render(
      <MemoryRouter>
        <IntakeStep
          analysisId="ana-map-4"
          initialStep={3}
          previewMode={false}
        />
      </MemoryRouter>
    );

    const openModalBtn = screen.getByRole('button', { name: '지도에서 찾기' });
    fireEvent.click(openModalBtn);

    // Modal is opened
    const dialog = screen.getByRole('dialog');
    expect(dialog).toBeDefined();
    expect(screen.getByText('지도에서 위치 찾기')).toBeDefined();

    // Type keyword in modal
    const modalSearchInput = screen.getByLabelText('지도 위치 검색어');
    fireEvent.change(modalSearchInput, { target: { value: '강남역' } });
    fireEvent.click(within(dialog).getByRole('button', { name: '검색' }));

    await waitFor(() => {
      expect(screen.getByText('서울특별시 중구 세종대로 110')).toBeDefined();
    });

    // Click confirm button
    const confirmBtn = screen.getByRole('button', { name: '이 위치로 선택' });
    expect(confirmBtn).not.toBeNull();
    fireEvent.click(confirmBtn);

    // Modal closes
    await waitFor(() => {
      expect(screen.queryByRole('dialog')).toBeNull();
    });

    // Main input receives the address
    const locInput = screen.getByLabelText('발생 장소 (도로명 주소)') as HTMLInputElement;
    expect(locInput.value).toBe('서울특별시 중구 세종대로 110');
  });

  /* -------------------------------------------------------------------------- */
  /* (c) Empty sessionStorage (new tab) -> no /me call, logged-out state        */
  /* -------------------------------------------------------------------------- */
  it('(c) empty sessionStorage (new tab) stays logged out without calling /me', async () => {
    sessionStorage.clear();
    const getMeSpy = vi.spyOn(api, 'getMe').mockResolvedValue({
      id: 'usr-1',
      nickname: '홍길동',
      provider: 'kakao',
    });

    function Consumer() {
      const { user, isLoading } = useAuth();
      if (isLoading) return <div>로딩중</div>;
      return <span data-testid="user-name">{user ? user.nickname : '비로그인'}</span>;
    }

    render(
      <AuthProvider>
        <Consumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('user-name').textContent).toBe('비로그인');
    });

    expect(getMeSpy).not.toHaveBeenCalled();
    expect(sessionStorage.getItem('sd_tab_session')).toBeNull();
  });

  /* -------------------------------------------------------------------------- */
  /* (d) With flag present -> calls /me and logs in successfully               */
  /* -------------------------------------------------------------------------- */
  it('(d) calls /me and logs in when sd_tab_session flag is present', async () => {
    sessionStorage.setItem('sd_tab_session', '1');
    const getMeSpy = vi.spyOn(api, 'getMe').mockResolvedValue({
      id: 'usr-1',
      nickname: '홍길동',
      provider: 'kakao',
    });

    function Consumer() {
      const { user, isLoading } = useAuth();
      if (isLoading) return <div>로딩중</div>;
      return <span data-testid="user-name">{user ? user.nickname : '비로그인'}</span>;
    }

    render(
      <AuthProvider>
        <Consumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(getMeSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId('user-name').textContent).toBe('홍길동');
    });

    // Only sd_tab_session is kept, no secret tokens
    expect(sessionStorage.getItem('sd_tab_session')).toBe('1');
    expect(sessionStorage.getItem('token')).toBeNull();
    expect(sessionStorage.getItem('sd_session')).toBeNull();
  });

  /* -------------------------------------------------------------------------- */
  /* (e) Logout clears flag and pending, and purges legacy localStorage         */
  /* -------------------------------------------------------------------------- */
  it('(e) clears sd_tab_session and sd_oauth_pending on logout and purges legacy localStorage', async () => {
    // Put legacy localStorage token and active tab session
    localStorage.setItem('token', 'legacy_token_123');
    sessionStorage.setItem('sd_tab_session', '1');
    sessionStorage.setItem('sd_oauth_pending', '1');

    vi.spyOn(api, 'getMe').mockResolvedValue({
      id: 'usr-1',
      nickname: '홍길동',
      provider: 'kakao',
    });
    const logoutSpy = vi.spyOn(api, 'logout').mockResolvedValue(undefined);

    function Consumer() {
      const { user, logout, isLoading } = useAuth();
      if (isLoading) return <div>로딩중</div>;
      return (
        <div>
          <span data-testid="user-name">{user ? user.nickname : '비로그인'}</span>
          <button onClick={() => logout()}>로그아웃</button>
        </div>
      );
    }

    render(
      <AuthProvider>
        <Consumer />
      </AuthProvider>
    );

    // Initial mount purges legacy localStorage
    await waitFor(() => {
      expect(localStorage.getItem('token')).toBeNull();
      expect(screen.getByTestId('user-name').textContent).toBe('홍길동');
    });

    // Trigger logout
    fireEvent.click(screen.getByText('로그아웃'));

    await waitFor(() => {
      expect(logoutSpy).toHaveBeenCalledTimes(1);
      expect(sessionStorage.getItem('sd_tab_session')).toBeNull();
      expect(sessionStorage.getItem('sd_oauth_pending')).toBeNull();
      expect(screen.getByTestId('user-name').textContent).toBe('비로그인');
    });
  });
});
