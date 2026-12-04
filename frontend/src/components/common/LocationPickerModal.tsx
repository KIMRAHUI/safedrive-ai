import React, { useState, useEffect, useRef } from 'react';
import {
  searchKakaoLocation,
  coord2Address,
  renderKakaoMap,
  KakaoLocationResult,
  isWithinKoreaCoordinates,
} from '../../lib/kakaoMap';

export interface LocationPickerModalProps {
  isOpen: boolean;
  initialAddress?: string;
  initialLat?: number | null;
  initialLng?: number | null;
  onConfirm: (selected: { address: string; lat: number; lng: number }) => void;
  onClose: () => void;
}

export const LocationPickerModal: React.FC<LocationPickerModalProps> = ({
  isOpen,
  initialAddress = '',
  initialLat,
  initialLng,
  onConfirm,
  onClose,
}) => {
  // Center of Seoul City Hall as fallback (SPEC 14-4)
  const defaultLat = 37.5665;
  const defaultLng = 126.9780;

  const [searchKeyword, setSearchKeyword] = useState<string>('');
  const [currentAddress, setCurrentAddress] = useState<string>(initialAddress);
  const [currentLat, setCurrentLat] = useState<number>(initialLat || defaultLat);
  const [currentLng, setCurrentLng] = useState<number>(initialLng || defaultLng);
  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string>('');

  const modalRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<any>(null);
  const previousActiveElementRef = useRef<HTMLElement | null>(null);

  // Sync state when modal opens
  useEffect(() => {
    if (isOpen) {
      previousActiveElementRef.current = document.activeElement as HTMLElement | null;
      const lat = initialLat && isWithinKoreaCoordinates(initialLat, initialLng || defaultLng)
        ? initialLat
        : defaultLat;
      const lng = initialLng && isWithinKoreaCoordinates(lat, initialLng)
        ? initialLng
        : defaultLng;

      setCurrentAddress(initialAddress || '');
      setCurrentLat(lat);
      setCurrentLng(lng);
      setSearchKeyword('');
      setErrorMessage('');

      // Auto focus search input
      setTimeout(() => {
        searchInputRef.current?.focus();
      }, 50);

      // Render map after DOM is ready
      setTimeout(async () => {
        if (mapContainerRef.current) {
          try {
            const map = await renderKakaoMap(
              mapContainerRef.current,
              lat,
              lng,
              handleCoordinateChange,
              true
            );
            mapInstanceRef.current = map;

            // If no initial address but we have lat/lng, resolve address
            if (!initialAddress) {
              try {
                const res = await coord2Address(lat, lng);
                setCurrentAddress(res.roadAddress);
              } catch {
                // Ignore initial geocoding error
              }
            }
          } catch {
            setErrorMessage('지도 서비스를 불러올 수 없습니다. 도로명 주소를 직접 입력해 주세요.');
          }
        }
      }, 100);
    } else {
      if (previousActiveElementRef.current) {
        previousActiveElementRef.current.focus?.();
        previousActiveElementRef.current = null;
      }
    }
  }, [isOpen, initialAddress, initialLat, initialLng]);

  // Handle Coordinate Change (Map click or Marker drag)
  const handleCoordinateChange = async (lat: number, lng: number) => {
    setCurrentLat(lat);
    setCurrentLng(lng);
    setErrorMessage('');

    try {
      const res = await coord2Address(lat, lng);
      setCurrentAddress(res.roadAddress);
    } catch (err: any) {
      setErrorMessage(
        err?.message || '주소를 확인할 수 없는 위치입니다. 대한민국 내 유효한 육지 위치를 선택해 주세요.'
      );
    }
  };

  // Keyword Search inside Modal
  const handleSearch = async () => {
    if (!searchKeyword.trim()) {
      setErrorMessage('검색할 장소나 주소를 입력해 주세요.');
      return;
    }
    setErrorMessage('');
    setIsSearching(true);

    try {
      const res: KakaoLocationResult = await searchKakaoLocation(searchKeyword.trim());
      setCurrentAddress(res.roadAddress);
      setCurrentLat(res.lat);
      setCurrentLng(res.lng);

      if (mapContainerRef.current) {
        try {
          const map = await renderKakaoMap(
            mapContainerRef.current,
            res.lat,
            res.lng,
            handleCoordinateChange,
            true
          );
          mapInstanceRef.current = map;
        } catch {
          // ignore map render error
        }
      }
    } catch (err: any) {
      setErrorMessage(err?.message || '검색 결과를 찾을 수 없습니다.');
    } finally {
      setIsSearching(false);
    }
  };

  // Confirm selection
  const handleConfirm = () => {
    if (!currentAddress.trim()) {
      setErrorMessage('선택된 주소가 없습니다. 지도를 클릭하거나 검색하여 위치를 지정해 주세요.');
      return;
    }
    onConfirm({
      address: currentAddress.trim(),
      lat: currentLat,
      lng: currentLng,
    });
    onClose();
  };

  // Accessibility: Esc key close & Focus Trap
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key === 'Tab' && modalRef.current) {
        const focusableElements = modalRef.current.querySelectorAll<HTMLElement>(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
        );
        if (focusableElements.length === 0) return;

        const firstElement = focusableElements[0];
        const lastElement = focusableElements[focusableElements.length - 1];

        if (e.shiftKey) {
          if (document.activeElement === firstElement) {
            e.preventDefault();
            lastElement.focus();
          }
        } else {
          if (document.activeElement === lastElement) {
            e.preventDefault();
            firstElement.focus();
          }
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="location-modal-title"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 1000,
        backgroundColor: 'rgba(0, 0, 0, 0.55)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '16px',
        boxSizing: 'border-box',
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={modalRef}
        style={{
          width: '100%',
          maxWidth: '560px',
          maxHeight: '92vh',
          background: '#ffffff',
          borderRadius: '12px',
          boxShadow: '0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04)',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          boxSizing: 'border-box',
        }}
      >
        {/* Header */}
        <div
          style={{
            padding: '20px 24px 16px',
            borderBottom: '1px solid #e6e8ea',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <h2
            id="location-modal-title"
            style={{
              margin: 0,
              fontSize: '20px',
              fontWeight: 700,
              color: '#1e2124',
            }}
          >
            지도에서 위치 찾기
          </h2>
          <button
            type="button"
            aria-label="닫기"
            onClick={onClose}
            style={{
              background: 'transparent',
              border: 0,
              fontSize: '24px',
              lineHeight: 1,
              color: '#707c87',
              cursor: 'pointer',
              padding: '4px 8px',
            }}
          >
            ✕
          </button>
        </div>

        {/* Modal Body */}
        <div
          style={{
            padding: '16px 24px',
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}
        >
          {/* Keyword Search Bar */}
          <div style={{ display: 'flex', gap: '8px' }}>
            <input
              ref={searchInputRef}
              type="text"
              value={searchKeyword}
              onChange={(e) => setSearchKeyword(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleSearch();
                }
              }}
              placeholder="장소나 주소 검색 (예: 강남역, 세종대로)"
              aria-label="지도 위치 검색어"
              style={{
                flex: 1,
                minWidth: 0,
                height: '44px',
                padding: '0 12px',
                border: '1px solid #8a949e',
                borderRadius: '6px',
                fontSize: '15px',
                fontFamily: 'inherit',
                color: '#1e2124',
                boxSizing: 'border-box',
              }}
            />
            <button
              type="button"
              onClick={handleSearch}
              disabled={isSearching}
              style={{
                height: '44px',
                padding: '0 16px',
                border: '1px solid #256ef4',
                borderRadius: '6px',
                background: '#ffffff',
                color: '#0b50d0',
                fontFamily: 'inherit',
                fontSize: '15px',
                fontWeight: 700,
                cursor: isSearching ? 'not-allowed' : 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              {isSearching ? '검색 중' : '검색'}
            </button>
          </div>

          <div style={{ fontSize: '13px', color: '#58616a', lineHeight: 1.4 }}>
            지도를 클릭하거나 핀을 드래그해 정확한 위치를 맞출 수 있습니다.
          </div>

          {/* Interactive Map Container */}
          <div
            id="modal-kakao-map-container"
            ref={mapContainerRef}
            style={{
              width: '100%',
              height: '300px',
              borderRadius: '8px',
              border: '1px solid #cdd1d5',
              background: '#e6e8ea',
              position: 'relative',
              overflow: 'hidden',
              touchAction: 'none',
            }}
          />

          {/* Error Message */}
          {errorMessage && (
            <div
              role="alert"
              style={{
                padding: '10px 14px',
                background: '#fef3f2',
                border: '1px solid #fee4e2',
                borderRadius: '6px',
                color: '#bd2c0f',
                fontSize: '14px',
                lineHeight: 1.4,
              }}
            >
              {errorMessage}
            </div>
          )}

          {/* Address Preview Box */}
          <div
            style={{
              padding: '12px 14px',
              background: '#f4f5f6',
              borderRadius: '8px',
              display: 'flex',
              flexDirection: 'column',
              gap: '4px',
            }}
          >
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#58616a' }}>
              선택된 위치
            </span>
            <span
              style={{
                fontSize: '15px',
                fontWeight: 600,
                color: currentAddress ? '#1e2124' : '#8a949e',
                wordBreak: 'break-all',
              }}
            >
              {currentAddress || '지도를 클릭해 위치를 선택해 주세요'}
            </span>
          </div>
        </div>

        {/* Footer Actions */}
        <div
          style={{
            padding: '14px 24px 20px',
            borderTop: '1px solid #e6e8ea',
            display: 'flex',
            justifyContent: 'flex-end',
            gap: '10px',
            background: '#fafbfc',
          }}
        >
          <button
            type="button"
            onClick={onClose}
            style={{
              minHeight: '44px',
              padding: '0 18px',
              border: '1px solid #cdd1d5',
              borderRadius: '6px',
              background: '#ffffff',
              color: '#33363d',
              fontFamily: 'inherit',
              fontSize: '15px',
              fontWeight: 500,
              cursor: 'pointer',
            }}
          >
            취소
          </button>
          <button
            type="button"
            onClick={handleConfirm}
            disabled={!currentAddress || Boolean(errorMessage)}
            style={{
              minHeight: '44px',
              padding: '0 20px',
              borderRadius: '6px',
              background: !currentAddress || Boolean(errorMessage) ? '#cdd1d5' : '#256ef4',
              color: '#ffffff',
              border: 0,
              fontFamily: 'inherit',
              fontSize: '15px',
              fontWeight: 700,
              cursor: !currentAddress || Boolean(errorMessage) ? 'not-allowed' : 'pointer',
            }}
          >
            이 위치로 선택
          </button>
        </div>
      </div>
    </div>
  );
};
