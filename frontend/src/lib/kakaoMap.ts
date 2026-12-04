/**
 * Kakao Maps JavaScript SDK Loader and Helper Functions
 */

declare global {
  interface Window {
    kakao?: any;
  }
}

let kakaoPromise: Promise<any> | null = null;

export interface KakaoLocationResult {
  roadAddress: string;
  lat: number;
  lng: number;
}

export interface RenderKakaoMapOptions {
  level?: number;
  draggableMarker?: boolean;
  onCoordinateChange?: (lat: number, lng: number) => void;
}

/**
 * Checks if coordinates are within the territorial boundary of the Republic of Korea.
 */
export function isWithinKoreaCoordinates(lat: number, lng: number): boolean {
  return lat >= 33.0 && lat <= 38.9 && lng >= 124.5 && lng <= 132.0;
}

/**
 * Loads the Kakao Maps SDK script once and returns a shared Promise.
 * Script URL format: //dapi.kakao.com/v2/maps/sdk.js?appkey={key}&libraries=services&autoload=false
 */
export function loadKakaoMapSdk(): Promise<any> {
  // 1. If kakao.maps is already initialized on window (e.g., from mock or previous load)
  if (typeof window !== 'undefined' && window.kakao?.maps) {
    if (typeof window.kakao.maps.load === 'function') {
      return new Promise((resolve) => {
        window.kakao.maps.load(() => resolve(window.kakao.maps));
      });
    }
    return Promise.resolve(window.kakao.maps);
  }

  // 2. Return cached promise if load is already in progress
  if (kakaoPromise) {
    return kakaoPromise;
  }

  kakaoPromise = new Promise((resolve, reject) => {
    if (typeof window === 'undefined') {
      reject(new Error('Window environment is required to load Kakao Maps SDK.'));
      return;
    }

    const appKey = import.meta.env.VITE_KAKAO_JS_KEY;
    if (!appKey) {
      reject(new Error('VITE_KAKAO_JS_KEY가 설정되지 않았습니다.'));
      return;
    }

    // Check if script tag already exists in document
    const existingScript = document.querySelector<HTMLScriptElement>(
      'script[src*="dapi.kakao.com/v2/maps/sdk.js"]'
    );

    if (existingScript) {
      if (window.kakao?.maps) {
        window.kakao.maps.load(() => resolve(window.kakao.maps));
      } else {
        existingScript.addEventListener('load', () => {
          if (window.kakao?.maps) {
            window.kakao.maps.load(() => resolve(window.kakao.maps));
          } else {
            reject(new Error('Kakao Maps SDK initialization failed.'));
          }
        });
        existingScript.addEventListener('error', () => {
          kakaoPromise = null;
          reject(new Error('Kakao Maps script load failed.'));
        });
      }
      return;
    }

    const script = document.createElement('script');
    script.type = 'text/javascript';
    script.src = `//dapi.kakao.com/v2/maps/sdk.js?appkey=${appKey}&libraries=services&autoload=false`;
    script.async = true;

    script.onload = () => {
      if (window.kakao?.maps) {
        window.kakao.maps.load(() => {
          resolve(window.kakao.maps);
        });
      } else {
        kakaoPromise = null;
        reject(new Error('Kakao Maps SDK initialization failed after load.'));
      }
    };

    script.onerror = () => {
      kakaoPromise = null;
      reject(new Error('Kakao Maps script load failed.'));
    };

    document.head.appendChild(script);
  });

  return kakaoPromise;
}

/**
 * Searches for an address or place keyword using Geocoder / Places.
 */
export async function searchKakaoLocation(keyword: string): Promise<KakaoLocationResult> {
  const maps = await loadKakaoMapSdk();
  if (!maps?.services) {
    throw new Error('카카오 지도 services 라이브러리를 사용할 수 없습니다.');
  }

  const { Geocoder, Places, Status } = maps.services;

  // 1. Try Geocoder addressSearch first
  const geocoderResult = await new Promise<KakaoLocationResult | null>((resolve) => {
    if (!Geocoder) {
      resolve(null);
      return;
    }
    try {
      const geocoder = new Geocoder();
      geocoder.addressSearch(keyword, (result: any[], status: any) => {
        if (status === Status.OK && result && result.length > 0) {
          const item = result[0];
          const road = item.road_address?.address_name || item.address_name;
          resolve({
            roadAddress: road,
            lat: parseFloat(item.y),
            lng: parseFloat(item.x),
          });
        } else {
          resolve(null);
        }
      });
    } catch {
      resolve(null);
    }
  });

  if (geocoderResult) {
    return geocoderResult;
  }

  // 2. Fallback to Places keywordSearch
  const placesResult = await new Promise<KakaoLocationResult | null>((resolve) => {
    if (!Places) {
      resolve(null);
      return;
    }
    try {
      const places = new Places();
      places.keywordSearch(keyword, (result: any[], status: any) => {
        if (status === Status.OK && result && result.length > 0) {
          const item = result[0];
          const road = item.road_address_name || item.address_name;
          resolve({
            roadAddress: road,
            lat: parseFloat(item.y),
            lng: parseFloat(item.x),
          });
        } else {
          resolve(null);
        }
      });
    } catch {
      resolve(null);
    }
  });

  if (placesResult) {
    return placesResult;
  }

  throw new Error('검색 결과가 없습니다.');
}

/**
 * Converts coordinates to road address (or jibun address) using Geocoder.coord2Address.
 */
export async function coord2Address(lat: number, lng: number): Promise<KakaoLocationResult> {
  if (!isWithinKoreaCoordinates(lat, lng)) {
    throw new Error('대한민국 영역을 벗어난 위치입니다.');
  }

  const maps = await loadKakaoMapSdk();
  if (!maps?.services) {
    throw new Error('카카오 지도 services 라이브러리를 사용할 수 없습니다.');
  }

  const { Geocoder, Status } = maps.services;
  if (!Geocoder) {
    throw new Error('카카오 지도 Geocoder 서비스를 사용할 수 없습니다.');
  }

  return new Promise<KakaoLocationResult>((resolve, reject) => {
    try {
      const geocoder = new Geocoder();
      geocoder.coord2Address(lng, lat, (result: any[], status: any) => {
        if (status === Status.OK && result && result.length > 0) {
          const item = result[0];
          const road = item.road_address?.address_name || item.address?.address_name;
          if (road) {
            resolve({
              roadAddress: road,
              lat,
              lng,
            });
            return;
          }
        }
        reject(new Error('주소를 확인할 수 없는 위치입니다.'));
      });
    } catch (err: any) {
      reject(err instanceof Error ? err : new Error('주소 변환 중 오류가 발생했습니다.'));
    }
  });
}

/**
 * Renders an interactive Kakao Map with click & marker drag handlers.
 */
export async function renderKakaoMap(
  container: HTMLElement,
  lat: number,
  lng: number,
  optionsOrHandler?: RenderKakaoMapOptions | ((lat: number, lng: number) => void),
  draggableMarkerDefault: boolean = true
): Promise<any> {
  const options: RenderKakaoMapOptions =
    typeof optionsOrHandler === 'function'
      ? { onCoordinateChange: optionsOrHandler, draggableMarker: draggableMarkerDefault }
      : optionsOrHandler || { draggableMarker: draggableMarkerDefault };

  const maps = await loadKakaoMapSdk();
  const coords = new maps.LatLng(lat, lng);
  const map = new maps.Map(container, {
    center: coords,
    level: options.level || 3,
  });
  const marker = new maps.Marker({
    position: coords,
    draggable: options.draggableMarker !== false,
  });
  marker.setMap(map);

  if (typeof marker.setDraggable === 'function') {
    marker.setDraggable(options.draggableMarker !== false);
  }

  if (options.onCoordinateChange) {
    const handler = options.onCoordinateChange;
    if (maps.event?.addListener) {
      maps.event.addListener(map, 'click', (mouseEvent: any) => {
        const clickedLatLng = mouseEvent.latLng;
        const newLat = typeof clickedLatLng.getLat === 'function' ? clickedLatLng.getLat() : clickedLatLng.lat;
        const newLng = typeof clickedLatLng.getLng === 'function' ? clickedLatLng.getLng() : clickedLatLng.lng;
        marker.setPosition(clickedLatLng);
        handler(newLat, newLng);
      });

      maps.event.addListener(marker, 'dragend', () => {
        const pos = typeof marker.getPosition === 'function' ? marker.getPosition() : coords;
        const newLat = typeof pos.getLat === 'function' ? pos.getLat() : pos.lat;
        const newLng = typeof pos.getLng === 'function' ? pos.getLng() : pos.lng;
        handler(newLat, newLng);
      });
    }
  }

  if (typeof map.relayout === 'function') {
    map.relayout();
  }
  if (typeof map.setCenter === 'function') {
    map.setCenter(coords);
  }

  return map;
}

/**
 * Test & Preview Mock Utilities
 */
export function setKakaoMapMock(mockMaps: any) {
  if (import.meta.env.DEV || import.meta.env.MODE === 'test') {
    if (typeof window !== 'undefined') {
      window.kakao = { maps: mockMaps };
    }
    kakaoPromise = Promise.resolve(mockMaps);
  }
}

export function resetKakaoMapLoader() {
  kakaoPromise = null;
}
