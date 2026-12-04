import React, { useState, useEffect, useRef } from 'react';
import { Header } from '../common/Header';
import { FieldMessage } from '../common/FieldMessage';
import { Spinner } from '../common/Spinner';
import { Modal } from '../common/Modal';
import { LocationPickerModal } from '../common/LocationPickerModal';
import { api, ViolationTypeDto } from '../../lib/api';
import {
  searchKakaoLocation,
  coord2Address,
  renderKakaoMap,
  isWithinKoreaCoordinates,
  KakaoLocationResult,
} from '../../lib/kakaoMap';
import {
  computeReportDeadline,
  isReportDeadlinePassed,
  formatDeadlineDateKst,
} from '../../lib/deadline';

export interface IntakeData {
  occurred_at: string;
  location: {
    road_address: string;
    lat?: number | null;
    lng?: number | null;
  };
  plate_number: string | null;
  extra_note: string | null;
  description?: string | null;
}

export interface ChatMessage {
  sender: 'bot' | 'user';
  text: string;
}

export interface IntakeStepProps {
  analysisId?: string;
  videoFile?: File | null;
  initialViolationType?: string;
  initialReportMode?: 'single' | 'multi';
  initialIntake?: Partial<IntakeData>;
  initialStep?: number;
  initialError?: string;
  previewChatMessages?: ChatMessage[];
  violationTypes?: ViolationTypeDto[];
  onComplete?: (analysisId: string, intake: IntakeData, violationType: string, reportMode?: 'single' | 'multi') => void;
  previewMode?: boolean;
  nickname?: string;
  aiSupported?: boolean;
  currentNow?: Date;
}

const DEFAULT_VIOLATION_TYPES: ViolationTypeDto[] = [
  { code: 'lane_change', display_name: '진로변경 위반', ai_supported: true, chips: [] },
  { code: 'center_line', display_name: '중앙선 침범', ai_supported: true, chips: [] },
  { code: 'turn_signal', display_name: '방향지시등 미점등', ai_supported: false, chips: [] },
  { code: 'night_lights', display_name: '야간 등화 미점등', ai_supported: false, chips: [] },
  { code: 'highway_lane', display_name: '고속도로 지정차로 위반', ai_supported: false, chips: [] },
  { code: 'other', display_name: '그 밖의 위반', ai_supported: false, chips: [] },
];

export function formatKoreanChatDateTime(dtLocalStr: string): string {
  if (!dtLocalStr) return '';
  try {
    const [datePart, timePart] = dtLocalStr.split('T');
    if (!datePart || !timePart) return dtLocalStr;
    const [y, m, d] = datePart.split('-').map(Number);
    const [hh, mm] = timePart.split(':').map(Number);
    const ampm = hh < 12 ? '오전' : '오후';
    let hour12 = hh % 12;
    if (hour12 === 0) hour12 = 12;
    const minStr = String(mm).padStart(2, '0');
    return `${y}년 ${m}월 ${d}일 ${ampm} ${hour12}시 ${minStr}분`;
  } catch {
    return dtLocalStr;
  }
}

export function formatKoreanSummaryDateTime(dtLocalStr: string): string {
  if (!dtLocalStr) return '-';
  const match = dtLocalStr.trim().match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
  if (match) {
    return `${match[1]}.${match[2]}.${match[3]} ${match[4]}:${match[5]}`;
  }
  return dtLocalStr;
}

export function toKstIsoString(dtLocalStr: string): string {
  if (!dtLocalStr) return '';
  let val = dtLocalStr.trim();
  if (!val) return '';
  if (val.length === 16) {
    val += ':00';
  }
  if (!val.includes('+') && !val.includes('Z')) {
    val += '+09:00';
  }
  return val;
}


export function getMaxDateTimeLocal(): string {
  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, '0');
  const day = String(now.getDate()).padStart(2, '0');
  const hours = String(now.getHours()).padStart(2, '0');
  const minutes = String(now.getMinutes()).padStart(2, '0');
  return `${year}-${month}-${day}T${hours}:${minutes}`;
}

export function checkOccurredAtValidity(val: string): string {
  if (!val || !val.trim()) {
    return '';
  }
  const str = val.trim();
  const d = new Date(str);
  if (isNaN(d.getTime())) {
    return '올바른 일시를 입력해 주세요.';
  }

  const now = new Date();
  const fiveMinLater = new Date(now.getTime() + 5 * 60 * 1000);
  if (d.getTime() > fiveMinLater.getTime()) {
    return '현재보다 이후 시각은 입력할 수 없습니다.';
  }

  const oneYearAgo = new Date(now.getTime() - 365 * 24 * 60 * 60 * 1000);
  if (d.getTime() < oneYearAgo.getTime()) {
    return '올바른 일시를 입력해 주세요.';
  }

  return '';
}

export const IntakeStep: React.FC<IntakeStepProps> = ({
  analysisId: propAnalysisId,
  videoFile,
  initialViolationType,
  initialIntake,
  initialStep,
  initialError,
  previewChatMessages,
  violationTypes: propViolationTypes,
  onComplete,
  previewMode = false,
  nickname = '사용자',
  aiSupported: propAiSupported,
  currentNow,
}) => {
  const [analysisId, setAnalysisId] = useState<string | undefined>(propAnalysisId);
  const [violationTypes, setViolationTypes] = useState<ViolationTypeDto[]>(
    propViolationTypes || DEFAULT_VIOLATION_TYPES
  );
  const [selectedType, setSelectedType] = useState<string>(initialViolationType || '');
  const [reportMode, setReportMode] = useState<'single' | 'multi'>('single');
  const [currentStep, setCurrentStep] = useState<number>(() => {
    if (initialStep && initialStep >= 1 && initialStep <= 5) return initialStep;
    return previewMode ? 5 : 1;
  });
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string>(initialError || '');
  const [inProgressId, setInProgressId] = useState<string | null>(null);

  // Report Notice Modal state (shown once per analysis id, can be reopened via "신고 안내 다시 보기")
  const noticeStorageKey = analysisId
    ? `sd_notice_seen_${analysisId}`
    : 'sd_notice_seen_default';

  const [isNoticeModalOpen, setIsNoticeModalOpen] = useState<boolean>(() => {
    if (previewMode) return false;
    if (initialStep && initialStep > 1) return false;
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return !window.sessionStorage.getItem(noticeStorageKey);
    }
    return false;
  });

  const handleCloseNoticeModal = () => {
    setIsNoticeModalOpen(false);
    if (typeof window !== 'undefined' && window.sessionStorage) {
      window.sessionStorage.setItem(noticeStorageKey, '1');
    }
  };

  // Intake responses
  const [occurredAtInput, setOccurredAtInput] = useState<string>(
    initialIntake?.occurred_at || ''
  );
  const [occurredAtError, setOccurredAtError] = useState<string>(() => {
    if (initialStep === 2 && initialError) return initialError;
    return '';
  });

  // Check if occurredAtInput exceeds report deadline (pure function, does not block next step)
  const isDeadlinePassed = Boolean(
    occurredAtInput &&
    !occurredAtError &&
    isReportDeadlinePassed(occurredAtInput, currentNow)
  );

  const deadlineFormatted = occurredAtInput && !occurredAtError
    ? (() => {
        try {
          return formatDeadlineDateKst(computeReportDeadline(occurredAtInput));
        } catch {
          return '';
        }
      })()
    : '';
  const [locationInput, setLocationInput] = useState<string>(
    initialIntake?.location?.road_address || ''
  );
  const [locationLat, setLocationLat] = useState<number | null>(
    initialIntake?.location?.lat ?? null
  );
  const [locationLng, setLocationLng] = useState<number | null>(
    initialIntake?.location?.lng ?? null
  );
  const [isMapModalOpen, setIsMapModalOpen] = useState<boolean>(false);
  const [plateNumberInput, setPlateNumberInput] = useState<string>(
    initialIntake?.plate_number || ''
  );
  const [extraNoteInput, setExtraNoteInput] = useState<string>(
    initialIntake?.extra_note || ''
  );

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>(() => {
    if (previewMode && previewChatMessages) {
      return previewChatMessages;
    }
    const msgs: ChatMessage[] = [{ sender: 'bot', text: '어떤 위반이었나요?' }];
    if (initialStep && initialStep > 1) {
      const typeDisplay =
        (propViolationTypes || DEFAULT_VIOLATION_TYPES).find((t) => t.code === (initialViolationType || 'center_line'))?.display_name ||
        '중앙선 침범';
      msgs.push({ sender: 'user', text: typeDisplay });
      msgs.push({ sender: 'bot', text: '언제 있었던 일인가요?' });
    }
    if (initialStep && initialStep > 2) {
      const dtText = formatKoreanChatDateTime(initialIntake?.occurred_at || '');
      msgs.push({ sender: 'user', text: dtText || '발생 일시' });
      msgs.push({ sender: 'bot', text: '어디에서 있었나요? 정확하지 않아도 그 부근을 찍어 주세요.' });
    }
    if (initialStep && initialStep > 3) {
      msgs.push({ sender: 'user', text: initialIntake?.location?.road_address || '장소' });
      msgs.push({ sender: 'bot', text: '위반 차량의 번호를 알고 계신가요?' });
    }
    if (initialStep && initialStep > 4) {
      msgs.push({ sender: 'user', text: initialIntake?.plate_number || '모르겠어요' });
      msgs.push({ sender: 'bot', text: '추가로 설명해 주실 것이 있나요?' });
    }
    return msgs;
  });

  useEffect(() => {
    if (initialStep) {
      setCurrentStep(initialStep);
    }
  }, [initialStep]);

  useEffect(() => {
    if (initialError) {
      setErrorMessage(initialError);
      if (initialStep === 2) {
        setOccurredAtError(initialError);
      }
    }
  }, [initialError, initialStep]);

  const chatLogRef = useRef<HTMLDivElement>(null);
  const [isNarrowScreen, setIsNarrowScreen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth <= 768 : false
  );

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handleResize = () => {
      setIsNarrowScreen(window.innerWidth <= 768);
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  // Kakao Map search state
  const [isSearchingLocation, setIsSearchingLocation] = useState<boolean>(false);
  const [locationGuide, setLocationGuide] = useState<string>('');
  const [mapVisible, setMapVisible] = useState<boolean>(false);
  const mapContainerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!previewMode) {
      api
        .getViolationTypes()
        .then((types) => {
          if (types && types.length > 0) {
            setViolationTypes(types);
          }
        })
        .catch(() => {
          // Use default types on fetch error
        });
    }
  }, [previewMode]);

  useEffect(() => {
    if (chatLogRef.current) {
      if (typeof chatLogRef.current.scrollTo === 'function') {
        chatLogRef.current.scrollTo({
          top: chatLogRef.current.scrollHeight,
          behavior: 'smooth',
        });
      } else {
        chatLogRef.current.scrollTop = chatLogRef.current.scrollHeight;
      }
    }
  }, [chatMessages.length]);

  const currentTypeInfo = selectedType
    ? violationTypes.find((t) => t.code === selectedType) ||
      DEFAULT_VIOLATION_TYPES.find((t) => t.code === selectedType) ||
      null
    : null;

  const aiSupported =
    propAiSupported !== undefined ? propAiSupported : (currentTypeInfo ? currentTypeInfo.ai_supported : null);

  // Handle Question 1: violation_type selection
  const handleSelectViolationType = async (type: ViolationTypeDto, mode: 'single' | 'multi' = 'single') => {
    if (isSubmitting) return;
    setErrorMessage('');
    setSelectedType(type.code);
    setReportMode(mode);

    const isMulti = mode === 'multi';
    const displayLabel = isMulti ? '복합 위반 신고' : type.display_name;

    if (previewMode) {
      setChatMessages((prev) => [...prev, { sender: 'user', text: displayLabel }]);
      setCurrentStep(2);
      return;
    }

    if (videoFile) {
      setIsSubmitting(true);
      try {
        const formData = new FormData();
        formData.append('video', videoFile);
        formData.append('violation_type', type.code);
        formData.append('report_mode', mode);

        const res = await api.createAnalysis(formData);
        const newId = res.analysis_id || (res as any).id;
        setAnalysisId(newId);
        setInProgressId(null);

        // Update URL to /analyses/:id without page reload
        window.history.replaceState(null, '', `/analyses/${newId}`);

        setChatMessages([
          { sender: 'bot', text: '어떤 위반이었나요?' },
          { sender: 'user', text: displayLabel },
          { sender: 'bot', text: '언제 있었던 일인가요?' },
        ]);
        setCurrentStep(2);
      } catch (err: any) {
        setErrorMessage(err.message || '분석 생성 중 오류가 발생했습니다.');
        if (err.analysisId) {
          setInProgressId(err.analysisId);
        } else if (err.code === 'ANALYSIS_IN_PROGRESS') {
          api.getInProgressAnalysis().then((info) => {
            if (info?.analysis_id) setInProgressId(info.analysis_id);
          }).catch(() => {});
        }
      } finally {
        setIsSubmitting(false);
      }
    } else if (analysisId) {
      // Already created
      setChatMessages((prev) => [
        ...prev,
        { sender: 'user', text: displayLabel },
        { sender: 'bot', text: '언제 있었던 일인가요?' },
      ]);
      setCurrentStep(2);
    } else {
      setErrorMessage('영상 파일이 없습니다. 업로드 화면으로 돌아가 영상을 선택해 주세요.');
    }
  };

  const handleAbortPreviousAndRetry = async () => {
    setIsSubmitting(true);
    setErrorMessage('');
    try {
      await api.abortInProgressAnalysis();
      setInProgressId(null);
      const targetType =
        violationTypes.find((t) => t.code === selectedType) ||
        DEFAULT_VIOLATION_TYPES.find((t) => t.code === selectedType) ||
        DEFAULT_VIOLATION_TYPES[1];
      await handleSelectViolationType(targetType);
    } catch (abortErr: any) {
      setErrorMessage(abortErr.message || '이전 분석 중단 중 오류가 발생했습니다.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handlePrevStep = () => {
    setErrorMessage('');
    setOccurredAtError('');
    if (currentStep <= 1) return;
    setCurrentStep((prev) => prev - 1);
    setChatMessages((prev) => {
      if (prev.length >= 2) {
        return prev.slice(0, prev.length - 2);
      }
      return prev;
    });
  };

  // Handle Question 2: occurred_at
  const handleNextStep2 = () => {
    if (!occurredAtInput.trim()) {
      setOccurredAtError('올바른 일시를 입력해 주세요.');
      setErrorMessage('일시를 입력해 주세요.');
      return;
    }
    const err = checkOccurredAtValidity(occurredAtInput.trim());
    if (err) {
      setOccurredAtError(err);
      setErrorMessage(err);
      return;
    }
    setOccurredAtError('');
    setErrorMessage('');
    const displayText = formatKoreanChatDateTime(occurredAtInput.trim());
    setChatMessages((prev) => [
      ...prev,
      { sender: 'user', text: displayText },
      { sender: 'bot', text: '어디에서 있었나요? 정확하지 않아도 그 부근을 찍어 주세요.' },
    ]);
    setCurrentStep(3);
  };

  // Handle inline map coordinate change (click or marker drag)
  const handleInlineCoordChange = async (lat: number, lng: number) => {
    try {
      if (!isWithinKoreaCoordinates(lat, lng)) {
        setLocationGuide('주소를 찾을 수 없는 위치입니다.');
        return;
      }
      const res = await coord2Address(lat, lng);
      setLocationInput(res.roadAddress);
      setLocationLat(lat);
      setLocationLng(lng);
      setLocationGuide('');
    } catch {
      setLocationGuide('주소를 찾을 수 없는 위치입니다.');
    }
  };

  // Handle location selected from LocationPickerModal
  const handleModalLocationConfirm = (selected: { address: string; lat: number; lng: number }) => {
    setLocationInput(selected.address);
    setLocationLat(selected.lat);
    setLocationLng(selected.lng);
    setMapVisible(true);
    setLocationGuide('');

    setTimeout(async () => {
      if (mapContainerRef.current) {
        try {
          await renderKakaoMap(
            mapContainerRef.current,
            selected.lat,
            selected.lng,
            handleInlineCoordChange,
            true
          );
        } catch {
          // Ignore rendering errors
        }
      }
    }, 50);
  };

  // Handle Question 3: Kakao map search
  const handleSearchLocation = async () => {
    if (!locationInput.trim()) {
      setErrorMessage('검색할 주소를 입력해 주세요.');
      return;
    }
    setErrorMessage('');
    setLocationGuide('');
    setIsSearchingLocation(true);

    try {
      const result: KakaoLocationResult = await searchKakaoLocation(locationInput.trim());
      setLocationInput(result.roadAddress);
      setLocationLat(result.lat);
      setLocationLng(result.lng);
      setMapVisible(true);
      setLocationGuide('');

      setTimeout(async () => {
        if (mapContainerRef.current) {
          try {
            await renderKakaoMap(
              mapContainerRef.current,
              result.lat,
              result.lng,
              handleInlineCoordChange,
              true
            );
          } catch {
            // Ignore rendering errors, fallback to text input
          }
        }
      }, 50);
    } catch (err: any) {
      setMapVisible(false);
      if (err?.message === '검색 결과가 없습니다.') {
        setLocationGuide('검색 결과를 찾을 수 없습니다. 도로명 주소를 직접 입력하고 [다음]을 눌러주세요.');
      } else {
        setLocationGuide('지도 서비스를 불러올 수 없어 텍스트로 진행합니다. 도로명 주소를 직접 입력해 주세요.');
      }
    } finally {
      setIsSearchingLocation(false);
    }
  };

  // Handle Question 3: location
  const handleNextStep3 = () => {
    if (!locationInput.trim()) {
      setErrorMessage('장소를 입력해 주세요.');
      return;
    }
    if (locationInput.trim().length > 100) {
      setErrorMessage('장소는 100자 이하로 입력해 주세요.');
      return;
    }
    setErrorMessage('');
    let loc = locationInput.trim();
    if (!loc.endsWith('부근') && !loc.endsWith('인근') && !loc.endsWith('앞') && !loc.endsWith('일대')) {
      loc = `${loc} 부근`;
    }
    setLocationInput(loc);
    setChatMessages((prev) => [
      ...prev,
      { sender: 'user', text: loc },
      { sender: 'bot', text: '위반 차량의 번호를 알고 계신가요?' },
    ]);
    setCurrentStep(4);
  };

  // Handle Question 4: plate_number
  const PLATE_REGEX = /^(\d{2,3}[가-힣]\d{4}|[가-힣]{2}\d{2}[가-힣]\d{4})$/;

  const handleStep4Answer = (unknown: boolean) => {
    setErrorMessage('');
    if (unknown) {
      setPlateNumberInput('');
      setChatMessages((prev) => [
        ...prev,
        { sender: 'user', text: '모르겠어요' },
        { sender: 'bot', text: '추가로 설명해 주실 것이 있나요?' },
      ]);
      setCurrentStep(5);
      return;
    }

    const trimmed = plateNumberInput.trim().replace(/\s+/g, '');
    if (!trimmed) {
      setErrorMessage('차량번호를 입력하거나 [모르겠어요]를 눌러 주세요.');
      return;
    }

    if (!PLATE_REGEX.test(trimmed)) {
      setErrorMessage('올바른 차량번호 형식을 입력해 주세요 (예: 12가1234, 서울12가1234). 모르시면 [모르겠어요]를 눌러 주세요.');
      return;
    }

    setPlateNumberInput(trimmed);
    setChatMessages((prev) => [
      ...prev,
      { sender: 'user', text: trimmed },
      { sender: 'bot', text: '추가로 설명해 주실 것이 있나요?' },
    ]);
    setCurrentStep(5);
  };

  // Handle Question 5: extra_note
  const handleNextStep5 = (skip: boolean) => {
    setErrorMessage('');
    const isOther = selectedType === 'other';
    const isMulti = reportMode === 'multi';

    if (isMulti) {
      if (skip || !extraNoteInput.trim()) {
        setErrorMessage('위반 상황에 대한 설명을 입력해 주세요');
        return;
      }
    } else if (isOther && (skip || !extraNoteInput.trim())) {
      setErrorMessage('무슨 위반이었는지 적어 주세요');
      return;
    }

    if (!skip && extraNoteInput.length > 500) {
      setErrorMessage('추가 설명은 500자 이하로 입력해 주세요.');
      return;
    }

    const note = skip ? null : extraNoteInput.trim() || null;
    if (onComplete && analysisId) {
      onComplete(
        analysisId,
        {
          occurred_at: toKstIsoString(occurredAtInput.trim()),
          location: {
            road_address: locationInput.trim(),
            lat: locationLat,
            lng: locationLng,
          },
          plate_number: plateNumberInput.trim() || null,
          extra_note: note,
          description: note,
        },
        selectedType,
        reportMode
      );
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
      <Header variant="app" nickname={nickname} />
      <main
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          padding: '32px 16px',
          boxSizing: 'border-box',
        }}
      >
        <div
          style={{
            width: '100%',
            maxWidth: '1120px',
            margin: '0 auto',
            display: 'flex',
            flexWrap: 'wrap',
            gap: '24px',
            alignItems: 'flex-start',
          }}
        >
          <section
            className="sd-intake-section"
            style={{
              flex: '999 1 520px',
              minWidth: 0,
              ...(isNarrowScreen
                ? { minHeight: '720px', height: 'auto' }
                : { height: '720px' }),
              display: 'flex',
              flexDirection: 'column',
              overflow: 'hidden',
              background: '#ffffff',
              borderRadius: '12px',
              boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
            }}
          >
            {/* Top Info Bar with Notice Modal Link */}
            <div
              style={{
                padding: '12px 24px',
                borderBottom: '1px solid #e6e8ea',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                background: '#fafbfc',
              }}
            >
              <span style={{ fontSize: '13px', color: '#58616a' }}>
                문진 진행 중 ({currentStep}/5)
              </span>
              <button
                type="button"
                className="sd-touch-target-mobile"
                data-testid="reopen-notice-modal"
                onClick={() => setIsNoticeModalOpen(true)}
                style={{
                  background: 'none',
                  border: 0,
                  padding: 0,
                  color: '#0b50d0',
                  textDecoration: 'underline',
                  cursor: 'pointer',
                  fontSize: '13px',
                  fontFamily: 'inherit',
                  fontWeight: 500,
                }}
              >
                신고 안내 다시 보기
              </button>
            </div>

            <div
              ref={chatLogRef}
              className="sd-chatlog"
              style={{
                flex: 1,
                minHeight: isNarrowScreen ? '260px' : 0,
                overflowY: 'auto',
                padding: '24px',
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
              }}
            >
              {chatMessages.map((msg, idx) => (
                <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  <div
                    style={
                      msg.sender === 'bot'
                        ? {
                            alignSelf: 'flex-start',
                            maxWidth: '75%',
                            padding: '10px 14px',
                            background: '#f4f5f6',
                            borderRadius: '8px',
                            fontSize: '16px',
                            lineHeight: 1.5,
                          }
                        : {
                            alignSelf: 'flex-end',
                            maxWidth: '75%',
                            padding: '10px 14px',
                            background: '#ecf2fe',
                            color: '#052561',
                            borderRadius: '8px',
                            fontSize: '16px',
                            lineHeight: 1.5,
                          }
                    }
                  >
                    {msg.text}
                  </div>
                  {msg.sender === 'bot' && msg.text === '언제 있었던 일인가요?' && (
                    <>
                      <div
                        data-testid="deadline-caption"
                        style={{
                          alignSelf: 'flex-start',
                          maxWidth: '85%',
                          marginTop: '4px',
                          padding: '10px 14px',
                          background: isDeadlinePassed ? '#fef3f2' : '#f4f5f6',
                          border: isDeadlinePassed ? '1px solid #fee4e2' : 'none',
                          borderRadius: '8px',
                          fontSize: '14px',
                          lineHeight: 1.55,
                          wordBreak: 'keep-all',
                          color: isDeadlinePassed ? '#bd2c0f' : '#464c53',
                          fontWeight: isDeadlinePassed ? 600 : 400,
                        }}
                      >
                        {isDeadlinePassed ? (
                          <>
                            처분 가능 기간(약 {deadlineFormatted}까지)이 지났을 수 있어요.
                            <br />
                            그래도 작성은 할 수 있지만 처분이 어려울 수 있어요.
                          </>
                        ) : (
                          <>
                            교통위반은 위반일 다음날부터 2일 이내에 제보한 건만 처분될 수 있어요.
                            <br />
                            2일째가 주말이면 다음 평일까지예요(공휴일은 반영하지 않아요).
                          </>
                        )}
                      </div>
                      <div
                        data-testid="occurred-at-notice-caption"
                        style={{
                          alignSelf: 'flex-start',
                          maxWidth: '75%',
                          marginTop: '4px',
                          padding: '10px 14px',
                          background: '#f4f5f6',
                          borderRadius: '8px',
                          fontSize: '14px',
                          lineHeight: 1.55,
                          wordBreak: 'keep-all',
                          color: '#464c53',
                        }}
                      >
                        블랙박스 화면에 찍힌 시각과 같게 입력해 주세요. 증거 사진에 입력한 일시가 표시돼요.
                      </div>
                    </>
                  )}
                </div>
              ))}
            </div>

            {/* Bottom Input Area */}
            <div
              style={{
                flex: 'none',
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                padding: '16px 24px 20px',
                borderTop: '1px solid #e6e8ea',
              }}
            >
              {/* Question 1: Violation Types */}
              {currentStep === 1 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <span style={{ fontSize: '15px', color: '#464c53' }}>위반 유형 선택</span>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                    {violationTypes.map((t) => (
                      <button
                        key={t.code}
                        className="sd-touch-target-mobile"
                        data-testid={`violation-type-${t.code}`}
                        onClick={() => handleSelectViolationType(t, 'single')}
                        disabled={isSubmitting}
                        style={{
                          minHeight: '40px',
                          padding: '0 14px',
                          border:
                            selectedType === t.code && reportMode === 'single'
                              ? '1px solid #256ef4'
                              : '1px solid #cdd1d5',
                          borderRadius: '4px',
                          background: selectedType === t.code && reportMode === 'single' ? '#ecf2fe' : '#ffffff',
                          color: selectedType === t.code && reportMode === 'single' ? '#0b50d0' : '#33363d',
                          fontFamily: 'inherit',
                          fontSize: '15px',
                          cursor: isSubmitting ? 'not-allowed' : 'pointer',
                        }}
                      >
                        {t.display_name}
                      </button>
                    ))}
                    <button
                      type="button"
                      className="sd-touch-target-mobile"
                      data-testid="violation-type-multi"
                      onClick={() => {
                        const otherType = violationTypes.find((t) => t.code === 'other') || DEFAULT_VIOLATION_TYPES[5];
                        handleSelectViolationType(otherType, 'multi');
                      }}
                      disabled={isSubmitting}
                      style={{
                        minHeight: '40px',
                        padding: '0 14px',
                        border:
                          reportMode === 'multi'
                            ? '1px solid #256ef4'
                            : '1px solid #cdd1d5',
                        borderRadius: '4px',
                        background: reportMode === 'multi' ? '#ecf2fe' : '#ffffff',
                        color: reportMode === 'multi' ? '#0b50d0' : '#33363d',
                        fontFamily: 'inherit',
                        fontSize: '15px',
                        cursor: isSubmitting ? 'not-allowed' : 'pointer',
                      }}
                    >
                      복합 위반 신고
                    </button>
                  </div>
                  <div
                    data-testid="multi-violation-caption"
                    style={{
                      fontSize: '13px',
                      color: '#58616a',
                      lineHeight: 1.45,
                      marginTop: '2px',
                    }}
                  >
                    위반이 여러 개이거나 위 목록에 없는 경우, 설명을 바탕으로 관련 조문을 찾아드려요.
                  </div>
                  {isSubmitting && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '14px', color: '#0b50d0' }}>
                      <Spinner size={16} /> 영상을 분석 준비 중입니다...
                    </div>
                  )}
                </div>
              )}

              {/* Question 2: Occurred At */}
              {currentStep === 2 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <label htmlFor="occurred_at" style={{ fontSize: '15px', fontWeight: 700 }}>
                    발생 일시
                  </label>
                  <input
                    id="occurred_at"
                    type="datetime-local"
                    max={getMaxDateTimeLocal()}
                    value={occurredAtInput}
                    onChange={(e) => {
                      setOccurredAtInput(e.target.value);
                      const err = checkOccurredAtValidity(e.target.value);
                      setOccurredAtError(err);
                      if (!err) setErrorMessage('');
                    }}
                    style={{
                      boxSizing: 'border-box',
                      width: '100%',
                      height: '48px',
                      padding: '0 12px',
                      border: occurredAtError ? '1px solid #bd2c0f' : '1px solid #8a949e',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '17px',
                      color: '#1e2124',
                    }}
                  />
                  {occurredAtError && (
                    <span data-testid="occurred-at-error" style={{ fontSize: '13px', color: '#bd2c0f' }}>
                      {occurredAtError}
                    </span>
                  )}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <button
                      type="button"
                      onClick={handlePrevStep}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        minHeight: '48px',
                        padding: '0 20px',
                        border: '1px solid #cdd1d5',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#33363d',
                        fontFamily: 'inherit',
                        fontSize: '17px',
                        cursor: 'pointer',
                      }}
                    >
                      이전
                    </button>
                    <button
                      type="button"
                      onClick={handleNextStep2}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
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
                      다음
                    </button>
                  </div>
                </div>
              )}

              {/* Question 3: Location */}
              {currentStep === 3 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <label htmlFor="road_address" style={{ fontSize: '15px', fontWeight: 700 }}>
                    발생 장소 (도로명 주소)
                  </label>
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    <input
                      id="road_address"
                      type="text"
                      value={locationInput}
                      onChange={(e) => setLocationInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleSearchLocation();
                        }
                      }}
                      placeholder="도로명 주소를 입력해 주세요"
                      style={{
                        boxSizing: 'border-box',
                        flex: '1 1 200px',
                        minWidth: 0,
                        height: '48px',
                        padding: '0 12px',
                        border: '1px solid #8a949e',
                        borderRadius: '6px',
                        fontFamily: 'inherit',
                        fontSize: '17px',
                        color: '#1e2124',
                      }}
                    />
                    <button
                      type="button"
                      onClick={handleSearchLocation}
                      disabled={isSearchingLocation}
                      style={{
                        height: '48px',
                        padding: '0 16px',
                        border: '1px solid #256ef4',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#0b50d0',
                        fontFamily: 'inherit',
                        fontSize: '15px',
                        fontWeight: 700,
                        cursor: isSearchingLocation ? 'not-allowed' : 'pointer',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {isSearchingLocation ? '검색 중' : '검색'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setIsMapModalOpen(true)}
                      style={{
                        height: '48px',
                        padding: '0 16px',
                        border: '1px solid #8a949e',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#1e2124',
                        fontFamily: 'inherit',
                        fontSize: '15px',
                        fontWeight: 600,
                        cursor: 'pointer',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      지도에서 찾기
                    </button>
                  </div>

                  {locationGuide && (
                    <div style={{ fontSize: '14px', color: '#58616a', lineHeight: 1.4 }}>
                      {locationGuide}
                    </div>
                  )}

                  {mapVisible && (
                    <div
                      id="kakao-map-container"
                      ref={mapContainerRef}
                      style={{
                        height: '150px',
                        borderRadius: '6px',
                        border: '1px solid #cdd1d5',
                        background: '#e6e8ea',
                        position: 'relative',
                        overflow: 'hidden',
                        touchAction: 'none',
                      }}
                    />
                  )}

                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <button
                      type="button"
                      onClick={handlePrevStep}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        minHeight: '48px',
                        padding: '0 20px',
                        border: '1px solid #cdd1d5',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#33363d',
                        fontFamily: 'inherit',
                        fontSize: '17px',
                        cursor: 'pointer',
                      }}
                    >
                      이전
                    </button>
                    <button
                      type="button"
                      onClick={handleNextStep3}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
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
                      다음
                    </button>
                  </div>
                </div>
              )}

              {/* Question 4: Plate Number */}
              {currentStep === 4 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <label htmlFor="plate_number" style={{ fontSize: '15px', fontWeight: 700 }}>
                    차량번호 (선택)
                  </label>
                  <input
                    id="plate_number"
                    type="text"
                    value={plateNumberInput}
                    onChange={(e) => setPlateNumberInput(e.target.value)}
                    placeholder="차량번호를 입력해 주세요 (예: 12가1234)"
                    style={{
                      boxSizing: 'border-box',
                      width: '100%',
                      height: '48px',
                      padding: '0 12px',
                      border: '1px solid #8a949e',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '17px',
                      color: '#1e2124',
                    }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <button
                      type="button"
                      onClick={handlePrevStep}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        minHeight: '48px',
                        padding: '0 20px',
                        border: '1px solid #cdd1d5',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#33363d',
                        fontFamily: 'inherit',
                        fontSize: '17px',
                        cursor: 'pointer',
                      }}
                    >
                      이전
                    </button>
                    <div style={{ display: 'flex', gap: '8px' }}>
                      <button
                        type="button"
                        onClick={() => handleStep4Answer(true)}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          minHeight: '48px',
                          padding: '0 18px',
                          border: '1px solid #cdd1d5',
                          borderRadius: '6px',
                          background: '#ffffff',
                          color: '#33363d',
                          fontSize: '17px',
                          cursor: 'pointer',
                        }}
                      >
                        모르겠어요
                      </button>
                      <button
                        type="button"
                        onClick={() => handleStep4Answer(false)}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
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
                        다음
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Question 5: Extra Note (Default active in mockup) */}
              {currentStep === 5 && (
                <>
                  {reportMode !== 'multi' && currentTypeInfo?.chips && currentTypeInfo.chips.length > 0 && (
                    <>
                      <span style={{ fontSize: '15px', color: '#464c53' }}>눌러서 문장 넣기</span>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                        {currentTypeInfo.chips.map((chip, idx) => {
                          const isMatch = extraNoteInput.includes(chip);
                          return (
                            <button
                              key={idx}
                              type="button"
                              className="sd-touch-target-mobile"
                              onClick={() => {
                                setExtraNoteInput(chip);
                              }}
                              style={{
                                minHeight: '40px',
                                padding: '0 14px',
                                border: isMatch ? '1px solid #256ef4' : '1px solid #cdd1d5',
                                borderRadius: '4px',
                                background: isMatch ? '#ecf2fe' : '#ffffff',
                                color: isMatch ? '#0b50d0' : '#33363d',
                                fontFamily: 'inherit',
                                fontSize: '15px',
                                cursor: 'pointer',
                              }}
                            >
                              {chip}
                            </button>
                          );
                        })}
                      </div>
                    </>
                  )}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label htmlFor="extra" style={{ fontSize: '15px', fontWeight: 700 }}>
                      {reportMode === 'multi'
                        ? '위반 상황 설명 (필수)'
                        : selectedType === 'other'
                        ? '추가 설명 (필수)'
                        : '추가 설명 (선택)'}
                    </label>
                    <span style={{ fontSize: '13px', color: extraNoteInput.length > 500 ? '#bd2c0f' : '#707c87' }}>
                      {extraNoteInput.length} / 500자
                    </span>
                  </div>
                  <div
                    style={{
                      fontSize: '13px',
                      color: '#58616a',
                      background: '#f8f9fa',
                      padding: '8px 12px',
                      borderRadius: '4px',
                      border: '1px solid #e6e8ea',
                      lineHeight: 1.4,
                    }}
                  >
                    욕설, 비방, 허위 사실을 작성할 경우 처벌받거나 불이익을 받을 수 있습니다.
                  </div>
                  <textarea
                    id="extra"
                    rows={2}
                    maxLength={500}
                    placeholder={reportMode === 'multi' ? '위반 상황을 구체적으로 설명해 주세요' : undefined}
                    value={extraNoteInput}
                    onChange={(e) => setExtraNoteInput(e.target.value)}
                    style={{
                      boxSizing: 'border-box',
                      width: '100%',
                      padding: '10px 12px',
                      border: '1px solid #8a949e',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '17px',
                      lineHeight: 1.5,
                      color: '#1e2124',
                      resize: 'vertical',
                    }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <button
                      type="button"
                      onClick={handlePrevStep}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        minHeight: '48px',
                        padding: '0 20px',
                        border: '1px solid #cdd1d5',
                        borderRadius: '6px',
                        background: '#ffffff',
                        color: '#33363d',
                        fontFamily: 'inherit',
                        fontSize: '17px',
                        cursor: 'pointer',
                      }}
                    >
                      이전
                    </button>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                      {selectedType !== 'other' && reportMode !== 'multi' && (
                        <button
                          type="button"
                          onClick={() => handleNextStep5(true)}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            minHeight: '48px',
                            padding: '0 18px',
                            border: '1px solid #cdd1d5',
                            borderRadius: '6px',
                            background: '#ffffff',
                            color: '#33363d',
                            fontSize: '17px',
                            cursor: 'pointer',
                          }}
                        >
                          없어요
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => handleNextStep5(false)}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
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
                        다음
                      </button>
                    </div>
                  </div>
                </>
              )}

              {errorMessage && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  <FieldMessage type="error">{errorMessage}</FieldMessage>
                  {(inProgressId || errorMessage.includes('이미 진행 중인 분석')) && (
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                      {inProgressId && (
                        <button
                          type="button"
                          onClick={() => (window.location.href = `/analyses/${inProgressId}`)}
                          style={{
                            padding: '6px 12px',
                            background: '#256ef4',
                            color: '#ffffff',
                            border: 'none',
                            borderRadius: '6px',
                            fontSize: '13px',
                            fontWeight: 600,
                            cursor: 'pointer',
                          }}
                        >
                          이전 분석으로 이동
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={handleAbortPreviousAndRetry}
                        disabled={isSubmitting}
                        style={{
                          padding: '6px 12px',
                          background: '#ffffff',
                          color: '#d92550',
                          border: '1px solid #d92550',
                          borderRadius: '6px',
                          fontSize: '13px',
                          fontWeight: 600,
                          cursor: 'pointer',
                        }}
                      >
                        {isSubmitting ? '취소 처리 중...' : '이전 분석 취소하고 새로 시작'}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* Right Aside */}
          <aside
            style={{
              flex: '1 1 280px',
              minWidth: 0,
              padding: '24px',
              boxSizing: 'border-box',
              display: 'flex',
              flexDirection: 'column',
              gap: '20px',
              background: '#ffffff',
              borderRadius: '12px',
              boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <h2 style={{ margin: 0, fontSize: '17px', fontWeight: 700 }}>진행 단계</h2>
              <ol
                style={{
                  margin: 0,
                  padding: 0,
                  listStyle: 'none',
                  display: 'flex',
                  flexDirection: 'column',
                  fontSize: '15px',
                }}
              >
                <li style={{ padding: '10px 0', borderTop: '1px solid #e6e8ea', color: '#58616a' }}>
                  1. 영상 올리기 · 완료
                </li>
                <li
                  style={{
                    padding: '10px 0',
                    borderTop: '1px solid #e6e8ea',
                    color: '#0b50d0',
                    fontWeight: 700,
                  }}
                >
                  2. 질문 답하기 · {currentStep} / 5
                </li>
                <li style={{ padding: '10px 0', borderTop: '1px solid #e6e8ea', color: '#464c53' }}>
                  3. 장면 고르기
                </li>
                <li
                  style={{
                    padding: '10px 0',
                    borderTop: '1px solid #e6e8ea',
                    borderBottom: '1px solid #e6e8ea',
                    color: '#464c53',
                  }}
                >
                  4. 초안 확인
                </li>
              </ol>
            </div>

            <div
              style={{
                display: 'flex',
                gap: '8px',
                alignItems: 'center',
                padding: '12px 14px',
                background: '#f4f5f6',
                borderRadius: '6px',
                fontSize: '15px',
                color: '#33363d',
              }}
            >
              {inProgressId || errorMessage ? (
                <span style={{ color: '#bd2c0f' }}>
                  {inProgressId ? '진행 중인 분석이 있어 대기 중입니다' : '요청을 다시 확인해 주세요'}
                </span>
              ) : !currentTypeInfo ? (
                <span>위반 유형을 먼저 선택해 주세요</span>
              ) : aiSupported === false ? (
                <span>이 유형은 AI가 장면을 찾지 않습니다</span>
              ) : (
                <>
                  <svg
                    aria-hidden="true"
                    width="16"
                    height="16"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="#256ef4"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                  >
                    <path d="M12 3a9 9 0 1 0 9 9" />
                  </svg>
                  <span>영상을 확인하고 있습니다</span>
                </>
              )}
            </div>

            <dl
              style={{
                margin: 0,
                display: 'grid',
                gridTemplateColumns: '72px 1fr',
                gap: '8px 12px',
                fontSize: '15px',
                lineHeight: 1.5,
              }}
            >
              <dt style={{ color: '#58616a' }}>유형</dt>
              <dd style={{ margin: 0 }}>{currentTypeInfo ? currentTypeInfo.display_name : '-'}</dd>
              <dt style={{ color: '#58616a' }}>일시</dt>
              <dd style={{ margin: 0 }}>{formatKoreanSummaryDateTime(occurredAtInput)}</dd>
              <dt style={{ color: '#58616a' }}>장소</dt>
              <dd style={{ margin: 0 }}>{locationInput || '-'}</dd>
              <dt style={{ color: '#58616a' }}>차량번호</dt>
              <dd style={{ margin: 0 }}>{plateNumberInput || '-'}</dd>
            </dl>
          </aside>
        </div>
      </main>

      <LocationPickerModal
        isOpen={isMapModalOpen}
        initialAddress={locationInput}
        initialLat={locationLat}
        initialLng={locationLng}
        onConfirm={handleModalLocationConfirm}
        onClose={() => setIsMapModalOpen(false)}
      />

      <Modal
        isOpen={isNoticeModalOpen}
        title="교통위반 제보 안내"
        confirmText="확인"
        onConfirm={handleCloseNoticeModal}
        onClose={handleCloseNoticeModal}
      >
        <div
          className="sd-hide-scrollbar"
          data-testid="notice-modal-content"
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
            fontSize: '14px',
            lineHeight: 1.6,
            color: '#33363d',
            maxHeight: '60vh',
            overflowY: 'auto',
            paddingRight: '4px',
          }}
        >
          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              증거주의 원칙
            </strong>
            영상 또는 사진 자료만으로 위반 행위가 명백하게 입증되어야 과태료·범칙금 등 처분이 진행될 수 있습니다.
          </div>

          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              필수 기재 항목 4가지
            </strong>
            신고 내용에는 <strong>위반 일시, 장소, 차량번호, 위반 행위</strong> 4가지가 구체적으로 담겨야 합니다. 본 서비스가 초안 작성을 돕지만 사실과 일치하도록 정확한 정보를 입력해 주세요.
          </div>

          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              사진·영상 내 일시 표시 필수
            </strong>
            첨부하는 블랙박스 사진이나 영상 화면에 <strong>위반 일시(년·월·일·시·분)</strong>가 자막으로 명확히 보여야 합니다. 촬영 화면의 시간 표시를 꼭 확인해 주세요.
          </div>

          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              제보 기한 (2일 이내)
            </strong>
            교통위반은 <strong>위반일 다음날부터 2일 이내</strong>에 제보된 건만 처분될 수 있습니다. 마감일이 주말이나 공휴일이면 다음 첫 평일까지 연장됩니다.
          </div>

          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              허위 신고 금지 및 안전운전
            </strong>
            허위 신고 시 법적 불이익을 받을 수 있습니다. 또한 운전 중 휴대전화 촬영은 대형 사고로 이어질 수 있으므로 절대 삼가시고 본인과 타인의 안전을 최우선으로 지켜주세요.
          </div>

          <div>
            <strong style={{ color: '#1e2124', display: 'block', marginBottom: '2px' }}>
              서비스 역할 및 안전신문고 직접 접수
            </strong>
            본 서비스는 신고서 초안 작성을 돕는 보조 도구입니다. 실제 제보는 안전신문고 공식 웹사이트나 앱에서 직접 접수하셔야 하며, 최신 규정은 공식 안전신문고 안내를 확인해 주세요.<br />
            일반 교통위반 외에 <em>이륜차 위반, 난폭·보복운전, 버스전용차로 위반, 번호판 훼손, 불법등화·불법 튜닝</em> 등은 공식 사이트에서 해당 유형을 골라 접수하세요.
          </div>
        </div>
      </Modal>
    </div>
  );
};
