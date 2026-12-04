import React, { useState, useEffect, useMemo } from 'react';
import { Header } from '../common/Header';
import { Spinner } from '../common/Spinner';
import { api, CandidateFrameDto } from '../../lib/api';

export interface ScenesStepProps {
  analysisId?: string;
  candidateFrames?: CandidateFrameDto[];
  recommendedTimes?: number[];
  aiSupported?: boolean;
  aiStatus?: string;
  intake?: any;
  reportMode?: 'single' | 'multi';
  onComplete?: (selectedTimes: number[]) => void;
  onAbort?: () => void;
  onBackToIntake?: (stepIndex?: number, errorMsg?: string) => void;
  onRecoverStatus?: () => void;
  previewMode?: boolean;
  nickname?: string;
  videoFileSize?: number;
}

// 16 default candidate frames from 0:01 to 0:08.5 (step 0.5s)
const DEFAULT_PREVIEW_FRAMES: CandidateFrameDto[] = [
  { frame_no: 1, time: 1.0 },
  { frame_no: 2, time: 1.5 },
  { frame_no: 3, time: 2.0 },
  { frame_no: 4, time: 2.5 },
  { frame_no: 5, time: 3.0 },
  { frame_no: 6, time: 3.5 },
  { frame_no: 7, time: 4.0 },
  { frame_no: 8, time: 4.5 },
  { frame_no: 9, time: 5.0 },
  { frame_no: 10, time: 5.5 },
  { frame_no: 11, time: 6.0 },
  { frame_no: 12, time: 6.5 },
  { frame_no: 13, time: 7.0 },
  { frame_no: 14, time: 7.5 },
  { frame_no: 15, time: 8.0 },
  { frame_no: 16, time: 8.5 },
];

export const formatSecToTimeLabel = (sec: number): string => {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  const sStr = s % 1 === 0 ? s.toString().padStart(2, '0') : s < 10 ? `0${s}` : s.toString();
  return `${m}:${sStr}`;
};

export const snapTimesToFrames = (
  times: number[],
  frames: CandidateFrameDto[]
): number[] => {
  if (!times || times.length === 0 || !frames || frames.length === 0) return [];
  const snapped: number[] = [];
  for (const t of times) {
    let bestFrame = frames[0];
    let bestDiff = Math.abs(frames[0].time - t);
    for (let i = 1; i < frames.length; i++) {
      const diff = Math.abs(frames[i].time - t);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestFrame = frames[i];
      }
    }
    if (!snapped.some((st) => Math.abs(st - bestFrame.time) < 0.05)) {
      snapped.push(bestFrame.time);
    }
  }
  return snapped.sort((a, b) => a - b);
};

export const CandidateImage: React.FC<{
  src: string;
  alt: string;
  style?: React.CSSProperties;
}> = ({ src, alt, style }) => {
  const [failed, setFailed] = useState(false);
  const [retried, setRetried] = useState(false);
  const [currentSrc, setCurrentSrc] = useState(src);

  useEffect(() => {
    setCurrentSrc(src);
    setFailed(false);
    setRetried(false);
  }, [src]);

  const handleError = () => {
    if (!retried) {
      setRetried(true);
      const delim = src.includes('?') ? '&' : '?';
      setCurrentSrc(`${src}${delim}retry=1`);
    } else {
      setFailed(true);
    }
  };

  if (failed) {
    return (
      <div
        data-testid="image-fallback"
        style={{
          width: '100%',
          height: '100%',
          background: '#8a949e',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#ffffff',
          fontSize: '12px',
          ...style,
        }}
      >
        <span>이미지 없음</span>
      </div>
    );
  }

  return (
    <img
      src={currentSrc}
      alt={alt}
      style={style}
      onError={handleError}
    />
  );
};

export const ScenesStep: React.FC<ScenesStepProps> = ({
  analysisId = 'preview',
  candidateFrames,
  recommendedTimes,
  aiSupported = true,
  aiStatus,
  intake,
  reportMode = 'single',
  onComplete,
  onAbort,
  onBackToIntake,
  onRecoverStatus,
  previewMode = false,
  nickname = '사용자',
  videoFileSize,
}) => {
  const [evidenceMode, setEvidenceMode] = useState<'photos4' | 'video_photos3'>('photos4');
  const [modeNotice, setModeNotice] = useState<string>('');

  const maxAllowedScenes = evidenceMode === 'video_photos3' ? 3 : 4;
  const isAttachmentTooLarge = (videoFileSize ?? 0) > 150 * 1024 * 1024;

  const handleModeChange = (newMode: 'photos4' | 'video_photos3') => {
    if (newMode === 'video_photos3' && isAttachmentTooLarge) return;
    setEvidenceMode(newMode);
    setModeNotice('');
    setWarningMessage('');
    if (newMode === 'video_photos3' && selectedTimes.length > 3) {
      setSelectedTimes((prev) => prev.slice(0, 3));
      setModeNotice('영상 모드에서는 사진을 최대 3장까지 선택할 수 있어 마지막 선택이 해제되었습니다.');
    }
  };

  const rawFrames = previewMode
    ? (candidateFrames && candidateFrames.length > 0 ? candidateFrames : DEFAULT_PREVIEW_FRAMES)
    : (candidateFrames || []);
  const frames = useMemo(
    () => rawFrames.filter((f) => typeof f.frame_no === 'number' && !Number.isNaN(f.frame_no)),
    [rawFrames]
  );

  const effectiveRecommendedTimes = useMemo(
    () =>
      previewMode
        ? (recommendedTimes && recommendedTimes.length > 0 ? recommendedTimes : [5.0, 6.0])
        : (recommendedTimes || []),
    [previewMode, recommendedTimes]
  );

  const snappedRecommendedTimes = useMemo(
    () => snapTimesToFrames(effectiveRecommendedTimes, frames),
    [effectiveRecommendedTimes, frames]
  );

  // Initial selection: AI recommended times snapped to candidate frames if aiSupported, else empty
  const [selectedTimes, setSelectedTimes] = useState<number[]>(() => {
    if (previewMode) {
      return [5.0, 6.0];
    }
    if (aiSupported && snappedRecommendedTimes.length > 0) {
      return snappedRecommendedTimes.slice(0, 4);
    }
    return [];
  });

  const [activeFrameTime, setActiveFrameTime] = useState<number>(() => {
    if (previewMode) return 6.0;
    if (aiSupported && snappedRecommendedTimes.length > 0) {
      return snappedRecommendedTimes[snappedRecommendedTimes.length - 1];
    }
    return frames[0]?.time ?? 1.0;
  });

  // 추천 시각이 늦게 도착했을 때, 사용자가 아직 선택하지 않았으면 자동 선택 (이미 선택했으면 덮어쓰지 않음)
  useEffect(() => {
    if (previewMode) return;
    if (aiSupported && snappedRecommendedTimes.length > 0) {
      setSelectedTimes((prev) => {
        if (prev.length === 0) {
          return snappedRecommendedTimes.slice(0, maxAllowedScenes);
        }
        return prev;
      });
      setActiveFrameTime((prev) => {
        if (selectedTimes.length === 0) {
          return snappedRecommendedTimes[snappedRecommendedTimes.length - 1];
        }
        return prev;
      });
    }
  }, [snappedRecommendedTimes, aiSupported, previewMode, maxAllowedScenes]);

  useEffect(() => {
    if (frames.length > 0 && !frames.some((f) => Math.abs(f.time - activeFrameTime) < 0.05)) {
      if (snappedRecommendedTimes.length > 0) {
        setActiveFrameTime(snappedRecommendedTimes[snappedRecommendedTimes.length - 1]);
      } else {
        setActiveFrameTime(frames[0].time);
      }
    }
  }, [frames, snappedRecommendedTimes]);

  const hasAiRecommendations = aiSupported && effectiveRecommendedTimes.length > 0;
  const isAiFailed = aiStatus === 'unavailable' || aiStatus === 'failed';
  const isAiNoDetection = aiSupported && aiStatus === 'ok' && !hasAiRecommendations;
  const isAiSearching =
    !previewMode && aiSupported && !isAiFailed && !isAiNoDetection && !hasAiRecommendations;

  const [aiElapsedSeconds, setAiElapsedSeconds] = useState<number>(0);
  const [aiModalDismissed, setAiModalDismissed] = useState<boolean>(false);

  useEffect(() => {
    if (!isAiSearching) {
      setAiElapsedSeconds(0);
      setAiModalDismissed(false);
      return;
    }

    const timer = setInterval(() => {
      setAiElapsedSeconds((prev) => prev + 1);
    }, 1000);

    return () => clearInterval(timer);
  }, [isAiSearching]);

  const aiProgressPercent = useMemo(() => {
    if (aiElapsedSeconds <= 0) return 5;
    if (aiElapsedSeconds <= 20) return Math.round(5 + (aiElapsedSeconds / 20) * 55);
    if (aiElapsedSeconds <= 45) return Math.round(60 + ((aiElapsedSeconds - 20) / 25) * 28);
    return Math.min(95, Math.round(88 + (aiElapsedSeconds - 45) * 0.5));
  }, [aiElapsedSeconds]);

  const [warningMessage, setWarningMessage] = useState<string>('');
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isWaitingRunning, setIsWaitingRunning] = useState<boolean>(false);
  const [waitingSeconds, setWaitingSeconds] = useState<number>(0);
  const waitingSecondsRef = React.useRef<number>(0);
  const retryTimerRef = React.useRef<any>(null);
  const waitingIntervalRef = React.useRef<any>(null);

  useEffect(() => {
    return () => {
      if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
      if (waitingIntervalRef.current) clearInterval(waitingIntervalRef.current);
    };
  }, []);

  const isTimeRecommended = (t: number) => {
    return aiSupported && snappedRecommendedTimes.some((rt) => Math.abs(rt - t) < 0.05);
  };

  const isTimeSelected = (t: number) => {
    return selectedTimes.some((st) => Math.abs(st - t) < 0.05);
  };

  const handleFrameClick = (t: number) => {
    setWarningMessage('');
    setModeNotice('');
    setActiveFrameTime(t);

    const alreadySelected = isTimeSelected(t);
    if (alreadySelected) {
      setSelectedTimes((prev) => prev.filter((st) => Math.abs(st - t) >= 0.05));
    } else {
      if (selectedTimes.length >= maxAllowedScenes) {
        setWarningMessage(
          evidenceMode === 'video_photos3'
            ? '최대 3장까지 고를 수 있습니다. 이미 선택한 장면을 누르면 취소됩니다.'
            : '최대 4장까지 고를 수 있습니다. 이미 선택한 장면을 누르면 취소됩니다.'
        );
        return;
      }
      setSelectedTimes((prev) => [...prev, t].sort((a, b) => a - b));
    }
  };

  const executeSubmit = async (timesToSubmit: number[]) => {
    if (previewMode) {
      if (onComplete) onComplete(timesToSubmit);
      return;
    }

    setIsSubmitting(true);
    setWarningMessage('');

    try {
      if (analysisId) {
        const payload: any = {
          action: 'continue',
          intake,
          times: timesToSubmit,
          evidence_mode: evidenceMode,
        };
        if (reportMode && reportMode !== 'single') {
          payload.report_mode = reportMode;
        } else if (intake?.report_mode && intake.report_mode !== 'single') {
          payload.report_mode = intake.report_mode;
        }
        await api.submitInputs(analysisId, payload);
      }
      if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
      if (waitingIntervalRef.current) clearInterval(waitingIntervalRef.current);
      waitingSecondsRef.current = 0;
      setWaitingSeconds(0);
      setIsWaitingRunning(false);
      setIsSubmitting(false);
      if (onComplete) {
        onComplete(timesToSubmit);
      }
    } catch (err: any) {
      if (err?.code === 'INVALID_STATUS') {
        setIsWaitingRunning(false);
        setIsSubmitting(false);
        if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
        if (waitingIntervalRef.current) clearInterval(waitingIntervalRef.current);
        waitingSecondsRef.current = 0;
        setWaitingSeconds(0);
        setWarningMessage('현재 상태와 일치하지 않아 화면을 최신 상태로 이동합니다.');
        if (onRecoverStatus) {
          onRecoverStatus();
        }
        return;
      }
      if (
        [
          'LOCATION_TOO_LONG',
          'INVALID_PLATE_NUMBER',
          'NOTE_TOO_LONG',
          'EXTRA_NOTE_REQUIRED',
          'INVALID_OCCURRED_AT',
          'FUTURE_OCCURRED_AT',
          'PAST_OCCURRED_AT',
        ].includes(err?.code)
      ) {
        setIsWaitingRunning(false);
        setIsSubmitting(false);
        if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
        if (waitingIntervalRef.current) clearInterval(waitingIntervalRef.current);
        waitingSecondsRef.current = 0;
        setWaitingSeconds(0);
        let targetStep = 2;
        if (err.code === 'LOCATION_TOO_LONG') targetStep = 3;
        else if (err.code === 'INVALID_PLATE_NUMBER') targetStep = 4;
        else if (err.code === 'NOTE_TOO_LONG' || err.code === 'EXTRA_NOTE_REQUIRED') targetStep = 5;
        if (onBackToIntake) {
          onBackToIntake(targetStep, err.message);
        } else {
          setWarningMessage(err.message || '입력값이 올바르지 않습니다.');
        }
        return;
      }
      if (err?.code === 'ANALYSIS_RUNNING' || err?.status === 409) {
        setIsWaitingRunning(true);
        setIsSubmitting(false);
        if (!waitingIntervalRef.current) {
          waitingIntervalRef.current = setInterval(() => {
            waitingSecondsRef.current += 1;
            setWaitingSeconds(waitingSecondsRef.current);
          }, 1000);
        }
        if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
        retryTimerRef.current = setTimeout(() => {
          if (waitingSecondsRef.current < 150) {
            executeSubmit(timesToSubmit);
          }
        }, 3000);
      } else {
        setIsWaitingRunning(false);
        setIsSubmitting(false);
        if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
        if (waitingIntervalRef.current) clearInterval(waitingIntervalRef.current);
        waitingSecondsRef.current = 0;
        setWaitingSeconds(0);
        setWarningMessage(err?.message || '초안 생성 요청 중 오류가 발생했습니다.');
      }
    }
  };

  const handleSubmit = () => {
    if (selectedTimes.length === 0 || isSubmitting || isWaitingRunning) return;
    executeSubmit(selectedTimes);
  };

  const activeTimeLabel = formatSecToTimeLabel(activeFrameTime);

  const hasRecommendedSelected =
    aiSupported &&
    snappedRecommendedTimes.length > 0 &&
    selectedTimes.some((st) => snappedRecommendedTimes.some((rt) => Math.abs(rt - st) < 0.05));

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
          padding: '40px 16px',
          boxSizing: 'border-box',
        }}
      >
        <div
          style={{
            width: '100%',
            maxWidth: '1120px',
            margin: '0 auto',
            padding: '32px',
            boxSizing: 'border-box',
            display: 'flex',
            flexDirection: 'column',
            gap: '24px',
            background: '#ffffff',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
          }}
        >
          {/* Title Area */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
              <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>신고에 첨부할 장면 고르기</h1>
              {isAiFailed ? (
                <span
                  data-testid="ai-status-badge"
                  style={{
                    padding: '4px 10px',
                    background: '#f4f5f6',
                    color: '#58616a',
                    fontSize: '13px',
                    fontWeight: 600,
                    borderRadius: '16px',
                  }}
                >
                  AI 추천을 쓸 수 없습니다. 직접 골라 주세요.
                </span>
              ) : isAiNoDetection ? (
                <span
                  data-testid="ai-status-badge"
                  role="status"
                  aria-live="polite"
                  style={{
                    padding: '4px 10px',
                    background: '#f4f5f6',
                    color: '#58616a',
                    fontSize: '13px',
                    fontWeight: 600,
                    borderRadius: '16px',
                  }}
                >
                  AI가 위반 장면을 찾지 못했습니다. 아래 장면에서 직접 골라 주세요.
                </span>
              ) : isAiSearching && aiModalDismissed ? (
                <span
                  data-testid="ai-status-badge"
                  role="status"
                  aria-live="polite"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '6px',
                    padding: '4px 10px',
                    background: '#e7f4fe',
                    color: '#0b50d0',
                    fontSize: '13px',
                    fontWeight: 600,
                    borderRadius: '16px',
                  }}
                >
                  <Spinner size={16} color="#0b50d0" />
                  <span>AI가 장면을 찾는 중입니다 · {aiElapsedSeconds}초 경과</span>
                </span>
              ) : null}
            </div>
            {aiSupported ? (
              <p style={{ margin: 0, fontSize: '17px', lineHeight: 1.6, color: '#464c53' }}>
                최대 {maxAllowedScenes}장까지 고를 수 있습니다.{' '}
                {hasRecommendedSelected
                  ? 'AI가 찾은 장면은 미리 골라 두었고, 눌러서 바꿀 수 있습니다.'
                  : '장면을 직접 골라 주세요.'}
              </p>
            ) : (
              <p style={{ margin: 0, fontSize: '17px', lineHeight: 1.6, color: '#464c53' }}>
                최대 {maxAllowedScenes}장까지 고를 수 있습니다. 이 유형은 AI가 장면을 찾지 않습니다. 위반이 보이는 장면을 직접 골라 주세요.
              </p>
            )}
          </div>

          {/* 받을 자료 선택 (T19-4) */}
          <div
            role="group"
            aria-labelledby="evidence-mode-label"
            data-testid="evidence-mode-group"
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
              padding: '16px 20px',
              background: '#f8f9fa',
              borderRadius: '8px',
              border: '1px solid #e6e8ea',
            }}
          >
            <span id="evidence-mode-label" style={{ fontSize: '15px', fontWeight: 700, color: '#1e2124' }}>
              받을 자료
            </span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '20px', alignItems: 'center' }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', fontSize: '15px' }}>
                <input
                  type="radio"
                  name="evidence_mode"
                  value="photos4"
                  checked={evidenceMode === 'photos4'}
                  onChange={() => handleModeChange('photos4')}
                  style={{ width: '18px', height: '18px', cursor: 'pointer' }}
                />
                사진 4장 (기본)
              </label>
              <label
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  cursor: isAttachmentTooLarge ? 'not-allowed' : 'pointer',
                  fontSize: '15px',
                  color: isAttachmentTooLarge ? '#8a949e' : 'inherit',
                }}
              >
                <input
                  type="radio"
                  name="evidence_mode"
                  value="video_photos3"
                  checked={evidenceMode === 'video_photos3'}
                  disabled={isAttachmentTooLarge}
                  onChange={() => handleModeChange('video_photos3')}
                  style={{ width: '18px', height: '18px', cursor: isAttachmentTooLarge ? 'not-allowed' : 'pointer' }}
                />
                영상 1개 + 사진 3장
              </label>
            </div>

            {isAttachmentTooLarge && (
              <span data-testid="attachment-too-large-warning" style={{ fontSize: '13px', color: '#bd2c0f' }}>
                첨부 자료 용량이 150MB를 초과하여 영상 모드를 선택할 수 없습니다.
              </span>
            )}

            {evidenceMode === 'video_photos3' && (
              <div
                data-testid="video-mode-notice"
                style={{
                  padding: '10px 14px',
                  background: '#ecf2fe',
                  borderRadius: '6px',
                  fontSize: '13px',
                  lineHeight: 1.5,
                  color: '#0b50d0',
                }}
              >
                사진 전용을 고르면 원본 영상은 장면 생성 뒤 바로 삭제되고, 사진은 확정 후 30분 뒤 삭제됩니다. 영상 포함을 고르면 영상과 사진 모두 확정 후 30분 뒤 삭제됩니다. 안전신문고 첨부는 영상·사진 합쳐 4개까지예요.
              </div>
            )}

            {modeNotice && (
              <div
                data-testid="mode-deselection-notice"
                style={{
                  padding: '8px 12px',
                  background: '#fef3e8',
                  borderRadius: '6px',
                  fontSize: '13px',
                  color: '#bd2c0f',
                }}
              >
                {modeNotice}
              </div>
            )}
          </div>

          {isWaitingRunning && (
            <div
              role="status"
              data-testid="waiting-running-banner"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '12px',
                padding: '16px 20px',
                background: '#e7f4fe',
                borderRadius: '8px',
                border: '1px solid #c5ddfc',
                color: '#0b50d0',
              }}
            >
              <Spinner size={16} color="#0b50d0" />
              <span style={{ fontSize: '15px', fontWeight: 600 }}>
                AI 분석이 끝나는 대로 자동으로 이어서 진행합니다 ({waitingSeconds}초 경과)
              </span>
              {waitingSeconds >= 150 && (
                <button
                  type="button"
                  data-testid="retry-submit-button"
                  onClick={() => {
                    waitingSecondsRef.current = 0;
                    setWaitingSeconds(0);
                    executeSubmit(selectedTimes);
                  }}
                  style={{
                    marginLeft: 'auto',
                    padding: '6px 14px',
                    borderRadius: '4px',
                    background: '#0b50d0',
                    color: '#ffffff',
                    border: 'none',
                    fontSize: '14px',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  다시 시도
                </button>
              )}
            </div>
          )}

          {frames.length === 0 ? (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                padding: '80px 24px',
                background: '#f8f9fa',
                borderRadius: '8px',
                border: '1px solid #e6e8ea',
                textAlign: 'center',
                gap: '8px',
              }}
              role="status"
            >
              <Spinner size={24} color="#256ef4" />
              <strong style={{ fontSize: '18px', color: '#1e2124', marginTop: '8px' }}>
                장면 사진을 준비하고 있습니다
              </strong>
              <span style={{ fontSize: '15px', color: '#58616a' }}>
                잠시만 기다려 주세요
              </span>
            </div>
          ) : (
            /* Columns */
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '32px', alignItems: 'flex-start' }}>
              {/* Left Preview Column */}
              <div style={{ flex: '1 1 460px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <div
                  role="img"
                  aria-label={`크게 보기, ${activeTimeLabel} 장면`}
                  style={{
                    aspectRatio: '16 / 9',
                    borderRadius: '6px',
                    background: '#464c53',
                    position: 'relative',
                    overflow: 'hidden',
                  }}
                >
                  {previewMode ? (
                    <div
                      style={{
                        position: 'absolute',
                        left: '48%',
                        bottom: 0,
                        width: '8px',
                        height: '62%',
                        background: '#ffc95c',
                      }}
                    />
                  ) : (
                    <CandidateImage
                      src={api.getFrameUrl(
                        analysisId,
                        frames.find((f) => Math.abs(f.time - activeFrameTime) < 0.05)?.frame_no ?? 1
                      )}
                      alt={`${activeTimeLabel} 장면`}
                      style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                    />
                  )}
                  <div
                    style={{
                      position: 'absolute',
                      left: '12px',
                      top: '12px',
                      padding: '2px 8px',
                      background: '#131416',
                      color: '#ffffff',
                      fontSize: '13px',
                      borderRadius: '2px',
                    }}
                  >
                    {activeTimeLabel}
                  </div>
                </div>
              </div>

              {/* Right Thumbnails Grid */}
              <div style={{ flex: '1 1 420px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <span style={{ fontSize: '17px', fontWeight: 700 }}>영상 장면</span>
                  <span style={{ fontSize: '15px', color: '#464c53' }}>
                    선택 <strong style={{ color: '#0b50d0' }}>{selectedTimes.length}</strong> / {maxAllowedScenes}
                  </span>
                </div>

                <div className="sd-scenes-grid" data-testid="scenes-thumbnail-grid">
                  {frames.map((frame) => {
                    const t = frame.time;
                    const formattedTime = formatSecToTimeLabel(t);
                    const isSelected = isTimeSelected(t);
                    const isRecommended = isTimeRecommended(t);
                    const ariaLabel = `${formattedTime} 장면${isRecommended ? ', AI 추천' : ''}${
                      isSelected ? ', 선택됨' : ''
                    }`;

                    return (
                      <button
                        key={frame.frame_no}
                        type="button"
                        aria-label={ariaLabel}
                        aria-pressed={isSelected}
                        onClick={() => handleFrameClick(t)}
                        style={{
                          position: 'relative',
                          height: '64px',
                          padding: 0,
                          borderRadius: '4px',
                          background: '#58616a',
                          cursor: 'pointer',
                          border: isSelected ? '2px solid #256ef4' : '1px solid #cdd1d5',
                          overflow: 'hidden',
                        }}
                      >
                        {!previewMode && (
                          <CandidateImage
                            src={api.getFrameUrl(analysisId, frame.frame_no)}
                            alt={formattedTime}
                            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                          />
                        )}
                        <span
                          style={{
                            position: 'absolute',
                            left: '4px',
                            bottom: '4px',
                            fontSize: '12px',
                            color: '#ffffff',
                            textShadow: '0 1px 2px rgba(0,0,0,0.8)',
                          }}
                        >
                          {formattedTime}
                        </span>
                        {isSelected && (
                          <span
                            style={{
                              position: 'absolute',
                              right: '4px',
                              top: '4px',
                              width: '20px',
                              height: '20px',
                              borderRadius: '50%',
                              background: '#256ef4',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                            }}
                          >
                            <svg
                              aria-hidden="true"
                              width="12"
                              height="12"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="#ffffff"
                              strokeWidth="3"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            >
                              <path d="M5 12l5 5 9-10" />
                            </svg>
                          </span>
                        )}
                        {isRecommended && (
                          <span
                            style={{
                              position: 'absolute',
                              left: '4px',
                              top: '4px',
                              padding: '1px 4px',
                              background: '#ffffff',
                              color: '#0b50d0',
                              fontSize: '11px',
                              fontWeight: 700,
                              borderRadius: '2px',
                            }}
                          >
                            AI 추천
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>

                {warningMessage && (
                  <span style={{ fontSize: '13px', color: '#8a5c00' }}>
                    {warningMessage}
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Action buttons */}
          <div className="sd-scenes-actions" data-testid="scenes-actions" style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', justifyContent: 'flex-end', alignItems: 'center' }}>
            {onBackToIntake && (
              <button
                type="button"
                onClick={() => onBackToIntake()}
                data-testid="back-to-intake-button"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  minHeight: '52px',
                  padding: '0 20px',
                  border: '1px solid #cdd1d5',
                  borderRadius: '6px',
                  color: '#33363d',
                  background: '#ffffff',
                  fontSize: '17px',
                  cursor: 'pointer',
                  marginRight: 'auto',
                }}
              >
                이전(문진 수정)
              </button>
            )}
            <button
              type="button"
              onClick={onAbort}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                minHeight: '52px',
                padding: '0 20px',
                border: '1px solid #cdd1d5',
                borderRadius: '6px',
                color: '#33363d',
                background: '#ffffff',
                textDecoration: 'none',
                fontSize: '17px',
                cursor: 'pointer',
              }}
            >
              신고하지 않고 끝내기
            </button>
            <button
              type="button"
              onClick={handleSubmit}
              disabled={selectedTimes.length === 0 || isSubmitting}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                minHeight: '52px',
                padding: '0 28px',
                borderRadius: '6px',
                background: '#256ef4',
                color: '#ffffff',
                border: 0,
                fontSize: '17px',
                fontWeight: 700,
                cursor: selectedTimes.length === 0 || isSubmitting ? 'not-allowed' : 'pointer',
                opacity: selectedTimes.length === 0 || isSubmitting ? 0.6 : 1,
              }}
            >
              이 장면으로 초안 만들기
            </button>
          </div>
        </div>
      </main>

      {isAiSearching && !aiModalDismissed && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ background: 'rgba(19, 20, 22, 0.5)' }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="ai-searching-modal-title"
            data-testid="ai-searching-modal"
            style={{
              width: '100%',
              maxWidth: '440px',
              boxSizing: 'border-box',
              padding: '28px 24px 24px',
              background: '#ffffff',
              borderRadius: '8px',
              boxShadow: '0 4px 12px rgba(0, 0, 0, 0.12)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'stretch',
              textAlign: 'center',
              gap: '16px',
            }}
          >
            <h2
              id="ai-searching-modal-title"
              style={{ margin: 0, fontSize: '19px', fontWeight: 700, color: '#1e2124' }}
            >
              AI가 위반 장면을 고르고 있습니다
            </h2>
            <p style={{ margin: 0, fontSize: '15px', lineHeight: 1.6, color: '#464c53' }}>
              {aiElapsedSeconds >= 40 ? (
                <>
                  응답이 평소보다 오래 걸리고 있습니다.
                  <br />
                  영상 화면에서 직접 장면을 골라 주세요.
                </>
              ) : (
                <>
                  영상을 살펴보고 신고에 알맞은 장면을 찾고 있어요.
                  <br />
                  잠시만 기다려 주세요.
                </>
              )}
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', width: '100%' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '13px', color: '#58616a', fontWeight: 500 }}>
                  분석 진행률
                </span>
                <span
                  data-testid="ai-searching-modal-percent"
                  style={{ fontSize: '14px', fontWeight: 700, color: '#0b50d0' }}
                >
                  {aiProgressPercent}%
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={aiProgressPercent}
                data-testid="ai-searching-modal-progressbar"
                style={{
                  width: '100%',
                  height: '10px',
                  borderRadius: '9999px',
                  background: '#e6e8ea',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${aiProgressPercent}%`,
                    height: '100%',
                    borderRadius: '9999px',
                    background: 'linear-gradient(90deg, #256ef4 0%, #0b50d0 100%)',
                    transition: 'width 0.6s ease',
                  }}
                />
              </div>
            </div>
            <button
              type="button"
              data-testid="ai-searching-manual-bypass"
              onClick={() => setAiModalDismissed(true)}
              style={
                aiElapsedSeconds >= 40
                  ? {
                      width: '100%',
                      minHeight: '52px',
                      border: 0,
                      borderRadius: '6px',
                      background: '#256ef4',
                      color: '#ffffff',
                      fontFamily: 'inherit',
                      fontSize: '17px',
                      fontWeight: 700,
                      cursor: 'pointer',
                    }
                  : {
                      width: '100%',
                      minHeight: '48px',
                      border: '1px solid #cdd1d5',
                      borderRadius: '6px',
                      background: '#ffffff',
                      color: '#33363d',
                      fontFamily: 'inherit',
                      fontSize: '15px',
                      fontWeight: 500,
                      cursor: 'pointer',
                    }
              }
            >
              영상 화면에서 직접 고르기
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
