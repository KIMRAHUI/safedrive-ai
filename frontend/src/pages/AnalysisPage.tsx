import React, { useState, useEffect, useRef } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useUpload } from '../context/UploadContext';
import { useAuth } from '../context/AuthContext';
import { api, AnalysisDetailDto } from '../lib/api';
import { PageLoading } from '../components/common/PageLoading';
import { IntakeStep, IntakeData } from '../components/analysis/IntakeStep';
import { ScenesStep } from '../components/analysis/ScenesStep';
import { ReviewStep } from '../components/analysis/ReviewStep';
import { DoneStep } from '../components/analysis/DoneStep';
import { AnalysisErrorView } from '../components/analysis/AnalysisErrorView';
import { Header } from '../components/common/Header';
import { Footer } from '../components/common/Footer';
import { Spinner } from '../components/common/Spinner';
import { CheckIcon } from '../components/common/Icons';

export const DRAFTING_STAGES = [
  { key: 'build_evidence', label: '증거 사진 만드는 중' },
  { key: 'retrieve_law', label: '관련 법령 찾는 중' },
  { key: 'generate_draft', label: '초안 쓰는 중' },
  { key: 'verify_draft', label: '초안 검토하는 중' },
] as const;

export const AnalysisPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { user } = useAuth();
  const { selectedFile } = useUpload();

  const isNew = !id || id === 'new';
  const displayNickname = user?.nickname || '사용자';

  // Analysis state
  const [analysisId, setAnalysisId] = useState<string | null>(isNew ? null : id || null);
  const [analysisData, setAnalysisData] = useState<AnalysisDetailDto | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(!isNew);
  const [errorStatus, setErrorStatus] = useState<
    'not_found' | 'failed' | 'expired' | 'disconnected' | null
  >(null);

  // Workflow steps: 'intake' | 'scenes' | 'drafting' | 'review' | 'done'
  const [currentStep, setCurrentStep] = useState<
    'intake' | 'scenes' | 'drafting' | 'review' | 'done'
  >(isNew ? 'intake' : 'intake');

  // Intake data & selected times
  const [intakeData, setIntakeData] = useState<IntakeData | null>(null);
  const [selectedTimes, setSelectedTimes] = useState<number[]>([]);
  const [violationType, setViolationType] = useState<string>('');
  const [intakeStepOverride, setIntakeStepOverride] = useState<number | undefined>(undefined);
  const [intakeErrorOverride, setIntakeErrorOverride] = useState<string | undefined>(undefined);
  const [approvedDraft, setApprovedDraft] = useState<{ title: string; body: string } | null>(null);

  // Drafting progress state
  const [draftingStepIndex, setDraftingStepIndex] = useState<number>(0);
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);

  useEffect(() => {
    if (currentStep !== 'drafting') {
      setDraftingStepIndex(0);
      setElapsedSeconds(0);
      hasNavigatedToReviewRef.current = false;
      return;
    }

    const timer = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);

    return () => clearInterval(timer);
  }, [currentStep]);

  // Drafting status auxiliary polling (every 3 seconds)
  useEffect(() => {
    if (currentStep !== 'drafting' || !analysisId) return;

    const interval = setInterval(async () => {
      if (hasNavigatedToReviewRef.current) return;
      try {
        const data = await api.getAnalysis(analysisId);
        if (data.status === 'awaiting_review') {
          moveToReview(data.draft, data.regenerate_left);
        } else if (data.status === 'completed') {
          isTerminalRef.current = true;
          setAnalysisData(data);
          setCurrentStep('done');
        } else if (data.status === 'failed') {
          isTerminalRef.current = true;
          setErrorStatus('failed');
        } else if (data.status === 'expired') {
          isTerminalRef.current = true;
          setErrorStatus('expired');
        }
      } catch {
        // ignore polling network errors silently
      }
    }, 3000);

    return () => clearInterval(interval);
  }, [currentStep, analysisId]);

  const sseRef = useRef<EventSource | null>(null);
  const isTerminalRef = useRef<boolean>(false);
  const isReconnectingRef = useRef<boolean>(false);
  const retryCountRef = useRef<number>(0);
  const reconnectTimerRef = useRef<any>(null);
  const hasNavigatedToReviewRef = useRef<boolean>(false);
  const connectSseRef = useRef<(() => void) | null>(null);

  // Helper for single navigation to review step (prevents duplicate transitions)
  const moveToReview = (draftData?: any, regenerateLeft?: number) => {
    if (hasNavigatedToReviewRef.current) return;
    hasNavigatedToReviewRef.current = true;
    setAnalysisData((prev) =>
      prev
        ? {
            ...prev,
            status: 'awaiting_review',
            draft: draftData ?? prev.draft,
            regenerate_left: regenerateLeft ?? prev.regenerate_left,
          }
        : prev
    );
    setCurrentStep('review');
    if (analysisId) {
      fetchAnalysis(analysisId, { silentError: true });
    }
  };

  // 1. If on /analyses/new and no video file was uploaded, redirect to home/upload
  useEffect(() => {
    if (isNew && !selectedFile) {
      navigate('/', { replace: true });
    }
  }, [isNew, selectedFile, navigate]);

  // 2. Load existing analysis on mount or id change
  const fetchAnalysis = async (
    targetId: string,
    options?: { silentError?: boolean }
  ): Promise<AnalysisDetailDto | null> => {
    try {
      const data = await api.getAnalysis(targetId);
      setAnalysisData(data);
      setViolationType(data.violation_type);

      if (data.status === 'failed') {
        setErrorStatus('failed');
      } else if (data.status === 'expired') {
        setErrorStatus('expired');
      } else if (data.status === 'completed') {
        setCurrentStep('done');
      } else if (data.status === 'awaiting_review') {
        setCurrentStep('review');
      } else if (data.status === 'drafting') {
        if (!hasNavigatedToReviewRef.current) {
          setCurrentStep('drafting');
        }
      } else if (data.status === 'awaiting_inputs') {
        // If intake already completed in this session, show scenes, otherwise intake
        setCurrentStep((prev) => (prev === 'scenes' ? 'scenes' : 'intake'));
      } else {
        setCurrentStep((prev) => (prev === 'intake' ? 'intake' : prev));
      }
      return data;
    } catch (err: any) {
      if (!options?.silentError) {
        if (err?.status === 404) {
          setErrorStatus('not_found');
        } else {
          setErrorStatus('failed');
        }
      }
      return null;
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (!isNew && id) {
      setAnalysisId(id);
      fetchAnalysis(id);
    }
  }, [isNew, id]);

  // 3. Connect to SSE for real-time status updates (without polling)
  useEffect(() => {
    if (!analysisId) return;

    isTerminalRef.current = false;
    isReconnectingRef.current = false;
    retryCountRef.current = 0;

    let isSubscribed = true;

    const connectSse = () => {
      if (!isSubscribed || isTerminalRef.current) return;

      if (sseRef.current) {
        sseRef.current.close();
        sseRef.current = null;
      }

      const sseUrl = `/api/analyses/${analysisId}/events`;
      const sse = new EventSource(sseUrl);
      sseRef.current = sse;

      const handleEvent = (event: MessageEvent) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.ai_status) {
            setAnalysisData((prev) => (prev ? { ...prev, ai_status: payload.ai_status } : prev));
          }
          if (payload.status) {
            const status = payload.status;
            if (status === 'failed') {
              isTerminalRef.current = true;
              setErrorStatus('failed');
              sse.close();
            } else if (status === 'expired') {
              isTerminalRef.current = true;
              setErrorStatus('expired');
              sse.close();
            } else if (status === 'aborted') {
              isTerminalRef.current = true;
              sse.close();
            } else if (status === 'completed') {
              isTerminalRef.current = true;
              setCurrentStep('done');
              fetchAnalysis(analysisId, { silentError: true });
              sse.close();
            } else if (status === 'awaiting_inputs') {
              setAnalysisData((prev) => (prev ? { ...prev, status: 'awaiting_inputs' } : prev));
              fetchAnalysis(analysisId, { silentError: true });
            } else if (status === 'awaiting_review') {
              moveToReview(payload.draft, payload.regenerate_left);
            } else if (status === 'drafting') {
              setAnalysisData((prev) => (prev ? { ...prev, status: 'drafting' } : prev));
              setCurrentStep('drafting');
            }
          }
        } catch {
          // ignore parse errors
        }
      };

      const isValidCandidateFrames = (
        frames: unknown
      ): frames is Array<{ frame_no: number; time: number }> => {
        if (!Array.isArray(frames) || frames.length === 0) return false;
        return frames.every(
          (f) =>
            typeof f === 'object' &&
            f !== null &&
            typeof (f as { frame_no?: unknown }).frame_no === 'number' &&
            !Number.isNaN((f as { frame_no?: unknown }).frame_no) &&
            typeof (f as { time?: unknown }).time === 'number' &&
            !Number.isNaN((f as { time?: unknown }).time)
        );
      };

      const handleFramesReady = (event?: MessageEvent) => {
        if (event && event.data) {
          try {
            const payload = JSON.parse(event.data);
            if (isValidCandidateFrames(payload.candidate_frames)) {
              setAnalysisData((prev) =>
                prev ? { ...prev, candidate_frames: payload.candidate_frames } : prev
              );
            }
          } catch {
            // ignore
          }
        }
        fetchAnalysis(analysisId, { silentError: true });
      };

      const handleAwaitingInputs = (event: MessageEvent) => {
        try {
          const payload = JSON.parse(event.data);
          const validFrames = isValidCandidateFrames(payload.candidate_frames)
            ? payload.candidate_frames
            : undefined;
          setAnalysisData((prev) =>
            prev
              ? {
                  ...prev,
                  status: 'awaiting_inputs',
                  ...(payload.ai_status ? { ai_status: payload.ai_status } : {}),
                  ...(validFrames ? { candidate_frames: validFrames } : {}),
                  recommended_times: Array.isArray(payload.recommended_times)
                    ? payload.recommended_times
                    : prev.recommended_times,
                }
              : prev
          );
        } catch {
          // ignore
        }
        fetchAnalysis(analysisId, { silentError: true });
      };

      const handleAwaitingReview = (event: MessageEvent) => {
        try {
          const payload = JSON.parse(event.data);
          moveToReview(payload.draft, payload.regenerate_left);
        } catch {
          moveToReview();
        }
      };

      const handleCompleted = () => {
        isTerminalRef.current = true;
        setCurrentStep('done');
        fetchAnalysis(analysisId, { silentError: true });
        sse.close();
      };

      const handleFailed = () => {
        isTerminalRef.current = true;
        setErrorStatus('failed');
        sse.close();
      };

      const handleAborted = () => {
        isTerminalRef.current = true;
        sse.close();
        navigate('/');
      };

      const handleAiResult = (event: MessageEvent) => {
        try {
          const payload = JSON.parse(event.data);
          setAnalysisData((prev) =>
            prev
              ? {
                  ...prev,
                  ai_candidate: payload.ai_candidate,
                  ai_status: payload.ai_status ?? prev.ai_status,
                  recommended_times: payload.recommended_times ?? prev.recommended_times,
                }
              : prev
          );
        } catch {
          // ignore
        }
      };

      const handleExpired = () => {
        isTerminalRef.current = true;
        setErrorStatus('expired');
        sse.close();
      };

      const handleNodeEvent = (event: MessageEvent) => {
        try {
          const payload = JSON.parse(event.data);
          const step = payload.step;
          if (step === 'build_evidence') {
            setDraftingStepIndex((prev) => Math.max(prev, 1));
          } else if (step === 'retrieve_law') {
            setDraftingStepIndex((prev) => Math.max(prev, 2));
          } else if (step === 'generate_draft') {
            setDraftingStepIndex((prev) => Math.max(prev, 3));
          } else if (step === 'verify_draft') {
            setDraftingStepIndex((prev) => Math.max(prev, 4));
          }
        } catch {
          // ignore parse errors
        }
      };

      sse.addEventListener('snapshot', handleEvent);
      sse.addEventListener('status', handleEvent);
      sse.addEventListener('frames_ready', handleFramesReady);
      sse.addEventListener('awaiting_inputs', handleAwaitingInputs);
      sse.addEventListener('node', handleNodeEvent);
      sse.addEventListener('awaiting_review', handleAwaitingReview);
      sse.addEventListener('completed', handleCompleted);
      sse.addEventListener('failed', handleFailed);
      sse.addEventListener('aborted', handleAborted);
      sse.addEventListener('ai_result', handleAiResult);
      sse.addEventListener('expired', handleExpired);
      sse.onmessage = handleEvent;

      sse.onerror = () => {
        if (!isSubscribed || isTerminalRef.current) {
          sse.close();
          return;
        }

        if (isReconnectingRef.current) {
          return;
        }

        scheduleReconnect();
      };
    };

    const scheduleReconnect = () => {
      if (!isSubscribed || isTerminalRef.current) {
        isReconnectingRef.current = false;
        return;
      }

      if (retryCountRef.current >= 5) {
        isTerminalRef.current = true;
        isReconnectingRef.current = false;
        if (sseRef.current) {
          sseRef.current.close();
          sseRef.current = null;
        }
        setErrorStatus('disconnected');
        return;
      }

      isReconnectingRef.current = true;
      if (sseRef.current) {
        sseRef.current.close();
        sseRef.current = null;
      }

      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
      }

      reconnectTimerRef.current = setTimeout(async () => {
        if (!isSubscribed || isTerminalRef.current) {
          isReconnectingRef.current = false;
          return;
        }

        retryCountRef.current += 1;

        try {
          const data = await fetchAnalysis(analysisId, { silentError: true });
          if (!data) {
            isReconnectingRef.current = false;
            scheduleReconnect();
            return;
          }

          if (
            data.status === 'completed' ||
            data.status === 'aborted' ||
            data.status === 'failed' ||
            data.status === 'expired'
          ) {
            isTerminalRef.current = true;
            isReconnectingRef.current = false;
            return;
          }

          isReconnectingRef.current = false;
          connectSse();
        } catch {
          isReconnectingRef.current = false;
          scheduleReconnect();
        }
      }, 5000);
    };

    connectSseRef.current = connectSse;
    connectSse();

    return () => {
      isSubscribed = false;
      isTerminalRef.current = true;
      connectSseRef.current = null;
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (sseRef.current) {
        sseRef.current.close();
        sseRef.current = null;
      }
    };
  }, [analysisId]);

  const handleManualRefresh = async () => {
    if (!analysisId) return;
    try {
      const data = await api.getAnalysis(analysisId);
      setAnalysisData(data);
      if (data.status === 'awaiting_review') {
        moveToReview(data.draft, data.regenerate_left);
      } else if (data.status === 'completed') {
        isTerminalRef.current = true;
        setCurrentStep('done');
      } else if (data.status === 'failed') {
        isTerminalRef.current = true;
        setErrorStatus('failed');
      } else if (data.status === 'expired') {
        isTerminalRef.current = true;
        setErrorStatus('expired');
      } else {
        connectSseRef.current?.();
      }
    } catch {
      connectSseRef.current?.();
    }
  };

  // Handlers for step transitions
  const handleIntakeComplete = async (
    createdId: string,
    intake: IntakeData,
    type: string,
    mode?: 'single' | 'multi'
  ) => {
    setAnalysisId(createdId);
    setIntakeData(intake);
    setViolationType(type);

    // Fetch candidate frames
    try {
      const data = await api.getAnalysis(createdId);
      if (mode && !data.report_mode) {
        data.report_mode = mode;
      }
      setAnalysisData(data);
      setCurrentStep('scenes');
    } catch {
      setCurrentStep('scenes');
    }
  };

  const handleScenesComplete = (times: number[]) => {
    setSelectedTimes(times);
    setCurrentStep('drafting');
  };

  const handleReviewApprove = (finalDraft?: { title: string; body: string }) => {
    if (finalDraft) {
      setApprovedDraft(finalDraft);
    }
    setCurrentStep('done');
  };

  const handleReviewRegenerate = () => {
    setCurrentStep('drafting');
  };

  const handleBackToIntake = (step?: number, errorMsg?: string) => {
    setIntakeStepOverride(step);
    setIntakeErrorOverride(errorMsg);
    setCurrentStep('intake');
  };

  const handleRecoverStatus = async () => {
    if (!analysisId) return;
    try {
      const data = await api.getAnalysis(analysisId);
      setAnalysisData(data);
      if (data.status === 'awaiting_review') {
        setCurrentStep('review');
      } else if (data.status === 'drafting') {
        setCurrentStep('drafting');
      } else if (data.status === 'completed') {
        setCurrentStep('done');
      } else if (data.status === 'awaiting_inputs') {
        setCurrentStep('scenes');
      }
    } catch {
      // ignore
    }
  };

  const handleAbort = () => {
    navigate('/');
  };

  // Render error view
  if (errorStatus) {
    const errorMsgMap = {
      not_found: '해당 분석을 찾을 수 없습니다. 처음부터 다시 작성해 주세요.',
      failed: '분석 처리 중 오류가 발생했습니다. 다시 시도해 주세요.',
      expired: '분석 유효 시간이 만료되었습니다. 처음부터 다시 작성해 주세요.',
      disconnected: '연결이 끊겼습니다. 새로고침해 주세요.',
    };
    const errorTitleMap = {
      not_found: '분석을 불러올 수 없습니다',
      failed: '분석을 불러올 수 없습니다',
      expired: '분석을 불러올 수 없습니다',
      disconnected: '연결이 끊겼습니다',
    };
    return (
      <AnalysisErrorView
        title={errorTitleMap[errorStatus]}
        message={errorMsgMap[errorStatus]}
        nickname={displayNickname}
      />
    );
  }

  // Render initial loading view
  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading message="분석 정보를 불러오고 있습니다..." />
      </div>
    );
  }

  // Render Step 1: Intake
  if (currentStep === 'intake') {
    return (
      <IntakeStep
        analysisId={analysisId || undefined}
        videoFile={selectedFile}
        initialViolationType={violationType}
        initialIntake={intakeData || undefined}
        initialStep={intakeStepOverride}
        initialError={intakeErrorOverride}
        onComplete={handleIntakeComplete}
        nickname={displayNickname}
        aiSupported={analysisData?.ai_supported}
      />
    );
  }

  // Render Step 2: Scenes
  if (currentStep === 'scenes') {
    return (
      <ScenesStep
        analysisId={analysisId || undefined}
        candidateFrames={analysisData?.candidate_frames}
        recommendedTimes={analysisData?.recommended_times}
        aiSupported={analysisData?.ai_supported ?? true}
        aiStatus={analysisData?.ai_status}
        intake={intakeData}
        reportMode={analysisData?.report_mode || 'single'}
        onComplete={handleScenesComplete}
        onAbort={handleAbort}
        onBackToIntake={handleBackToIntake}
        onRecoverStatus={handleRecoverStatus}
        nickname={displayNickname}
        videoFileSize={selectedFile?.size}
      />
    );
  }

  // Render Drafting Waiting State
  if (currentStep === 'drafting') {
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
        <Header variant="app" nickname={displayNickname} />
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
              maxWidth: '440px',
              padding: '40px 32px',
              background: '#ffffff',
              borderRadius: '12px',
              boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
              display: 'flex',
              flexDirection: 'column',
              gap: '28px',
              boxSizing: 'border-box',
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <h1 style={{ margin: 0, fontSize: '22px', fontWeight: 700, color: '#1e2124' }}>
                신고 초안 생성 중
              </h1>
              <p style={{ margin: 0, fontSize: '15px', lineHeight: 1.5, color: '#58616a' }}>
                AI가 영상을 분석하고 도로교통법 조항을 확인해 초안을 작성합니다.
              </p>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} role="status" aria-live="polite">
              {DRAFTING_STAGES.map((stage, idx) => {
                const isDone = idx < draftingStepIndex;
                const isActive = idx === draftingStepIndex;
                const isWaiting = idx > draftingStepIndex;

                return (
                  <div
                    key={stage.key}
                    data-testid={`drafting-stage-${stage.key}`}
                    data-status={isDone ? 'done' : isActive ? 'active' : 'waiting'}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '12px',
                      fontSize: '16px',
                      color: isDone ? '#1e2124' : isActive ? '#0b50d0' : '#8a949e',
                      fontWeight: isActive ? 700 : isDone ? 500 : 400,
                    }}
                  >
                    <span
                      style={{
                        width: '20px',
                        height: '20px',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        flexShrink: 0,
                      }}
                    >
                      {isDone && <CheckIcon size={18} stroke="#267337" />}
                      {isActive && <Spinner size={16} color="#0b50d0" />}
                      {isWaiting && (
                        <span
                          style={{
                            width: '14px',
                            height: '14px',
                            borderRadius: '50%',
                            border: '2px solid #cdd1d5',
                            boxSizing: 'border-box',
                          }}
                        />
                      )}
                    </span>
                    <span>{stage.label}</span>
                  </div>
                );
              })}
            </div>

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: '8px',
                paddingTop: '8px',
                borderTop: '1px solid #f0f2f4',
              }}
            >
              <span
                data-testid="elapsed-timer"
                style={{ fontSize: '15px', fontWeight: 600, color: '#464c53' }}
              >
                {elapsedSeconds}초 경과
              </span>
              {elapsedSeconds >= 20 && (
                <button
                  type="button"
                  data-testid="refresh-button"
                  onClick={handleManualRefresh}
                  style={{
                    padding: '8px 16px',
                    borderRadius: '6px',
                    border: '1px solid #cdd1d5',
                    background: '#ffffff',
                    color: '#1e2124',
                    fontSize: '14px',
                    fontWeight: 600,
                    cursor: 'pointer',
                    fontFamily: 'inherit',
                  }}
                >
                  새로고침
                </button>
              )}
              {elapsedSeconds > 60 && (
                <p
                  data-testid="delayed-notice"
                  style={{
                    margin: 0,
                    fontSize: '13px',
                    color: '#bd2c0f',
                    textAlign: 'center',
                    lineHeight: 1.5,
                  }}
                >
                  평소보다 오래 걸리고 있습니다. 잠시만 더 기다려 주세요.
                </p>
              )}
            </div>
          </div>
        </main>
        <Footer />
      </div>
    );
  }

  // Render Step 3: Review
  if (currentStep === 'review') {
    return (
      <ReviewStep
        analysisId={analysisId || undefined}
        draft={analysisData?.draft}
        violationType={violationType}
        reportMode={analysisData?.report_mode || 'single'}
        evidenceTimes={
          selectedTimes.length > 0
            ? selectedTimes
            : analysisData?.evidence_times || []
        }
        regenerateLeft={analysisData?.regenerate_left ?? 1}
        onApprove={handleReviewApprove}
        onRegenerate={handleReviewRegenerate}
        onAbort={handleAbort}
        nickname={displayNickname}
      />
    );
  }

  // Render Step 4: Done
  return (
    <DoneStep
      analysisId={analysisId || undefined}
      evidenceCount={
        selectedTimes.length > 0
          ? selectedTimes.length
          : (analysisData?.evidence_count ?? analysisData?.evidence_times?.length ?? 0)
      }
      evidenceMode={analysisData?.evidence_mode || 'photos4'}
      evidenceExpiresAt={analysisData?.evidence_expires_at}
      evidenceVideoAvailable={analysisData?.evidence_video_available}
      reportMode={analysisData?.report_mode || 'single'}
      title={approvedDraft?.title || analysisData?.draft?.title}
      body={approvedDraft?.body || analysisData?.draft?.body}
      nickname={displayNickname}
    />
  );
};
