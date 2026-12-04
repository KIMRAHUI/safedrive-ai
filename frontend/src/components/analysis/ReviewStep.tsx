import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { Header } from '../common/Header';
import { FieldMessage } from '../common/FieldMessage';
import { api, DraftReportDto } from '../../lib/api';
import { copyTextWithFallback } from '../../lib/clipboard';
import { formatSecToTimeLabel } from './ScenesStep';

const EvidenceThumb: React.FC<{
  baseUrl: string;
  label: string;
  index: number;
  previewMode?: boolean;
}> = ({ baseUrl, label, index, previewMode }) => {
  const [failed, setFailed] = useState(false);
  const [retryCount, setRetryCount] = useState(0);

  const src =
    retryCount === 0
      ? baseUrl
      : `${baseUrl}${baseUrl.includes('?') ? '&' : '?'}retry=${retryCount}`;

  return (
    <div
      role="img"
      aria-label={`${label} 장면`}
      style={{
        aspectRatio: '16 / 9',
        borderRadius: '4px',
        background: failed ? '#f4f5f6' : '#58616a',
        border: failed ? '1px solid #cdd1d5' : 'none',
        position: 'relative',
        overflow: 'hidden',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      {!previewMode && !failed && (
        <img
          src={src}
          alt={`${label} 장면`}
          style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
          onError={() => setFailed(true)}
        />
      )}
      {!previewMode && failed && (
        <div
          data-testid={`evidence-thumb-error-${index + 1}`}
          style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '6px',
            padding: '8px',
            textAlign: 'center',
          }}
        >
          <span style={{ fontSize: '12px', color: '#464c53', fontWeight: 500 }}>
            사진을 불러오지 못했어요
          </span>
          <button
            type="button"
            data-testid={`evidence-thumb-retry-${index + 1}`}
            onClick={() => {
              setFailed(false);
              setRetryCount((c) => c + 1);
            }}
            style={{
              padding: '4px 10px',
              fontSize: '12px',
              fontWeight: 600,
              color: '#0b50d0',
              background: '#ffffff',
              border: '1px solid #cdd1d5',
              borderRadius: '4px',
              cursor: 'pointer',
              fontFamily: 'inherit',
            }}
          >
            다시 시도
          </button>
        </div>
      )}
      <span
        style={{
          position: 'absolute',
          left: '6px',
          bottom: '4px',
          fontSize: '12px',
          color: '#ffffff',
          textShadow: '0 1px 2px rgba(0,0,0,0.8)',
          background: failed ? 'rgba(19, 20, 22, 0.72)' : 'transparent',
          padding: failed ? '1px 4px' : 0,
          borderRadius: failed ? '2px' : 0,
        }}
      >
        {label}
      </span>
    </div>
  );
};

export interface ReviewStepProps {
  analysisId?: string;
  draft?: DraftReportDto | null;
  violationType?: string;
  reportMode?: 'single' | 'multi';
  evidenceTimes?: number[];
  regenerateLeft?: number;
  onApprove?: (finalDraft: { title: string; body: string }) => void;
  onRegenerate?: () => void;
  onAbort?: () => void;
  previewMode?: boolean;
  nickname?: string;
}

export const ReviewStep: React.FC<ReviewStepProps> = ({
  analysisId = 'preview',
  draft,
  violationType = 'center_line',
  reportMode = 'single',
  evidenceTimes,
  regenerateLeft = 1,
  onApprove,
  onRegenerate,
  onAbort,
  previewMode = false,
  nickname = '사용자',
}) => {
  const displayEvidenceTimes = previewMode
    ? (evidenceTimes && evidenceTimes.length > 0 ? evidenceTimes : [5.0, 6.0])
    : (evidenceTimes || []);

  const initialTitle = draft?.title || '';
  const initialBody = draft?.body || '';

  const [title, setTitle] = useState<string>(initialTitle);
  const [body, setBody] = useState<string>(initialBody);
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const [isCopied, setIsCopied] = useState<boolean>(false);
  const [copiedToast, setCopiedToast] = useState<string>('');
  const [openItems, setOpenItems] = useState<Record<number, boolean>>({ 0: true });
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [showRestartConfirm, setShowRestartConfirm] = useState<boolean>(false);
  const [isAborting, setIsAborting] = useState<boolean>(false);
  const titleTextareaRef = useRef<HTMLTextAreaElement>(null);
  const navigate = useNavigate();

  const adjustTitleHeight = useCallback(() => {
    const el = titleTextareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    if (el.scrollHeight > 0) {
      el.style.height = `${Math.max(48, el.scrollHeight + 2)}px`;
    } else {
      el.style.height = '48px';
    }
  }, []);

  useEffect(() => {
    adjustTitleHeight();
  }, [title, isEditing, adjustTitleHeight]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    window.addEventListener('resize', adjustTitleHeight);
    if (typeof document !== 'undefined' && (document as any).fonts?.ready) {
      (document as any).fonts.ready.then(() => {
        adjustTitleHeight();
      }).catch(() => {});
    }
    return () => window.removeEventListener('resize', adjustTitleHeight);
  }, [adjustTitleHeight]);

  const handleRestartClick = () => {
    setShowRestartConfirm(true);
  };

  const handleRestartCancel = () => {
    setShowRestartConfirm(false);
  };

  const handleRestartConfirm = async () => {
    if (isAborting) return;
    setIsAborting(true);
    try {
      if (!previewMode && analysisId && analysisId !== 'preview') {
        await api.submitReview(analysisId, { action: 'abort' });
      }
    } catch {
      // ignore abort error
    } finally {
      setIsAborting(false);
      if (onAbort) {
        onAbort();
      } else {
        navigate('/');
      }
    }
  };

  const paragraphs = body.split('\n\n').filter(Boolean);
  const effectiveReportMode = reportMode || draft?.report_mode || 'single';
  const isOther = violationType === 'other';

  const legalList = draft?.legal_basis || [];

  const toggleAccordion = (idx: number) => {
    setOpenItems((prev) => ({
      ...prev,
      [idx]: !prev[idx],
    }));
  };

  const handleToggleEdit = () => {
    setIsEditing((prev) => !prev);
  };

  const handleCopyDraft = async () => {
    const textToCopy = `${title || ''}\n\n${body || ''}`.trim();
    const ok = await copyTextWithFallback(textToCopy);
    if (ok) {
      setIsCopied(true);
      setCopiedToast('제목과 본문을 복사했어요');
      setTimeout(() => {
        setIsCopied(false);
        setCopiedToast('');
      }, 3000);
    }
  };

  const handleApprove = async () => {
    if (isSubmitting) return;

    if (previewMode) {
      if (onApprove) onApprove({ title, body });
      return;
    }

    setIsSubmitting(true);
    setErrorMessage('');

    try {
      const isEdited = title !== initialTitle || body !== initialBody;
      await api.submitReview(analysisId, {
        action: isEdited ? 'edit' : 'approve',
        draft: isEdited ? { title, body } : undefined,
      });

      if (onApprove) {
        onApprove({ title, body });
      }
    } catch (err: any) {
      setErrorMessage(err.message || '초안 확정 중 오류가 발생했습니다.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleRegenerate = async () => {
    if (regenerateLeft <= 0 || isSubmitting) return;

    if (previewMode) {
      if (onRegenerate) onRegenerate();
      return;
    }

    setIsSubmitting(true);
    setErrorMessage('');

    try {
      await api.submitReview(analysisId, {
        action: 'regenerate',
      });
      if (onRegenerate) {
        onRegenerate();
      }
    } catch (err: any) {
      setErrorMessage(err.message || '다시 추천받기 요청 중 오류가 발생했습니다.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div
      style={{
        minHeight: '1000px',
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
          {/* Disclaimer Banner */}
          <div
            style={{
              display: 'flex',
              gap: '10px',
              alignItems: 'flex-start',
              padding: '14px 16px',
              background: '#e7f4fe',
              borderRadius: '6px',
              fontSize: '15px',
              lineHeight: 1.6,
              color: '#053961',
            }}
          >
            <svg
              aria-hidden="true"
              style={{ flex: 'none', marginTop: '3px' }}
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="#096ab3"
              strokeWidth="2"
              strokeLinecap="round"
            >
              <circle cx="12" cy="12" r="9" />
              <path d="M12 11v6M12 7.5v.5" />
            </svg>
            <span>
              신고 작성을 돕는 초안입니다. 위반 여부와 처분은 경찰이 판단합니다. 제출 전에 내용을 확인해 주세요.
            </span>
          </div>

          {/* Two-column layout */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '40px', alignItems: 'flex-start' }}>
            {/* Left section: Draft */}
            <section
              style={{
                flex: '999 1 540px',
                minWidth: 0,
                display: 'flex',
                flexDirection: 'column',
                gap: '20px',
              }}
            >
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <label htmlFor="title" style={{ fontSize: '17px', fontWeight: 700 }}>
                  제목
                </label>
                <textarea
                  ref={titleTextareaRef}
                  id="title"
                  rows={1}
                  maxLength={60}
                  readOnly={!isEditing}
                  value={title}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                    }
                  }}
                  onChange={(e) => {
                    if (!isEditing) return;
                    const sanitized = e.target.value.replace(/[\r\n]/g, '').slice(0, 60);
                    setTitle(sanitized);
                  }}
                  style={{
                    minHeight: '48px',
                    height: '48px',
                    width: '100%',
                    boxSizing: 'border-box',
                    padding: '11px 12px',
                    border: '1px solid #8a949e',
                    borderRadius: '6px',
                    background: '#ffffff',
                    fontFamily: 'inherit',
                    fontSize: '17px',
                    lineHeight: '24px',
                    color: '#1e2124',
                    resize: 'none',
                    overflow: 'hidden',
                  }}
                />
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <label htmlFor="body" style={{ fontSize: '17px', fontWeight: 700 }}>
                    신고 내용
                  </label>
                  <span style={{ fontSize: '13px', color: '#58616a' }}>{body.length}자</span>
                </div>

                {isEditing ? (
                  <textarea
                    id="body"
                    value={body}
                    onChange={(e) => setBody(e.target.value)}
                    rows={8}
                    style={{
                      boxSizing: 'border-box',
                      width: '100%',
                      padding: '16px',
                      border: '1px solid #8a949e',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '17px',
                      lineHeight: 1.75,
                      color: '#1e2124',
                      resize: 'vertical',
                    }}
                  />
                ) : (
                  <div
                    id="body"
                    style={{
                      padding: '16px',
                      border: '1px solid #cdd1d5',
                      borderRadius: '6px',
                      background: '#f4f5f6',
                      fontSize: '17px',
                      lineHeight: 1.75,
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '12px',
                    }}
                  >
                    {paragraphs.map((p, idx) => (
                      <p key={idx} style={{ margin: 0 }}>
                        {p}
                      </p>
                    ))}
                  </div>
                )}
              </div>

              {/* Action Buttons */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' }}>
                <button
                  type="button"
                  onClick={handleToggleEdit}
                  style={{
                    minHeight: '48px',
                    padding: '0 18px',
                    border: '1px solid #cdd1d5',
                    borderRadius: '6px',
                    background: '#ffffff',
                    color: '#33363d',
                    fontFamily: 'inherit',
                    fontSize: '17px',
                    cursor: 'pointer',
                  }}
                >
                  {isEditing ? '수정 완료' : '직접 수정'}
                </button>
                <button
                  type="button"
                  data-testid="copy-draft-button-review"
                  onClick={handleCopyDraft}
                  style={{
                    minHeight: '48px',
                    padding: '0 18px',
                    border: '1px solid #256ef4',
                    borderRadius: '6px',
                    background: '#ffffff',
                    color: '#0b50d0',
                    fontFamily: 'inherit',
                    fontSize: '15px',
                    fontWeight: 700,
                    cursor: 'pointer',
                  }}
                >
                  {isCopied ? '복사됨' : '복사'}
                </button>
                {copiedToast && (
                  <span
                    role="status"
                    data-testid="copy-toast-review"
                    style={{ fontSize: '14px', color: '#0b50d0', fontWeight: 600 }}
                  >
                    {copiedToast}
                  </span>
                )}
                <button
                  type="button"
                  onClick={handleRegenerate}
                  disabled={regenerateLeft <= 0 || isSubmitting}
                  style={{
                    minHeight: '48px',
                    padding: '0 18px',
                    border: '1px solid #cdd1d5',
                    borderRadius: '6px',
                    fontFamily: 'inherit',
                    fontSize: '17px',
                    background: '#ffffff',
                    color: '#33363d',
                    cursor: regenerateLeft <= 0 || isSubmitting ? 'not-allowed' : 'pointer',
                    opacity: regenerateLeft <= 0 ? 0.6 : 1,
                  }}
                >
                  다시 추천받기
                </button>
                <span style={{ fontSize: '13px', color: '#58616a' }}>
                  {regenerateLeft <= 0 ? '다시 추천받기는 1회 제공됩니다' : '1회 제공됩니다'}
                </span>
                <button
                  type="button"
                  onClick={handleApprove}
                  disabled={isSubmitting}
                  style={{
                    marginLeft: 'auto',
                    display: 'inline-flex',
                    alignItems: 'center',
                    minHeight: '52px',
                    padding: '0 32px',
                    borderRadius: '6px',
                    background: '#256ef4',
                    color: '#ffffff',
                    border: 0,
                    textDecoration: 'none',
                    fontSize: '17px',
                    fontWeight: 700,
                    cursor: isSubmitting ? 'not-allowed' : 'pointer',
                  }}
                >
                  확정하기
                </button>
              </div>

              {errorMessage && (
                <FieldMessage type="error">
                  {errorMessage}
                </FieldMessage>
              )}
            </section>

            {/* Right Aside: Evidence frames and Legal Basis */}
            <aside
              style={{
                flex: '1 1 300px',
                minWidth: 0,
                display: 'flex',
                flexDirection: 'column',
                gap: '24px',
              }}
            >
              {/* Evidence thumbs */}
              {displayEvidenceTimes.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <h2 style={{ margin: 0, fontSize: '17px', fontWeight: 700 }}>
                    첨부할 장면 {displayEvidenceTimes.length}장
                  </h2>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '8px' }}>
                    {displayEvidenceTimes.map((t, idx) => {
                      const label = formatSecToTimeLabel(t);
                      return (
                        <EvidenceThumb
                          key={idx}
                          baseUrl={api.getEvidenceUrl(analysisId, idx + 1)}
                          label={label}
                          index={idx}
                          previewMode={previewMode}
                        />
                      );
                    })}
                  </div>
                  <div style={{ marginTop: '6px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    <span style={{ fontSize: '13px', color: '#58616a', lineHeight: 1.4 }}>
                      장면을 바꾸려면 처음부터 다시 작성해 주세요
                    </span>
                    {!showRestartConfirm ? (
                      <button
                        type="button"
                        className="sd-touch-target-mobile"
                        data-testid="restart-analysis-button"
                        onClick={handleRestartClick}
                        style={{
                          alignSelf: 'flex-start',
                          background: '#ffffff',
                          border: '1px solid #cdd1d5',
                          borderRadius: '4px',
                          padding: '6px 12px',
                          fontSize: '13px',
                          color: '#1e2124',
                          cursor: 'pointer',
                          fontFamily: 'inherit',
                          fontWeight: 500,
                        }}
                      >
                        처음부터 다시 작성하기
                      </button>
                    ) : (
                      <div
                        data-testid="restart-confirm-box"
                        style={{
                          padding: '10px 12px',
                          background: '#f4f5f6',
                          borderRadius: '6px',
                          border: '1px solid #cdd1d5',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '8px',
                        }}
                      >
                        <span style={{ fontSize: '13px', color: '#bd2c0f', fontWeight: 600 }}>
                          지금까지 작성한 내용이 사라집니다. 계속할까요?
                        </span>
                        <div style={{ display: 'flex', gap: '8px' }}>
                          <button
                            type="button"
                            data-testid="restart-confirm-continue"
                            onClick={handleRestartConfirm}
                            disabled={isAborting}
                            style={{
                              padding: '4px 10px',
                              fontSize: '13px',
                              fontWeight: 600,
                              background: '#bd2c0f',
                              color: '#ffffff',
                              border: 0,
                              borderRadius: '4px',
                              cursor: isAborting ? 'not-allowed' : 'pointer',
                              fontFamily: 'inherit',
                            }}
                          >
                            {isAborting ? '처리 중...' : '계속'}
                          </button>
                          <button
                            type="button"
                            data-testid="restart-confirm-cancel"
                            onClick={handleRestartCancel}
                            disabled={isAborting}
                            style={{
                              padding: '4px 10px',
                              fontSize: '13px',
                              background: '#ffffff',
                              color: '#1e2124',
                              border: '1px solid #cdd1d5',
                              borderRadius: '4px',
                              cursor: isAborting ? 'not-allowed' : 'pointer',
                              fontFamily: 'inherit',
                            }}
                          >
                            취소
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Legal Basis Accordion */}
              {effectiveReportMode === 'multi' ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  <div
                    data-testid="multi-retrieval-notice"
                    style={{
                      padding: '10px 14px',
                      background: '#f4f5f6',
                      borderRadius: '6px',
                      border: '1px solid #e6e8ea',
                      fontSize: '14px',
                      color: '#464c53',
                      lineHeight: 1.5,
                    }}
                  >
                    근거 조문은 자동 검색 결과예요. 제출 전에 직접 확인해 주세요.
                  </div>
                  {legalList.length === 0 ? (
                    <div
                      style={{
                        padding: '12px 0',
                        fontSize: '15px',
                        color: '#58616a',
                      }}
                    >
                      검색된 관련 조문이 없습니다. 설명 내용을 바탕으로 초안이 작성되었습니다.
                    </div>
                  ) : (
                    legalList.map((item, idx) => {
                      const isOpen = !!openItems[idx];
                      return (
                        <div
                          key={item.chunk_id || idx}
                          style={{ borderTop: '1px solid #e6e8ea', borderBottom: '1px solid #e6e8ea' }}
                        >
                          <button
                            type="button"
                            aria-expanded={isOpen}
                            onClick={() => toggleAccordion(idx)}
                            style={{
                              width: '100%',
                              minHeight: '52px',
                              padding: 0,
                              border: 0,
                              background: 'transparent',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'space-between',
                              gap: '8px',
                              fontFamily: 'inherit',
                              color: '#1e2124',
                              textAlign: 'left',
                              cursor: 'pointer',
                            }}
                          >
                            <span style={{ fontSize: '17px', fontWeight: 700 }}>
                              관련 조항 · {item.citation || ''}
                            </span>
                            <svg
                              aria-hidden="true"
                              style={{
                                transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                                transition: 'transform 0.15s ease',
                              }}
                              width="20"
                              height="20"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="#58616a"
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            >
                              <path d="M6 9l6 6 6-6" />
                            </svg>
                          </button>

                          {isOpen && (
                            <div
                              style={{
                                padding: '12px 0 16px',
                                fontSize: '15px',
                                lineHeight: 1.6,
                                color: '#464c53',
                              }}
                            >
                              <p style={{ margin: 0 }}>{item.summary || ''}</p>
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              ) : isOther ? (
                <div
                  style={{
                    borderTop: '1px solid #e6e8ea',
                    borderBottom: '1px solid #e6e8ea',
                    padding: '16px 0',
                    fontSize: '15px',
                    color: '#58616a',
                  }}
                >
                  이 유형은 관련 조문을 붙이지 않습니다
                </div>
              ) : legalList.length === 0 ? null : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {legalList.map((item, idx) => {
                    const isOpen = !!openItems[idx];
                    return (
                      <div
                        key={item.chunk_id || idx}
                        style={{ borderTop: '1px solid #e6e8ea', borderBottom: '1px solid #e6e8ea' }}
                      >
                        <button
                          type="button"
                          aria-expanded={isOpen}
                          onClick={() => toggleAccordion(idx)}
                          style={{
                            width: '100%',
                            minHeight: '52px',
                            padding: 0,
                            border: 0,
                            background: 'transparent',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: '8px',
                            fontFamily: 'inherit',
                            color: '#1e2124',
                            textAlign: 'left',
                            cursor: 'pointer',
                          }}
                        >
                          <span style={{ fontSize: '17px', fontWeight: 700 }}>
                            관련 조항 · {item.citation || ''}
                          </span>
                          <svg
                            aria-hidden="true"
                            style={{
                              transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                              transition: 'transform 0.15s ease',
                            }}
                            width="20"
                            height="20"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="#58616a"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          >
                            <path d="M6 9l6 6 6-6" />
                          </svg>
                        </button>

                        {isOpen && (
                          <div style={{ padding: '0 0 16px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                            <p style={{ margin: 0, fontSize: '15px', lineHeight: 1.7, color: '#33363d' }}>
                              {item.summary || ''}
                            </p>
                            <span style={{ fontSize: '13px', color: '#58616a' }}>
                              출처: 국가법령정보센터 · 초안에 쓴 조항만 보여 줍니다
                            </span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </aside>
          </div>
        </div>
      </main>
    </div>
  );
};
