import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { Header } from '../common/Header';
import { Modal } from '../common/Modal';
import { api } from '../../lib/api';
import { copyTextWithFallback } from '../../lib/clipboard';

export interface DoneStepProps {
  analysisId?: string;
  evidenceCount?: number;
  evidenceMode?: 'photos4' | 'video_photos3';
  evidenceExpiresAt?: string | null;
  evidenceVideoAvailable?: boolean;
  reportMode?: 'single' | 'multi';
  title?: string;
  body?: string;
  previewMode?: boolean;
  nickname?: string;
}

export const DoneStep: React.FC<DoneStepProps> = ({
  analysisId = 'preview',
  evidenceCount,
  evidenceMode = 'photos4',
  evidenceExpiresAt,
  evidenceVideoAvailable,
  reportMode = 'single',
  title = '',
  body = '',
  previewMode = false,
  nickname = '사용자',
}) => {
  const displayEvidenceCount = previewMode ? (evidenceCount ?? 2) : (evidenceCount ?? 0);
  const [downloaded, setDownloaded] = useState<boolean>(false);
  const [isCopied, setIsCopied] = useState<boolean>(false);
  const [copiedToast, setCopiedToast] = useState<string>('');
  const [isModalOpen, setIsModalOpen] = useState<boolean>(false);

  const [isExpired, setIsExpired] = useState<boolean>(() => {
    if (!evidenceExpiresAt) return false;
    return new Date(evidenceExpiresAt).getTime() <= Date.now();
  });

  const [timeLeft, setTimeLeft] = useState<number | null>(() => {
    if (!evidenceExpiresAt) return null;
    const diff = Math.floor((new Date(evidenceExpiresAt).getTime() - Date.now()) / 1000);
    return diff > 0 ? diff : 0;
  });

  useEffect(() => {
    if (!evidenceExpiresAt) return;
    const updateCountdown = () => {
      const diff = Math.floor((new Date(evidenceExpiresAt).getTime() - Date.now()) / 1000);
      if (diff <= 0) {
        setTimeLeft(0);
        setIsExpired(true);
      } else {
        setTimeLeft(diff);
      }
    };
    updateCountdown();
    const interval = setInterval(updateCountdown, 1000);
    return () => clearInterval(interval);
  }, [evidenceExpiresAt]);

  const formatCountdown = (seconds: number | null): string => {
    if (seconds === null) return '';
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const handleZipDownload = async () => {
    setDownloaded(true);
    if (previewMode) {
      return;
    }
    if (!analysisId) return;

    try {
      const url = api.getEvidenceZipUrl(analysisId);
      const res = await fetch(url, {
        method: 'GET',
        credentials: 'include',
      });

      if (res.status === 410) {
        setIsExpired(true);
        return;
      }

      if (!res.ok) {
        return;
      }

      const blob = await res.blob();
      const blobUrl = window.URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = `증거자료_${analysisId}.zip`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(blobUrl);
    } catch {
      // network/fetch error handling
    }
  };

  const handleDownload = () => {
    setDownloaded(true);
    if (!previewMode && analysisId) {
      // Trigger download for each evidence image
      for (let i = 1; i <= displayEvidenceCount; i++) {
        const link = document.createElement('a');
        link.href = api.getEvidenceUrl(analysisId, i);
        link.download = `증거${i}.jpg`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      }
    }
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

  const handleGoToSafetyReport = () => {
    if (!downloaded && !isExpired) {
      setIsModalOpen(true);
      return;
    }
    window.open('https://www.safetyreport.go.kr', '_blank');
  };

  const handleConfirmModal = () => {
    setIsModalOpen(false);
    window.open('https://www.safetyreport.go.kr', '_blank');
  };

  const handleModalDownload = () => {
    handleZipDownload();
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
        position: 'relative',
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
            maxWidth: '760px',
            margin: '0 auto',
            padding: '32px',
            boxSizing: 'border-box',
            display: 'flex',
            flexDirection: 'column',
            gap: '28px',
            background: '#ffffff',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
          }}
        >
          {/* Title Area */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>초안을 확정했습니다</h1>
            <p style={{ margin: 0, fontSize: '17px', lineHeight: 1.6, color: '#464c53' }}>
              아래 순서대로 안전신문고에서 신고를 마무리해 주세요.
            </p>
          </div>

          {reportMode === 'multi' && (
            <div
              data-testid="multi-retrieval-notice-done"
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
          )}

          {/* 3 Step Ordered List */}
          <ol style={{ margin: 0, padding: 0, listStyle: 'none', display: 'flex', flexDirection: 'column' }}>
            <li
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '12px 16px',
                alignItems: 'center',
                padding: '20px 0',
                borderTop: '1px solid #e6e8ea',
              }}
            >
              <span
                style={{
                  flex: 'none',
                  width: '28px',
                  height: '28px',
                  borderRadius: '50%',
                  background: '#ecf2fe',
                  color: '#0b50d0',
                  fontWeight: 700,
                  fontSize: '15px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                1
              </span>
              <div style={{ flex: '1 1 260px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                <strong style={{ fontSize: '17px' }}>신고 자료 내려받기</strong>
                <span data-testid="evidence-mode-display" style={{ fontSize: '15px', color: '#464c53' }}>
                  받을 자료:{' '}
                  <strong>
                    {evidenceMode === 'video_photos3'
                      ? evidenceVideoAvailable === false
                        ? `사진 ${displayEvidenceCount}장`
                        : `영상 1개 + 사진 ${displayEvidenceCount}장`
                      : `사진 ${displayEvidenceCount}장`}
                  </strong>
                </span>
                {evidenceMode === 'video_photos3' && evidenceVideoAvailable === false && (
                  <span
                    data-testid="video-unavailable-notice"
                    style={{ fontSize: '13px', color: '#bd2c0f', fontWeight: 600, lineHeight: 1.4 }}
                  >
                    영상 보관 시간이 지나 영상은 받을 수 없어요. 사진과 신고서만 받을 수 있어요.
                  </span>
                )}
                {!isExpired ? (
                  <>
                    {timeLeft !== null && (
                      <span data-testid="countdown-timer" style={{ fontSize: '14px', color: '#0b50d0', fontWeight: 600 }}>
                        남은 보관 시간: {formatCountdown(timeLeft)}
                      </span>
                    )}
                    <span style={{ fontSize: '13px', color: '#58616a' }}>
                      {evidenceMode === 'video_photos3'
                        ? '확정 후 30분이 지나면 영상과 사진이 모두 삭제돼요. 그 전에 받아 주세요.'
                        : '장면 사진은 확정 후 30분 동안만 내려받을 수 있고, 그 뒤 서버에서 삭제됩니다.'}
                    </span>
                  </>
                ) : (
                  <span
                    data-testid="expired-notice"
                    style={{ fontSize: '14px', color: '#d9383a', fontWeight: 700, marginTop: '2px' }}
                  >
                    보관 기간이 지났어요
                  </span>
                )}
              </div>
              {!isExpired && (
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button
                    type="button"
                    data-testid="download-zip-button"
                    onClick={handleZipDownload}
                    style={{
                      minHeight: '48px',
                      padding: '0 20px',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '15px',
                      fontWeight: 700,
                      border: 0,
                      background: '#256ef4',
                      color: '#ffffff',
                      cursor: 'pointer',
                    }}
                  >
                    한 번에 받기(ZIP)
                  </button>
                  <button
                    type="button"
                    data-testid="download-individual-button"
                    onClick={handleDownload}
                    style={{
                      minHeight: '48px',
                      padding: '0 20px',
                      borderRadius: '6px',
                      fontFamily: 'inherit',
                      fontSize: '15px',
                      fontWeight: 700,
                      border: '1px solid #256ef4',
                      background: '#ffffff',
                      color: '#0b50d0',
                      cursor: 'pointer',
                    }}
                  >
                    내려받기 ({displayEvidenceCount}장)
                  </button>
                </div>
              )}
            </li>

            <li
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '12px 16px',
                alignItems: 'center',
                padding: '20px 0',
                borderTop: '1px solid #e6e8ea',
              }}
            >
              <span
                style={{
                  flex: 'none',
                  width: '28px',
                  height: '28px',
                  borderRadius: '50%',
                  background: '#ecf2fe',
                  color: '#0b50d0',
                  fontWeight: 700,
                  fontSize: '15px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                2
              </span>
              <div style={{ flex: '1 1 260px', display: 'flex', flexDirection: 'column', gap: '2px' }}>
                <strong style={{ fontSize: '17px' }}>초안 복사하기</strong>
                <span style={{ fontSize: '15px', color: '#58616a' }}>
                  제목과 신고 내용을 한 번에 복사합니다
                </span>
                {copiedToast && (
                  <span
                    role="status"
                    data-testid="copy-toast-done"
                    style={{ fontSize: '13px', color: '#0b50d0', fontWeight: 600, marginTop: '2px' }}
                  >
                    {copiedToast}
                  </span>
                )}
              </div>
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                <button
                  type="button"
                  data-testid="copy-draft-button-done"
                  onClick={handleCopyDraft}
                  style={{
                    minHeight: '48px',
                    padding: '0 20px',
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
              </div>
            </li>

            <li
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '12px 16px',
                alignItems: 'center',
                padding: '20px 0',
                borderTop: '1px solid #e6e8ea',
                borderBottom: '1px solid #e6e8ea',
              }}
            >
              <span
                style={{
                  flex: 'none',
                  width: '28px',
                  height: '28px',
                  borderRadius: '50%',
                  background: '#ecf2fe',
                  color: '#0b50d0',
                  fontWeight: 700,
                  fontSize: '15px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                3
              </span>
              <div style={{ flex: '1 1 260px', display: 'flex', flexDirection: 'column', gap: '2px' }}>
                <strong style={{ fontSize: '17px' }}>안전신문고에 붙여 넣기</strong>
                <span style={{ fontSize: '15px', color: '#58616a' }}>
                  안전신문고 신고 화면에 제목, 내용, 사진을 넣고 제출합니다
                </span>
              </div>
              <button
                type="button"
                onClick={handleGoToSafetyReport}
                style={{
                  minHeight: '48px',
                  padding: '0 20px',
                  border: 0,
                  borderRadius: '6px',
                  background: '#256ef4',
                  color: '#ffffff',
                  fontFamily: 'inherit',
                  fontSize: '15px',
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                안전신문고로 이동
              </button>
            </li>
          </ol>

          {/* Link to reports history */}
          {previewMode ? (
            <a
              href="Web-History.html"
              style={{
                alignSelf: 'flex-end',
                display: 'inline-flex',
                alignItems: 'center',
                minHeight: '44px',
                fontSize: '15px',
              }}
            >
              신고 이력에서 다시 보기
            </a>
          ) : (
            <Link
              to="/reports"
              style={{
                alignSelf: 'flex-end',
                display: 'inline-flex',
                alignItems: 'center',
                minHeight: '44px',
                fontSize: '15px',
              }}
            >
              신고 이력에서 다시 보기
            </Link>
          )}
        </div>
      </main>

      <Modal
        isOpen={isModalOpen}
        title={evidenceMode === 'video_photos3' ? '증거 자료를 내려받으셨나요?' : '증거 사진을 내려받으셨나요?'}
        description={
          evidenceMode === 'video_photos3'
            ? '확정 후 30분이 지나면 영상과 사진이 모두 삭제돼요. 그 전에 받아 주세요.'
            : '장면 사진은 확정 후 30분 동안만 내려받을 수 있고, 그 뒤 서버에서 삭제됩니다.'
        }
        confirmText="안전신문고로 이동"
        cancelText={evidenceMode === 'video_photos3' ? '자료 내려받기' : '증거 사진 내려받기'}
        onConfirm={handleConfirmModal}
        onCancel={handleModalDownload}
        onClose={() => setIsModalOpen(false)}
      />
    </div>
  );
};
