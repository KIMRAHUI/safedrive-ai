import React, { useState, useRef, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Header } from '../components/common/Header';
import { Footer } from '../components/common/Footer';
import { UploadCloudIcon } from '../components/common/Icons';
import { validateVideoFile } from '../lib/videoValidation';
import { useUpload } from '../context/UploadContext';
import { useAuth } from '../context/AuthContext';

export interface UploadPageProps {
  previewMode?: boolean;
  nickname?: string;
  remainingCount?: number;
}

export const UploadPage: React.FC<UploadPageProps> = ({
  previewMode = false,
  nickname,
  remainingCount,
}) => {
  const navigate = useNavigate();
  const { user, logout, refreshUser } = useAuth();
  const { setSelectedFile } = useUpload();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const [isValidating, setIsValidating] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [agreed, setAgreed] = useState(false);

  useEffect(() => {
    if (!previewMode) {
      refreshUser();
    }
  }, [previewMode]);

  const effectiveRemaining =
    remainingCount !== undefined
      ? remainingCount
      : typeof user?.daily_remaining === 'number'
        ? user.daily_remaining
        : null;
  const isQuotaExhausted = effectiveRemaining !== null && effectiveRemaining <= 0;

  const displayNickname = nickname || user?.nickname || '사용자';

  const handleFile = async (selected: File) => {
    setErrorMessage('');
    setIsValidating(true);

    const result = await validateVideoFile(selected);
    setIsValidating(false);

    if (!result.valid) {
      setFile(null);
      setVideoDuration(null);
      setErrorMessage(result.error || '유효하지 않은 영상 파일입니다.');
      return;
    }

    setFile(selected);
    setVideoDuration(result.duration || null);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      handleFile(files[0]);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleNext = () => {
    if (previewMode) {
      navigate('/analyses/preview');
      return;
    }

    if (!file || !agreed || isQuotaExhausted) return;

    setSelectedFile(file, videoDuration);
    navigate('/analyses/new');
  };

  const handleLogout = async () => {
    await logout();
    navigate('/');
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
      <Header
        variant="app"
        nickname={displayNickname}
        onLogout={handleLogout}
        activeTab="upload"
      />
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
          className="sd-card"
          style={{
            width: '100%',
            maxWidth: '1120px',
            margin: '0 auto',
            padding: '32px',
            boxSizing: 'border-box',
            display: 'flex',
            flexWrap: 'wrap',
            gap: '40px',
            alignItems: 'center',
            background: '#ffffff',
            borderRadius: '12px',
          }}
        >
          <section
            style={{
              flex: '1 1 480px',
              minWidth: 0,
              display: 'flex',
              flexDirection: 'column',
              gap: '24px',
            }}
          >
            <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>영상 올리기</h1>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <label style={{ fontSize: '17px', fontWeight: 700 }}>영상 파일</label>
              <input
                ref={fileInputRef}
                type="file"
                accept="video/mp4,video/quicktime,.mp4,.mov"
                onChange={handleInputChange}
                style={{ display: 'none' }}
              />
              <button
                type="button"
                className="sd-dropzone"
                onClick={() => fileInputRef.current?.click()}
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                style={{
                  minHeight: '220px',
                  border: '1.5px dashed #b6bec6',
                  borderRadius: '10px',
                  background: '#f8f9fa',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '10px',
                  fontFamily: 'inherit',
                  color: '#33363d',
                  cursor: 'pointer',
                  width: '100%',
                  boxSizing: 'border-box',
                  padding: '16px',
                }}
              >
                <UploadCloudIcon size={36} stroke="#58616a" />
                <span style={{ fontSize: '17px', fontWeight: 500 }}>
                  {file
                    ? `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)}MB)`
                    : isValidating
                    ? '영상을 검증하고 있습니다...'
                    : '영상을 끌어다 놓거나 눌러서 선택'}
                </span>
                <span style={{ fontSize: '15px', color: '#58616a' }}>
                  {file && videoDuration
                    ? `${videoDuration.toFixed(1)}초 재생 시간 확인됨`
                    : 'mp4, mov · 3~15초 · 100MB 이하'}
                </span>
              </button>
              {errorMessage && (
                <p style={{ margin: '4px 0 0', fontSize: '15px', color: '#bd2c0f' }}>
                  {errorMessage}
                </p>
              )}
            </div>
            <label
              style={{
                display: 'flex',
                gap: '8px',
                alignItems: 'center',
                fontSize: '13.5px',
                lineHeight: 1.5,
                wordBreak: 'keep-all',
                color: '#33363d',
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={agreed}
                onChange={(e) => setAgreed(e.target.checked)}
                style={{
                  width: '18px',
                  height: '18px',
                  margin: 0,
                  accentColor: '#256ef4',
                  flex: 'none',
                }}
              />
              <span>
                영상에 다른 사람의 정보(차량번호 등)가 담길 수 있으며, 신고서 작성 목적으로만 분석하는 데 동의합니다.
              </span>
            </label>
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '16px',
                alignItems: 'center',
              }}
            >
              {previewMode ? (
                <a
                  href="#next"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    minHeight: '52px',
                    minWidth: '160px',
                    padding: '0 24px',
                    borderRadius: '6px',
                    background: '#256ef4',
                    color: '#ffffff',
                    textDecoration: 'none',
                    fontSize: '17px',
                    fontWeight: 700,
                    boxSizing: 'content-box',
                  }}
                >
                  다음
                </a>
              ) : (
                <button
                  type="button"
                  onClick={handleNext}
                  disabled={!file || !agreed || isValidating || isQuotaExhausted}
                  className="sd-btn-primary"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    minHeight: '52px',
                    minWidth: '160px',
                    padding: '0 24px',
                    border: 0,
                    borderRadius: '6px',
                    background: '#256ef4',
                    color: '#ffffff',
                    textDecoration: 'none',
                    fontSize: '17px',
                    fontWeight: 700,
                    cursor: !file || !agreed || isValidating || isQuotaExhausted ? 'not-allowed' : 'pointer',
                    opacity: !file || !agreed || isValidating || isQuotaExhausted ? 0.6 : 1,
                    fontFamily: 'inherit',
                    boxSizing: 'content-box',
                  }}
                >
                  다음
                </button>
              )}
              <span data-testid="remaining-analysis-info" style={{ fontSize: '15px', color: isQuotaExhausted ? '#bd2c0f' : '#58616a', fontWeight: isQuotaExhausted ? 600 : 400 }}>
                {effectiveRemaining === null ? (
                  '오늘 남은 분석 횟수를 확인할 수 없습니다 · 매일 오전 9시에 초기화'
                ) : isQuotaExhausted ? (
                  '오늘 남은 분석 0회 · 오늘 분석 횟수를 모두 사용했습니다. 매일 오전 9시에 초기화됩니다.'
                ) : (
                  <>
                    오늘 남은 분석 <strong style={{ color: '#1e2124' }}>{effectiveRemaining}회</strong> · 매일 오전 9시에 초기화
                  </>
                )}
              </span>
            </div>
          </section>
          <aside
            style={{
              flex: '0 1 390px',
              width: '100%',
              minWidth: 0,
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
              padding: '24px',
              background: '#f4f5f6',
              borderRadius: '8px',
              boxSizing: 'border-box',
            }}
          >
            <h2 style={{ margin: 0, fontSize: '17px', fontWeight: 700 }}>올리기 전에 확인하세요</h2>
            <ul
              style={{
                margin: 0,
                paddingLeft: '18px',
                listStyleType: 'disc',
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                fontSize: '14px',
                lineHeight: 1.65,
                wordBreak: 'keep-all',
                color: '#33363d',
              }}
            >
              <li>위반 장면 앞뒤 3~15초 영상만 올려 주세요.</li>
              <li>사진 전용은 장면 생성 후 원본을 바로 지웁니다.</li>
              <li>내려받을 파일은 확정 후 30분 뒤 삭제됩니다.</li>
              <li>초안은 참고용이며 위반 여부는 경찰이 판단합니다.</li>
            </ul>
          </aside>
        </div>
      </main>
      <Footer background="#f4f5f6" />
    </div>
  );
};
