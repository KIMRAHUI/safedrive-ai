import React, { useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { Header } from '../components/common/Header';
import { CheckIcon } from '../components/common/Icons';
import { api } from '../lib/api';
import { useAuth } from '../context/AuthContext';

export interface NicknamePageProps {
  previewMode?: boolean;
  initialValue?: string;
  initialValid?: boolean;
}

export function validateNicknameFormat(value: string): boolean {
  // 2~16 characters: Korean, English, numbers, underscore
  const regex = /^[a-zA-Z0-9가-힣_]{2,16}$/;
  return regex.test(value);
}

export const NicknamePage: React.FC<NicknamePageProps> = ({
  previewMode = false,
  initialValue = '',
  initialValid = false,
}) => {
  const navigate = useNavigate();
  const { setUser } = useAuth();

  const [nickname, setNickname] = useState(initialValue);
  const [status, setStatus] = useState<'idle' | 'checking' | 'valid' | 'invalid'>(
    initialValid ? 'valid' : 'idle'
  );
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const debounceTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const validateFormat = (value: string): boolean => {
    return validateNicknameFormat(value);
  };

  const checkAvailability = async (value: string) => {
    if (!validateFormat(value)) {
      setStatus('invalid');
      setErrorMessage('2~16자, 한글·영문·숫자·밑줄(_)만 사용할 수 있습니다.');
      return;
    }

    if (previewMode) {
      setStatus('valid');
      setErrorMessage('');
      return;
    }

    try {
      setStatus('checking');
      const res = await api.checkNickname(value);
      if (res.available) {
        setStatus('valid');
        setErrorMessage('');
      } else {
        setStatus('invalid');
        setErrorMessage(res.reason || '이미 사용 중인 닉네임입니다.');
      }
    } catch (err: any) {
      setStatus('invalid');
      setErrorMessage(err.message || '중복 확인 중 오류가 발생했습니다.');
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setNickname(val);
    setStatus('idle');
    setErrorMessage('');

    if (debounceTimer.current) {
      clearTimeout(debounceTimer.current);
    }

    if (!val) {
      return;
    }

    debounceTimer.current = setTimeout(() => {
      checkAvailability(val);
    }, 300);
  };

  const handleManualCheck = (e: React.MouseEvent) => {
    e.preventDefault();
    if (debounceTimer.current) {
      clearTimeout(debounceTimer.current);
    }
    checkAvailability(nickname);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (previewMode) {
      navigate('/');
      return;
    }

    if (status !== 'valid') {
      if (!validateFormat(nickname)) {
        setStatus('invalid');
        setErrorMessage('2~16자, 한글·영문·숫자·밑줄(_)만 사용할 수 있습니다.');
      } else {
        await checkAvailability(nickname);
      }
      return;
    }

    try {
      setIsSubmitting(true);
      const updatedUser = await api.setNickname(nickname);
      setUser(updatedUser);
      navigate('/');
    } catch (err: any) {
      setStatus('invalid');
      setErrorMessage(err.message || '닉네임 등록 중 오류가 발생했습니다.');
    } finally {
      setIsSubmitting(false);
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
      <Header variant="nickname" />
      <main
        style={{
          flex: 1,
          padding: '48px 16px',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
        }}
      >
        <div
          style={{
            width: '100%',
            maxWidth: '440px',
            boxSizing: 'border-box',
            padding: '40px 32px',
            background: '#ffffff',
            borderRadius: '12px',
            boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.06)',
            display: 'flex',
            flexDirection: 'column',
            gap: '24px',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>닉네임 정하기</h1>
            <p style={{ margin: 0, fontSize: '17px', lineHeight: 1.6, color: '#464c53' }}>
              서비스 안에서 부를 이름입니다. 나중에 바꿀 수 있습니다.
            </p>
          </div>
          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <label htmlFor="nick" style={{ fontSize: '17px', fontWeight: 700 }}>
                닉네임
              </label>
              <div style={{ display: 'flex', gap: '8px' }}>
                <input
                  id="nick"
                  value={nickname}
                  onChange={handleInputChange}
                  placeholder="닉네임 입력"
                  style={{
                    flex: 1,
                    minWidth: 0,
                    height: '48px',
                    boxSizing: 'border-box',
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
                  onClick={handleManualCheck}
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
                    cursor: 'pointer',
                    whiteSpace: 'nowrap',
                  }}
                >
                  중복 확인
                </button>
              </div>
              <p style={{ margin: 0, fontSize: '15px', color: '#58616a' }}>
                2~16자, 한글·영문·숫자·밑줄(_)
              </p>
              {status === 'valid' && (
                <p
                  style={{
                    margin: 0,
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    fontSize: '15px',
                    color: '#267337',
                  }}
                >
                  <CheckIcon size={16} stroke="#267337" />
                  사용할 수 있는 닉네임입니다
                </p>
              )}
              {status === 'invalid' && (
                <p style={{ margin: 0, fontSize: '15px', color: '#bd2c0f' }}>
                  {errorMessage}
                </p>
              )}
            </div>
            <button
              type="submit"
              disabled={isSubmitting || (status !== 'valid' && !previewMode)}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                minHeight: '52px',
                border: 0,
                borderRadius: '6px',
                background: '#256ef4',
                color: '#ffffff',
                textDecoration: 'none',
                fontSize: '17px',
                fontWeight: 700,
                cursor: status === 'valid' || previewMode ? 'pointer' : 'not-allowed',
                opacity: status === 'valid' || previewMode ? 1 : 0.6,
                width: '100%',
                fontFamily: 'inherit',
              }}
            >
              시작하기
            </button>
          </form>
        </div>
      </main>
    </div>
  );
};
