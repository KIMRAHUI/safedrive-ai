import React from 'react';
import { Link } from 'react-router-dom';
import { Header } from '../components/common/Header';
import { Footer } from '../components/common/Footer';
import { useOptionalAuth } from '../context/AuthContext';
import { User } from '../lib/api';
import {
  Step01Icon,
  Step02Icon,
  Step03Icon,
  Step04Icon,
  ShieldValueIcon,
  ScalesValueIcon,
  ClockValueIcon,
} from '../components/common/Icons';

export interface LandingPageProps {
  user?: User | null;
}

export const LandingPage: React.FC<LandingPageProps> = ({ user: propUser }) => {
  const auth = useOptionalAuth();
  const user = propUser !== undefined ? propUser : auth?.user ?? null;
  const isUserLoggedIn = Boolean(user);

  return (
    <div
      style={{
        minHeight: '1120px',
        background: '#f4f5f6',
        color: '#1e2124',
        fontFamily: "'Pretendard GOV', sans-serif",
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <style>{`
        @keyframes landingRec { 0%, 100% { opacity: 1 } 50% { opacity: .25 } }
        @keyframes landingCap1 { 0%, 28% { opacity: 1 } 32%, 100% { opacity: 0 } }
        @keyframes landingCap2 { 0%, 32% { opacity: 0 } 36%, 62% { opacity: 1 } 66%, 100% { opacity: 0 } }
        @keyframes landingCap3 { 0%, 68% { opacity: 0 } 72%, 96% { opacity: 1 } 100% { opacity: 0 } }
        @keyframes landingDoc { 0%, 66% { transform: translateY(380px) } 72%, 94% { transform: translateY(0) } 100% { transform: translateY(380px) } }
        @keyframes landingLine { 0%, 72% { transform: scaleX(0) } 80%, 100% { transform: scaleX(1) } }
        @keyframes landingSeg { 0%, 38% { background: #cdd1d5 } 42%, 100% { background: #256ef4 } }
        .landing-rec { animation: landingRec 1.6s ease-in-out infinite; }
        .landing-cap1 { animation: landingCap1 10.3s linear infinite; }
        .landing-cap2 { animation: landingCap2 10.3s linear infinite; }
        .landing-cap3 { animation: landingCap3 10.3s linear infinite; }
        .landing-doc { animation: landingDoc 10.3s cubic-bezier(.2,.7,.2,1) infinite; }
        .landing-line { transform-box: fill-box; transform-origin: left center; animation: landingLine 10.3s ease-out infinite; }
        .landing-seg { animation: landingSeg 10.3s linear infinite; }
        @media (prefers-reduced-motion: reduce) {
          .landing-rec, .landing-cap1, .landing-cap2, .landing-cap3, .landing-doc, .landing-line, .landing-seg { animation: none; }
          .landing-cap2, .landing-cap3 { opacity: 0; }
          .landing-doc { transform: translateY(380px); }
        }
      `}</style>

      <Header
        variant={isUserLoggedIn ? 'app' : 'landing'}
        nickname={user?.nickname ?? undefined}
        onLogout={auth?.logout}
      />

      <main
        style={{
          flex: 1,
          width: '100%',
          maxWidth: '1120px',
          margin: '0 auto',
          padding: '48px 24px 48px',
          boxSizing: 'border-box',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          gap: '56px',
        }}
      >
        <section
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '48px',
            alignItems: 'center',
          }}
        >
          <div
            style={{
              flex: '1 1 460px',
              minWidth: 0,
              display: 'flex',
              flexDirection: 'column',
              gap: '20px',
            }}
          >
            <span
              style={{
                alignSelf: 'flex-start',
                padding: '5px 12px',
                background: '#eef4ff',
                border: '1px solid #d5e4fd',
                borderRadius: '9999px',
                fontSize: '13px',
                fontWeight: 600,
                color: '#0b50d0',
              }}
            >
              블랙박스 영상 신고 도우미
            </span>
            <h1
              style={{
                margin: 0,
                fontSize: 'clamp(26px, 3vw, 36px)',
                lineHeight: 1.3,
                fontWeight: 700,
                letterSpacing: '-0.02em',
              }}
            >
              영상만 올리면 신고서 초안까지
            </h1>
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '12px',
                alignItems: 'center',
                paddingTop: '4px',
              }}
            >
              <Link
                to={isUserLoggedIn ? '/' : '/login'}
                className="sd-btn-primary"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  minHeight: '56px',
                  padding: '0 32px',
                  borderRadius: '8px',
                  background: '#256ef4',
                  color: '#ffffff',
                  textDecoration: 'none',
                  fontSize: '17px',
                  fontWeight: 700,
                  boxShadow: '0 2px 6px rgba(11, 80, 208, 0.25)',
                }}
              >
                신고 초안 작성하기
              </Link>
            </div>
          </div>

          <div
            id="landing-video-container"
            style={{
              position: 'relative',
              flex: '1 1 460px',
              minWidth: 0,
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            <div
              style={{
                padding: '10px',
                background: '#ffffff',
                borderRadius: '12px',
                boxShadow: '0 1px 2px rgba(0, 0, 0, 0.05), 0 12px 32px rgba(0, 0, 0, 0.08)',
              }}
            >
              <div
                style={{
                  position: 'relative',
                  width: '100%',
                  aspectRatio: '16/9',
                  borderRadius: '6px',
                  overflow: 'hidden',
                  background: '#33363d',
                }}
              >
                <video
                  autoPlay
                  muted
                  loop
                  playsInline
                  preload="metadata"
                  poster="/media/landing-drive-poster.jpg"
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'cover',
                    display: 'block',
                  }}
                >
                  <source src="/media/landing-drive.mp4" type="video/mp4" />
                </video>

                <svg
                  role="img"
                  aria-label="서비스 소개 영상: 블랙박스 주행 화면에서 앞차가 중앙선을 넘으면 이어서 신고서 초안이 만들어지는 장면"
                  viewBox="0 0 640 360"
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    display: 'block',
                    pointerEvents: 'none',
                  }}
                >
                  <g className="landing-doc">
                    <rect x="380" y="60" width="236" height="276" rx="8" fill="#ffffff" />
                    <text
                      x="400"
                      y="92"
                      fontSize="15"
                      fontWeight="700"
                      fill="#1e2124"
                      fontFamily="'Pretendard GOV', sans-serif"
                    >
                      신고서 초안
                    </text>
                    <circle cx="592" cy="87" r="10" fill="#228738" />
                    <path
                      d="M587 87l3.5 3.5 6.5-7"
                      stroke="#ffffff"
                      strokeWidth="2.4"
                      fill="none"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <text
                      x="400"
                      y="118"
                      fontSize="11"
                      fill="#58616a"
                      fontFamily="'Pretendard GOV', sans-serif"
                    >
                      중앙선 침범 의심 신고
                    </text>
                    <rect className="landing-line" x="400" y="134" width="196" height="8" rx="2" fill="#cdd1d5" />
                    <rect className="landing-line" x="400" y="150" width="180" height="8" rx="2" fill="#cdd1d5" />
                    <rect className="landing-line" x="400" y="166" width="150" height="8" rx="2" fill="#cdd1d5" />
                    <rect className="landing-line" x="400" y="190" width="196" height="8" rx="2" fill="#cdd1d5" />
                    <rect className="landing-line" x="400" y="206" width="120" height="8" rx="2" fill="#cdd1d5" />
                    <rect x="400" y="232" width="196" height="40" rx="4" fill="#ecf2fe" />
                    <text
                      x="410"
                      y="256"
                      fontSize="11"
                      fill="#083891"
                      fontFamily="'Pretendard GOV', sans-serif"
                    >
                      도로교통법 제13조 제3항
                    </text>
                    <rect x="400" y="286" width="96" height="32" rx="4" fill="#256ef4" />
                    <text
                      x="448"
                      y="306"
                      textAnchor="middle"
                      fontSize="12"
                      fontWeight="700"
                      fill="#ffffff"
                      fontFamily="'Pretendard GOV', sans-serif"
                    >
                      초안 복사
                    </text>
                  </g>
                  <rect x="0" y="296" width="640" height="64" fill="#131416" opacity="0.72" />
                  <text
                    className="landing-cap1"
                    x="320"
                    y="335"
                    textAnchor="middle"
                    fontSize="20"
                    fontWeight="700"
                    fill="#ffffff"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    블랙박스 영상을 올리면
                  </text>
                  <text
                    className="landing-cap2"
                    x="320"
                    y="335"
                    textAnchor="middle"
                    fontSize="20"
                    fontWeight="700"
                    fill="#ffffff"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    위반 장면을 찾아 드리고
                  </text>
                  <text
                    className="landing-cap3"
                    x="320"
                    y="335"
                    textAnchor="middle"
                    fontSize="20"
                    fontWeight="700"
                    fill="#ffffff"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    신고서 초안까지 정리합니다
                  </text>
                  <rect x="0" y="0" width="640" height="68" fill="#131416" opacity="0.72" />
                  <circle className="landing-rec" cx="24" cy="24" r="6" fill="#f05f42" />
                  <text
                    x="38"
                    y="29"
                    fontSize="14"
                    fontWeight="700"
                    fill="#ffffff"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    REC
                  </text>
                  <text
                    x="616"
                    y="29"
                    textAnchor="end"
                    fontSize="14"
                    fill="#e6e8ea"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    2026.10.12 15:20:05
                  </text>
                  <text
                    x="24"
                    y="54"
                    fontSize="13"
                    fill="#e6e8ea"
                    fontFamily="'Pretendard GOV', sans-serif"
                  >
                    48 km/h · FRONT
                  </text>
                </svg>
              </div>
            </div>
            <span
              style={{
                position: 'absolute',
                right: 0,
                top: '100%',
                marginTop: '8px',
                fontSize: '13px',
                color: '#6d7882',
                textAlign: 'right',
              }}
            >
              화면 예시입니다. 실제 서비스는 영상을 저장하지 않습니다.
            </span>
          </div>
        </section>

        <section style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <h2 style={{ margin: 0, fontSize: '20px', fontWeight: 700, letterSpacing: '-0.015em' }}>
            이렇게 진행됩니다
          </h2>
          <ol
            style={{
              margin: 0,
              padding: 0,
              listStyle: 'none',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: '16px',
            }}
          >
            <li
              className="sd-step-card"
              style={{
                padding: '22px',
                background: '#ffffff',
                borderRadius: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span
                  style={{
                    width: '44px',
                    height: '44px',
                    borderRadius: '10px',
                    background: '#ecf2fe',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <Step01Icon size={22} />
                </span>
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#8a949e', fontVariantNumeric: 'tabular-nums' }}>01</span>
              </div>
              <strong style={{ fontSize: '17px' }}>영상 올리기</strong>
              <span style={{ fontSize: '14px', lineHeight: 1.6, color: '#58616a' }}>
                위반 장면 앞뒤 3~15초
              </span>
            </li>

            <li
              className="sd-step-card"
              style={{
                padding: '22px',
                background: '#ffffff',
                borderRadius: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span
                  style={{
                    width: '44px',
                    height: '44px',
                    borderRadius: '10px',
                    background: '#ecf2fe',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <Step02Icon size={22} />
                </span>
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#8a949e', fontVariantNumeric: 'tabular-nums' }}>02</span>
              </div>
              <strong style={{ fontSize: '17px' }}>질문에 답하기</strong>
              <span style={{ fontSize: '14px', lineHeight: 1.6, color: '#58616a' }}>
                유형, 일시, 장소 등 5가지. 그동안 영상을 확인합니다
              </span>
            </li>

            <li
              className="sd-step-card"
              style={{
                padding: '22px',
                background: '#ffffff',
                borderRadius: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span
                  style={{
                    width: '44px',
                    height: '44px',
                    borderRadius: '10px',
                    background: '#ecf2fe',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <Step03Icon size={22} />
                </span>
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#8a949e', fontVariantNumeric: 'tabular-nums' }}>03</span>
              </div>
              <strong style={{ fontSize: '17px' }}>장면 고르기</strong>
              <span style={{ fontSize: '14px', lineHeight: 1.6, color: '#58616a' }}>
                AI가 찾은 장면을 확인하거나 직접 고릅니다
              </span>
            </li>

            <li
              className="sd-step-card"
              style={{
                padding: '22px',
                background: '#ffffff',
                borderRadius: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span
                  style={{
                    width: '44px',
                    height: '44px',
                    borderRadius: '10px',
                    background: '#ecf2fe',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <Step04Icon size={22} />
                </span>
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#8a949e', fontVariantNumeric: 'tabular-nums' }}>04</span>
              </div>
              <strong style={{ fontSize: '17px' }}>초안 확인 후 제출</strong>
              <span style={{ fontSize: '14px', lineHeight: 1.6, color: '#58616a' }}>
                복사해서 안전신문고에 붙여 넣습니다
              </span>
            </li>
          </ol>
        </section>

        <section
          className="sd-card"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '32px',
            padding: '28px 32px',
            background: '#ffffff',
            borderRadius: '12px',
          }}
        >
          <div style={{ flex: '1 1 240px', display: 'flex', gap: '14px', alignItems: 'flex-start' }}>
            <ShieldValueIcon size={24} stroke="#33363d" style={{ flex: 'none' }} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <strong style={{ fontSize: '17px' }}>영상은 보관하지 않습니다</strong>
              <span style={{ fontSize: '15px', lineHeight: 1.6, color: '#58616a' }}>
                분석이 끝나면 원본을 바로 지웁니다
              </span>
            </div>
          </div>
          <div style={{ flex: '1 1 240px', display: 'flex', gap: '14px', alignItems: 'flex-start' }}>
            <ScalesValueIcon size={24} stroke="#33363d" style={{ flex: 'none' }} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <strong style={{ fontSize: '17px' }}>법적 판단을 하지 않습니다</strong>
              <span style={{ fontSize: '15px', lineHeight: 1.6, color: '#58616a' }}>
                위반 여부와 처분은 경찰이 판단합니다
              </span>
            </div>
          </div>
          <div style={{ flex: '1 1 240px', display: 'flex', gap: '14px', alignItems: 'flex-start' }}>
            <ClockValueIcon size={24} stroke="#33363d" style={{ flex: 'none' }} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <strong style={{ fontSize: '17px' }}>하루 10회 무료</strong>
              <span style={{ fontSize: '15px', lineHeight: 1.6, color: '#58616a' }}>
                매일 오전 9시에 다시 채워집니다
              </span>
            </div>
          </div>
        </section>
      </main>

      <Footer background="#ffffff" />
    </div>
  );
};
