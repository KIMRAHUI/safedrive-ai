import React, { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Header } from '../components/common/Header';
import { Modal } from '../components/common/Modal';
import { api, ReportItemDto } from '../lib/api';
import { scoreHangulMatch } from '../lib/hangulSearch';

const VIOLATION_NAMES: Record<string, string> = {
  lane_change: '진로변경 위반',
  center_line: '중앙선 침범',
  turn_signal: '방향지시등 미점등',
  night_lights: '야간 등화 미점등',
  highway_lane: '고속도로 지정차로 위반',
  other: '그 밖의 위반',
};

export function formatKoreanDate(dateStr?: string | null): string {
  if (!dateStr) return '';
  // If it's already in the display format like "2026. 10. 12. 오후 3:20", return as is
  if (dateStr.includes('오전') || dateStr.includes('오후')) {
    return dateStr;
  }
  try {
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return dateStr;
    const formatter = new Intl.DateTimeFormat('en-US', {
      timeZone: 'Asia/Seoul',
      year: 'numeric',
      month: 'numeric',
      day: 'numeric',
      hour: 'numeric',
      minute: 'numeric',
      hour12: false,
    });
    const parts = formatter.formatToParts(d);
    const getPart = (type: string) => parts.find((p) => p.type === type)?.value || '';
    const year = getPart('year');
    const month = parseInt(getPart('month'), 10);
    const day = parseInt(getPart('day'), 10);
    let hour = parseInt(getPart('hour'), 10);
    const minute = getPart('minute').padStart(2, '0');

    if (hour === 24) hour = 0;
    const ampm = hour < 12 ? '오전' : '오후';
    let hour12 = hour % 12;
    if (hour12 === 0) hour12 = 12;

    return `${year}. ${month}. ${day}. ${ampm} ${hour12}:${minute}`;
  } catch {
    return dateStr;
  }
}


export interface HistoryPageProps {
  previewMode?: boolean;
  initialReports?: ReportItemDto[];
  initialTotal?: number;
  nickname?: string;
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  previewMode = false,
  initialReports,
  initialTotal,
  nickname: propNickname,
}) => {
  const navigate = useNavigate();
  const [nickname, setNickname] = useState<string>(propNickname || '안전운전123');
  const [reports, setReports] = useState<ReportItemDto[]>(initialReports || []);
  const [total, setTotal] = useState<number>(initialTotal !== undefined ? initialTotal : initialReports ? initialReports.length : 0);
  const [page, setPage] = useState<number>(1);
  const [isLoading, setIsLoading] = useState<boolean>(!previewMode && !initialReports);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedCategory, setSelectedCategory] = useState<string>('all');
  const [sortOrder, setSortOrder] = useState<'latest' | 'oldest'>('latest');

  // Detail Modal State
  const [detailItem, setDetailItem] = useState<ReportItemDto | null>(null);
  const [copiedTitle, setCopiedTitle] = useState<boolean>(false);
  const [copiedBody, setCopiedBody] = useState<boolean>(false);

  // Delete Modal State

  const [deleteTarget, setDeleteTarget] = useState<ReportItemDto | null>(null);
  const [isDeleting, setIsDeleting] = useState<boolean>(false);

  const loadData = async () => {
    if (previewMode || initialReports) return;
    setIsLoading(true);
    try {
      const meRes = await api.getMe();
      if (meRes?.nickname) {
        setNickname(meRes.nickname);
      }
      const data = await api.getReports(1, 100);
      setReports(data.items || []);
      setTotal(data.total || 0);
    } catch (err: any) {
      if (err?.status === 401) {
        navigate('/login');
      }
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (!previewMode && !initialReports) {
      loadData();
    }
  }, [previewMode, initialReports]);

  useEffect(() => {
    setPage(1);
  }, [searchQuery, selectedCategory, sortOrder]);

  const handleOpenDetail = (item: ReportItemDto) => {
    setDetailItem(item);
    setCopiedTitle(false);
    setCopiedBody(false);
  };

  const handleCloseDetail = () => {
    setDetailItem(null);
  };

  const handleCopy = async (type: 'title' | 'body', text: string) => {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const textarea = document.createElement('textarea');
        textarea.value = text;
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
      }
      if (type === 'title') {
        setCopiedTitle(true);
        setTimeout(() => setCopiedTitle(false), 2000);
      } else {
        setCopiedBody(true);
        setTimeout(() => setCopiedBody(false), 2000);
      }
    } catch {
      // ignore
    }
  };


  const handleConfirmDelete = async () => {
    if (!deleteTarget || isDeleting) return;
    setIsDeleting(true);
    try {
      if (!previewMode) {
        await api.deleteReport(deleteTarget.id);
      }
      setReports((prev) => prev.filter((r) => r.id !== deleteTarget.id));
      setTotal((prev) => Math.max(0, prev - 1));
      setDeleteTarget(null);
    } catch {
      // ignore
    } finally {
      setIsDeleting(false);
    }
  };

  const categoryChips = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of reports) {
      const key = item.violation_type || 'other';
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    return Array.from(counts.entries()).map(([code, count]) => ({
      code,
      label: VIOLATION_NAMES[code] || code,
      count,
    }));
  }, [reports]);

  const filteredReports = useMemo(() => {
    const getTimeMs = (item: ReportItemDto) => {
      const raw = item.occurred_at || item.created_at;
      const ms = raw ? new Date(raw).getTime() : 0;
      return Number.isNaN(ms) ? 0 : ms;
    };

    const q = searchQuery.trim();
    const scored = reports
      .filter((item) => selectedCategory === 'all' || item.violation_type === selectedCategory)
      .map((item) => {
        if (!q) return { item, score: 1 };
        const violationName = VIOLATION_NAMES[item.violation_type] || item.violation_type || '';
        const locationText =
          item.address_road || item.address_jibun || item.place_name || '';
        const score = Math.max(
          scoreHangulMatch(locationText, q) * 1.2,
          scoreHangulMatch(violationName, q) * 1.1,
          scoreHangulMatch(item.title || '', q),
          scoreHangulMatch(item.body || '', q) * 0.9
        );
        return { item, score };
      })
      .filter((entry) => entry.score > 0);

    scored.sort((a, b) => {
      if (q && Math.abs(b.score - a.score) > 0.001) {
        return b.score - a.score;
      }
      const diff = getTimeMs(b.item) - getTimeMs(a.item);
      return sortOrder === 'latest' ? diff : -diff;
    });

    return scored.map((entry) => entry.item);
  }, [reports, selectedCategory, searchQuery, sortOrder]);

  const pageSize = 5;
  const totalPages = Math.ceil(filteredReports.length / pageSize);
  const currentPage = totalPages > 0 ? Math.min(page, totalPages) : 1;
  const pagedReports = useMemo(() => {
    const start = (currentPage - 1) * pageSize;
    return filteredReports.slice(start, start + pageSize);
  }, [filteredReports, currentPage]);

  useEffect(() => {
    if (totalPages > 0 && page > totalPages) {
      setPage(totalPages);
    }
  }, [page, totalPages]);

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
      <Header
        variant="app"
        activeTab="history"
        nickname={nickname}
        onLogout={async () => {
          try {
            await api.logout();
          } catch {
            // ignore
          }
          navigate('/');
        }}
      />

      <main
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'flex-start',
          padding: '32px 16px',
          boxSizing: 'border-box',
        }}
      >
        <div
          data-testid="history-card"
          className="sd-card"
          style={{
            width: '100%',
            maxWidth: '960px',
            minHeight: '860px',
            margin: '0 auto',
            padding: '28px 32px',
            boxSizing: 'border-box',
            display: 'flex',
            flexDirection: 'column',
            gap: '20px',
            background: '#ffffff',
            borderRadius: '12px',
          }}
        >
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              gap: '8px',
            }}
          >
            <h1 style={{ margin: 0, fontSize: '24px', fontWeight: 700 }}>신고 이력</h1>
            <span style={{ fontSize: '15px', color: '#58616a' }}>
              {searchQuery.trim() || selectedCategory !== 'all'
                ? `검색 결과 ${filteredReports.length}건 / 총 ${total}건`
                : `총 ${total}건 · 본인만 볼 수 있습니다`}
            </span>
          </div>

          {!isLoading && reports.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', alignItems: 'center' }}>
                <div style={{ position: 'relative', flex: '1 1 260px', minWidth: 0 }}>
                  <input
                    type="search"
                    data-testid="history-search-input"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="장소, 유형, 내용 검색 (초성 ㄱ~ㅎ 가능)"
                    aria-label="신고 이력 검색"
                    style={{
                      width: '100%',
                      minHeight: '44px',
                      padding: '0 14px',
                      border: '1px solid #cdd1d5',
                      borderRadius: '6px',
                      fontSize: '15px',
                      fontFamily: 'inherit',
                      color: '#1e2124',
                      boxSizing: 'border-box',
                    }}
                  />
                </div>
                <select
                  data-testid="history-sort-select"
                  value={sortOrder}
                  onChange={(e) => setSortOrder(e.target.value as 'latest' | 'oldest')}
                  aria-label="정렬 순서"
                  style={{
                    minHeight: '44px',
                    padding: '0 12px',
                    border: '1px solid #cdd1d5',
                    borderRadius: '6px',
                    background: '#ffffff',
                    fontSize: '15px',
                    fontFamily: 'inherit',
                    color: '#1e2124',
                    cursor: 'pointer',
                  }}
                >
                  <option value="latest">최신순</option>
                  <option value="oldest">오래된순</option>
                </select>
              </div>

              {categoryChips.length > 0 && (
                <div
                  data-testid="history-hashtag-filters"
                  style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}
                >
                  <button
                    type="button"
                    data-testid="hashtag-chip-all"
                    className="sd-chip"
                    onClick={() => setSelectedCategory('all')}
                    style={{
                      minHeight: '36px',
                      padding: '0 12px',
                      borderRadius: '9999px',
                      border: selectedCategory === 'all' ? '1px solid #256ef4' : '1px solid #cdd1d5',
                      background: selectedCategory === 'all' ? '#ecf2fe' : '#ffffff',
                      color: selectedCategory === 'all' ? '#0b50d0' : '#464c53',
                      fontSize: '14px',
                      fontWeight: selectedCategory === 'all' ? 700 : 500,
                      fontFamily: 'inherit',
                      cursor: 'pointer',
                    }}
                  >
                    전체 ({reports.length})
                  </button>
                  {categoryChips.map((chip) => {
                    const active = selectedCategory === chip.code;
                    return (
                      <button
                        key={chip.code}
                        type="button"
                        data-testid={`hashtag-chip-${chip.code}`}
                        className="sd-chip"
                        onClick={() => setSelectedCategory(chip.code)}
                        style={{
                          minHeight: '36px',
                          padding: '0 12px',
                          borderRadius: '9999px',
                          border: active ? '1px solid #256ef4' : '1px solid #cdd1d5',
                          background: active ? '#ecf2fe' : '#ffffff',
                          color: active ? '#0b50d0' : '#464c53',
                          fontSize: '14px',
                          fontWeight: active ? 700 : 500,
                          fontFamily: 'inherit',
                          cursor: 'pointer',
                        }}
                      >
                        {chip.label} ({chip.count})
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          <div
            data-testid="history-list-container"
            style={{ flex: 1, display: 'flex', flexDirection: 'column' }}
          >
          {!isLoading && reports.length === 0 ? (
            <div
              style={{
                flex: 1,
                padding: '48px 16px',
                textAlign: 'center',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '16px',
                borderTop: '1px solid #cdd1d5',
              }}
            >
              <p style={{ margin: 0, fontSize: '17px', color: '#58616a' }}>
                아직 만든 신고서가 없어요
              </p>
              <Link
                to="/"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  minHeight: '44px',
                  padding: '0 20px',
                  borderRadius: '6px',
                  background: '#0b50d0',
                  color: '#ffffff',
                  fontSize: '15px',
                  fontWeight: 700,
                  textDecoration: 'none',
                }}
              >
                신고서 만들기
              </Link>
            </div>
          ) : !isLoading && filteredReports.length === 0 ? (
            <div
              data-testid="history-empty-filtered"
              style={{
                flex: 1,
                padding: '40px 16px',
                textAlign: 'center',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '12px',
                borderTop: '1px solid #cdd1d5',
              }}
            >
              <p style={{ margin: 0, fontSize: '16px', color: '#58616a' }}>
                검색 조건에 맞는 신고서가 없어요
              </p>
              <button
                type="button"
                onClick={() => {
                  setSearchQuery('');
                  setSelectedCategory('all');
                }}
                style={{
                  minHeight: '40px',
                  padding: '0 16px',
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
                필터 초기화
              </button>
            </div>
          ) : (
            <ul style={{ margin: 0, padding: 0, listStyle: 'none', borderTop: '1px solid #cdd1d5' }}>
              {pagedReports.map((item) => {
                const violationName = VIOLATION_NAMES[item.violation_type] || item.violation_type;
                const dateText = formatKoreanDate(item.occurred_at || item.created_at);
                const locationText =
                  item.address_road || item.address_jibun || item.place_name || '장소 확인 필요';

                return (
                  <li
                    key={item.id}
                    style={{
                      padding: '16px 0',
                      minHeight: '132px',
                      boxSizing: 'border-box',
                      borderBottom: '1px solid #e6e8ea',
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: '12px 24px',
                      alignItems: 'center',
                    }}
                  >
                    <div
                      style={{
                        flex: '999 1 420px',
                        minWidth: 0,
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '6px',
                      }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          flexWrap: 'wrap',
                          gap: '8px 12px',
                          alignItems: 'center',
                        }}
                      >
                        <span
                          style={{
                            padding: '2px 8px',
                            border: '1px solid #b1cefb',
                            background: '#ecf2fe',
                            color: '#083891',
                            fontSize: '13px',
                            fontWeight: 700,
                            borderRadius: '4px',
                          }}
                        >
                          {violationName}
                        </span>
                        <span style={{ fontSize: '15px', color: '#464c53' }}>{dateText}</span>
                      </div>
                      <strong style={{ fontSize: '17px' }}>{locationText}</strong>
                      <p
                        style={{
                          margin: 0,
                          fontSize: '15px',
                          lineHeight: 1.6,
                          minHeight: '48px',
                          color: '#58616a',
                          overflow: 'hidden',
                          display: '-webkit-box',
                          WebkitLineClamp: 2,
                          WebkitBoxOrient: 'vertical',
                        }}
                      >
                        {item.body}
                      </p>
                    </div>
                    <div
                      style={{
                        flex: '1 1 180px',
                        display: 'flex',
                        gap: '8px',
                        justifyContent: 'flex-end',
                      }}
                    >
                      <button
                        type="button"
                        className="sd-btn-secondary"
                        onClick={() => handleOpenDetail(item)}
                        style={{
                          minHeight: '44px',
                          padding: '0 16px',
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
                        초안 보기
                      </button>
                      <button
                        type="button"
                        className="sd-btn-secondary"
                        onClick={() => setDeleteTarget(item)}
                        style={{
                          minHeight: '44px',
                          padding: '0 14px',
                          border: '1px solid #cdd1d5',
                          borderRadius: '6px',
                          background: '#ffffff',
                          color: '#464c53',
                          fontFamily: 'inherit',
                          fontSize: '15px',
                          cursor: 'pointer',
                        }}
                      >
                        삭제
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
          </div>

          {totalPages > 1 && (
            <div
              data-testid="history-pagination"
              style={{
                display: 'flex',
                justifyContent: 'center',
                alignItems: 'center',
                gap: '8px',
                marginTop: 'auto',
                paddingTop: '12px',
              }}
            >
              <button
                type="button"
                disabled={currentPage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                style={{
                  minHeight: '36px',
                  padding: '0 12px',
                  border: '1px solid #cdd1d5',
                  borderRadius: '4px',
                  background: '#ffffff',
                  color: currentPage <= 1 ? '#a0a6ad' : '#1e2124',
                  cursor: currentPage <= 1 ? 'not-allowed' : 'pointer',
                }}
              >
                이전
              </button>
              {Array.from({ length: totalPages }, (_, i) => i + 1).map((p) => (
                <button
                  key={p}
                  type="button"
                  aria-current={p === currentPage ? 'page' : undefined}
                  onClick={() => setPage(p)}
                  style={{
                    minHeight: '36px',
                    minWidth: '36px',
                    border: p === currentPage ? '1px solid #0b50d0' : '1px solid #cdd1d5',
                    borderRadius: '4px',
                    background: p === currentPage ? '#0b50d0' : '#ffffff',
                    color: p === currentPage ? '#ffffff' : '#1e2124',
                    fontWeight: p === currentPage ? 700 : 400,
                    cursor: 'pointer',
                  }}
                >
                  {p}
                </button>
              ))}
              <button
                type="button"
                disabled={currentPage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                style={{
                  minHeight: '36px',
                  padding: '0 12px',
                  border: '1px solid #cdd1d5',
                  borderRadius: '4px',
                  background: '#ffffff',
                  color: currentPage >= totalPages ? '#a0a6ad' : '#1e2124',
                  cursor: currentPage >= totalPages ? 'not-allowed' : 'pointer',
                }}
              >
                다음
              </button>
            </div>
          )}
        </div>
      </main>

      {/* Detail Modal */}
      {detailItem && (
        <Modal
          isOpen={true}
          title="신고서 상세"
          confirmText="닫기"
          onConfirm={handleCloseDetail}
          onClose={handleCloseDetail}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: '6px',
                }}
              >
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#464c53' }}>제목</span>
                <button
                  type="button"
                  onClick={() => handleCopy('title', detailItem.title)}
                  style={{
                    padding: '2px 8px',
                    fontSize: '12px',
                    border: '1px solid #256ef4',
                    borderRadius: '4px',
                    background: '#ffffff',
                    color: '#0b50d0',
                    cursor: 'pointer',
                  }}
                >
                  {copiedTitle ? '복사됨!' : '제목 복사'}
                </button>
              </div>
              <div
                style={{
                  padding: '12px',
                  background: '#f8f9fa',
                  border: '1px solid #e6e8ea',
                  borderRadius: '6px',
                  fontSize: '15px',
                  fontWeight: 600,
                  color: '#1e2124',
                }}
              >
                {detailItem.title}
              </div>
            </div>

            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: '6px',
                }}
              >
                <span style={{ fontSize: '13px', fontWeight: 700, color: '#464c53' }}>본문</span>
                <button
                  type="button"
                  onClick={() => handleCopy('body', detailItem.body)}
                  style={{
                    padding: '2px 8px',
                    fontSize: '12px',
                    border: '1px solid #256ef4',
                    borderRadius: '4px',
                    background: '#ffffff',
                    color: '#0b50d0',
                    cursor: 'pointer',
                  }}
                >
                  {copiedBody ? '복사됨!' : '본문 복사'}
                </button>
              </div>
              <div
                style={{
                  padding: '14px',
                  background: '#f8f9fa',
                  border: '1px solid #e6e8ea',
                  borderRadius: '6px',
                  fontSize: '14px',
                  lineHeight: 1.6,
                  color: '#1e2124',
                  whiteSpace: 'pre-wrap',
                  maxHeight: '260px',
                  overflowY: 'auto',
                }}
              >
                {detailItem.body}
              </div>
            </div>

            {detailItem.legal_basis && detailItem.legal_basis.length > 0 && (
              <div>
                <span
                  style={{
                    display: 'block',
                    fontSize: '13px',
                    fontWeight: 700,
                    color: '#464c53',
                    marginBottom: '6px',
                  }}
                >
                  관련 법령
                </span>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {detailItem.legal_basis.map((lb, idx) => (
                    <div
                      key={idx}
                      style={{
                        padding: '10px 12px',
                        background: '#f0f4fa',
                        border: '1px solid #d0ddf5',
                        borderRadius: '6px',
                        fontSize: '13px',
                        lineHeight: 1.5,
                      }}
                    >
                      <strong style={{ color: '#0b50d0' }}>{lb.citation}</strong>
                      <p style={{ margin: '4px 0 0 0', color: '#464c53' }}>{lb.summary}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </Modal>
      )}


      {/* Delete Confirmation Modal */}
      {deleteTarget && (
        <Modal
          isOpen={true}
          variant="danger"
          title="신고서 삭제"
          description="신고서를 삭제하시겠습니까? 삭제된 신고서는 복구할 수 없습니다."
          confirmText={isDeleting ? '삭제 중...' : '삭제'}
          cancelText="취소"
          onConfirm={handleConfirmDelete}
          onCancel={() => setDeleteTarget(null)}
          onClose={() => setDeleteTarget(null)}
        />
      )}
    </div>
  );
};

export default HistoryPage;
