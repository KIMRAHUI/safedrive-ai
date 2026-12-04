import React from 'react';

export interface FooterProps {
  background?: string;
  className?: string;
}

export const Footer: React.FC<FooterProps> = ({ background, className = '' }) => {
  return (
    <footer
      style={{
        borderTop: '1px solid #e6e8ea',
        background: background,
      }}
      className={className}
    >
      <div
        style={{
          maxWidth: '1120px',
          margin: '0 auto',
          padding: '20px 24px',
          fontSize: '13px',
          lineHeight: '1.6',
          color: '#58616a',
          boxSizing: 'content-box',
        }}
      >
        SafeDrive AI는 민간 서비스이며 안전신문고와 관계가 없습니다. 신고는 안전신문고에서 직접 제출합니다.
      </div>
    </footer>
  );
};
