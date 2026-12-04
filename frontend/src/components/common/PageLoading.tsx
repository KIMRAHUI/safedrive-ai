import React from 'react';
import { Spinner } from './Spinner';

export interface PageLoadingProps {
  message?: string;
  className?: string;
}

export const PageLoading: React.FC<PageLoadingProps> = ({
  message = '불러오는 중입니다',
  className = '',
}) => {
  return (
    <div
      className={`flex-1 flex flex-col items-center justify-center gap-3 py-16 px-4 ${className}`}
      role="status"
      aria-live="polite"
    >
      <Spinner size={24} color="#256ef4" />
      <span className="text-[15px] text-gray-60 font-normal">{message}</span>
    </div>
  );
};
