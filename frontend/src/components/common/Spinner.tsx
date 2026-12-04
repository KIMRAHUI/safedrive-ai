import React from 'react';

export interface SpinnerProps {
  size?: 16 | 24;
  color?: string;
  className?: string;
}

export const Spinner: React.FC<SpinnerProps> = ({
  size = 24,
  color = '#256ef4',
  className = '',
}) => {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke={color}
      strokeWidth="2.2"
      strokeLinecap="round"
      className={`animate-spin motion-reduce:animate-none ${className}`}
      style={{ animationDuration: '0.9s' }}
    >
      <path d="M12 3a9 9 0 1 0 9 9" />
    </svg>
  );
};
