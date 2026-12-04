import React from 'react';
import { Spinner } from './Spinner';

export type ButtonVariant = 'primary' | 'secondary' | 'kakao' | 'naver' | 'danger';

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  loading?: boolean;
  size?: 'md' | 'lg';
  fullWidth?: boolean;
  children: React.ReactNode;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      variant = 'primary',
      loading = false,
      size = 'lg',
      fullWidth = false,
      disabled,
      className = '',
      children,
      ...props
    },
    ref
  ) => {
    const baseStyle =
      'inline-flex items-center justify-center gap-2 rounded-[6px] font-pretendard transition-colors select-none text-center cursor-pointer';

    const sizeStyle =
      size === 'lg'
        ? 'min-h-[52px] px-6 text-[17px]'
        : 'min-h-[48px] px-4 text-[15px]';

    const variantStyles: Record<ButtonVariant, string> = {
      primary:
        'bg-[#256ef4] hover:bg-[#0b50d0] text-white font-bold border-0 disabled:bg-[#8a949e]',
      secondary:
        'bg-white hover:bg-[#f4f5f6] text-[#33363d] font-normal border border-[#cdd1d5] disabled:border-[#e6e8ea] disabled:text-[#8a949e]',
      kakao:
        'bg-[#fee500] hover:bg-[#ebd400] text-[#191919] font-medium border-0 disabled:bg-[#f4f5f6] disabled:text-[#8a949e]',
      naver:
        'bg-[#03c75a] hover:bg-[#02b350] text-white font-medium border-0 disabled:bg-[#f4f5f6] disabled:text-[#8a949e]',
      danger:
        'bg-[#bd2c0f] hover:bg-[#96230c] text-white font-bold border-0 disabled:bg-[#8a949e]',
    };

    const widthStyle = fullWidth ? 'w-full' : '';
    const disabledStyle = disabled || loading ? 'opacity-60 cursor-not-allowed pointer-events-none' : '';

    const spinnerColor =
      variant === 'kakao' ? '#191919' : variant === 'secondary' ? '#0b50d0' : '#ffffff';

    return (
      <button
        ref={ref}
        disabled={disabled || loading}
        className={`${baseStyle} ${sizeStyle} ${variantStyles[variant]} ${widthStyle} ${disabledStyle} ${className}`}
        {...props}
      >
        {loading && <Spinner size={16} color={spinnerColor} />}
        {children}
      </button>
    );
  }
);

Button.displayName = 'Button';
