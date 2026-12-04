import React from 'react';

export interface TextInputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  error?: boolean;
}

export const TextInput = React.forwardRef<HTMLInputElement, TextInputProps>(
  ({ error = false, className = '', ...props }, ref) => {
    return (
      <input
        ref={ref}
        className={`h-[48px] w-full min-w-0 box-border px-3 rounded-[6px] border text-[17px] text-[#1e2124] font-pretendard placeholder:text-[#8a949e] outline-none transition-colors ${
          error
            ? 'border-[#bd2c0f] focus:border-[#bd2c0f]'
            : 'border-[#8a949e] focus:border-[#256ef4]'
        } ${className}`}
        {...props}
      />
    );
  }
);

TextInput.displayName = 'TextInput';
