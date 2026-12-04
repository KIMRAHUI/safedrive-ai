import React from 'react';
import { CheckIcon } from './Icons';

export type FieldMessageType = 'default' | 'error' | 'success';

export interface FieldMessageProps {
  type?: FieldMessageType;
  children: React.ReactNode;
  className?: string;
}

export const FieldMessage: React.FC<FieldMessageProps> = ({
  type = 'default',
  children,
  className = '',
}) => {
  if (type === 'success') {
    return (
      <p className={`m-0 flex items-center gap-1.5 text-[15px] text-[#267337] ${className}`}>
        <CheckIcon size={16} stroke="#267337" />
        <span>{children}</span>
      </p>
    );
  }

  if (type === 'error') {
    return (
      <p className={`m-0 text-[15px] text-[#bd2c0f] ${className}`}>
        {children}
      </p>
    );
  }

  return (
    <p className={`m-0 text-[15px] text-[#58616a] ${className}`}>
      {children}
    </p>
  );
};
