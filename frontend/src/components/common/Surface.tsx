import React from 'react';

export interface SurfaceProps extends React.HTMLAttributes<HTMLDivElement> {
  children: React.ReactNode;
}

export const Surface = React.forwardRef<HTMLDivElement, SurfaceProps>(
  ({ children, className = '', style, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={`bg-white rounded-[12px] shadow-surface ${className}`}
        style={style}
        {...props}
      >
        {children}
      </div>
    );
  }
);

Surface.displayName = 'Surface';
