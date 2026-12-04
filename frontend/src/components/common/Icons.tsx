import React from 'react';

interface IconProps extends React.SVGProps<SVGSVGElement> {
  size?: number;
  className?: string;
}

export const LogoIcon: React.FC<IconProps> = ({ size = 28, className, ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 28 28"
    className={className}
    {...props}
  >
    <rect x="1" y="1" width="26" height="26" rx="6" fill="#052561" />
    <path d="M9 21l3.2-14M19 21l-3.2-14" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" />
    <path d="M14 19v-2M14 14v-2M14 9V8" stroke="#ffc95c" strokeWidth="2" strokeLinecap="round" />
  </svg>
);

export const KakaoIcon: React.FC<IconProps> = ({ size = 18, className, ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="#191919"
    className={className}
    {...props}
  >
    <path d="M12 3C6.5 3 2 6.6 2 11c0 2.8 1.9 5.3 4.7 6.7l-1 3.6c-.1.3.3.6.6.4l4.2-2.8c.5.1 1 .1 1.5.1 5.5 0 10-3.6 10-8s-4.5-8-10-8z" />
  </svg>
);

export const NaverIcon: React.FC<IconProps> = ({ size = 16, className, ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="#ffffff"
    className={className}
    {...props}
  >
    <path d="M16.3 12.8 7.4 0H0v24h7.7V11.2L16.6 24H24V0h-7.7z" />
  </svg>
);

export const CheckIcon: React.FC<IconProps> = ({ size = 16, className, stroke = '#267337', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="2.4"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M5 12l5 5 9-10" />
  </svg>
);

export const UploadCloudIcon: React.FC<IconProps> = ({ size = 36, className, stroke = '#58616a', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.6"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
  </svg>
);

export const Step01Icon: React.FC<IconProps> = ({ size = 22, className, stroke = '#0b50d0', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
  </svg>
);

export const Step02Icon: React.FC<IconProps> = ({ size = 22, className, stroke = '#0b50d0', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M4 5h16v10H9l-5 4z" />
    <path d="M8 9h8M8 12h5" />
  </svg>
);

export const Step03Icon: React.FC<IconProps> = ({ size = 22, className, stroke = '#0b50d0', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <rect x="3" y="5" width="7" height="6" rx="1" />
    <rect x="14" y="5" width="7" height="6" rx="1" />
    <rect x="3" y="14" width="7" height="6" rx="1" />
    <path d="M15 17l2 2 4-4" />
  </svg>
);

export const Step04Icon: React.FC<IconProps> = ({ size = 22, className, stroke = '#0b50d0', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M6 3h9l4 4v14H6z" />
    <path d="M14 3v5h5M9 12h7M9 16h5" />
  </svg>
);

export const ShieldValueIcon: React.FC<IconProps> = ({ size = 24, className, stroke = '#33363d', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M12 3l8 3v6c0 4.5-3.4 8.2-8 9-4.6-.8-8-4.5-8-9V6z" />
  </svg>
);

export const ScalesValueIcon: React.FC<IconProps> = ({ size = 24, className, stroke = '#33363d', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M12 4v16M5 8h14M7 8l-3 6a3 3 0 0 0 6 0zM17 8l-3 6a3 3 0 0 0 6 0zM8 20h8" />
  </svg>
);

export const ClockValueIcon: React.FC<IconProps> = ({ size = 24, className, stroke = '#33363d', ...props }) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke={stroke}
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <circle cx="12" cy="12" r="9" />
    <path d="M12 7v5l3 2" />
  </svg>
);

export const StarIcon: React.FC<IconProps & { fill?: string }> = ({
  size = 26,
  className,
  stroke = '#8a949e',
  fill = 'none',
  ...props
}) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill={fill}
    stroke={stroke}
    strokeWidth="1.6"
    strokeLinejoin="round"
    className={className}
    {...props}
  >
    <path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z" />
  </svg>
);
