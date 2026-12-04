import React, { useEffect, useRef } from 'react';

export interface ModalProps {
  isOpen: boolean;
  title: string;
  description?: React.ReactNode;
  confirmText?: string;
  cancelText?: string;
  onConfirm?: () => void;
  onCancel?: () => void;
  onClose?: () => void;
  variant?: 'primary' | 'danger';
  children?: React.ReactNode;
}

export const Modal: React.FC<ModalProps> = ({
  isOpen,
  title,
  description,
  confirmText = '확인',
  cancelText,
  onConfirm,
  onCancel,
  onClose,
  variant = 'primary',
  children,
}) => {
  const modalRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const handleClose = () => {
    if (onClose) {
      onClose();
    } else if (onCancel) {
      onCancel();
    }
  };

  useEffect(() => {
    if (isOpen) {
      previousFocusRef.current = document.activeElement as HTMLElement;

      // Focus first interactive element inside modal
      const focusTimer = setTimeout(() => {
        if (modalRef.current) {
          const focusable = modalRef.current.querySelectorAll<HTMLElement>(
            'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
          );
          if (focusable.length > 0) {
            focusable[0].focus();
          }
        }
      }, 0);

      const handleKeyDown = (e: KeyboardEvent) => {
        if (e.key === 'Escape') {
          handleClose();
          return;
        }

        if (e.key === 'Tab' && modalRef.current) {
          const focusable = modalRef.current.querySelectorAll<HTMLElement>(
            'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
          );
          if (focusable.length === 0) return;

          const first = focusable[0];
          const last = focusable[focusable.length - 1];

          if (e.shiftKey) {
            if (document.activeElement === first) {
              e.preventDefault();
              last.focus();
            }
          } else {
            if (document.activeElement === last) {
              e.preventDefault();
              first.focus();
            }
          }
        }
      };

      document.addEventListener('keydown', handleKeyDown);

      return () => {
        clearTimeout(focusTimer);
        document.removeEventListener('keydown', handleKeyDown);
        if (previousFocusRef.current) {
          previousFocusRef.current.focus();
        }
      };
    }
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{
        background: 'rgba(19, 20, 22, 0.5)',
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          handleClose();
        }
      }}
    >
      <div
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="modal-title"
        style={{
          width: '100%',
          maxWidth: '440px',
          boxSizing: 'border-box',
          padding: '28px 24px 24px',
          background: '#ffffff',
          borderRadius: '8px',
          boxShadow: '0 4px 12px rgba(0, 0, 0, 0.12)',
          display: 'flex',
          flexDirection: 'column',
          gap: '16px',
        }}
      >
        <h2
          id="modal-title"
          style={{
            margin: 0,
            fontSize: '19px',
            fontWeight: 700,
            color: '#1e2124',
          }}
        >
          {title}
        </h2>
        {description && (
          <p
            style={{
              margin: 0,
              fontSize: '17px',
              lineHeight: 1.6,
              color: '#464c53',
            }}
          >
            {description}
          </p>
        )}
        {children}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {confirmText && (
            <button
              onClick={onConfirm}
              style={{
                minHeight: '52px',
                border: 0,
                borderRadius: '6px',
                background: variant === 'danger' ? '#bd2c0f' : '#256ef4',
                color: '#ffffff',
                fontFamily: 'inherit',
                fontSize: '17px',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              {confirmText}
            </button>
          )}
          {cancelText && (
            <button
              onClick={handleClose}
              style={{
                minHeight: '48px',
                border: '1px solid #cdd1d5',
                borderRadius: '6px',
                background: '#ffffff',
                color: '#33363d',
                fontFamily: 'inherit',
                fontSize: '17px',
                cursor: 'pointer',
              }}
            >
              {cancelText}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
