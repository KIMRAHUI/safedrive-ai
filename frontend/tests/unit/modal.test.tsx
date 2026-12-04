/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { Modal } from '../../src/components/common/Modal';

afterEach(() => {
  cleanup();
});

describe('Modal component', () => {
  it('renders modal with title and description when isOpen is true', () => {
    render(
      <Modal
        isOpen={true}
        title="안내"
        description="이것은 안내 메시지입니다."
        confirmText="확인"
      />
    );

    expect(screen.getByRole('dialog')).toBeDefined();
    expect(screen.getByText('안내')).toBeDefined();
    expect(screen.getByText('이것은 안내 메시지입니다.')).toBeDefined();
    expect(screen.getByRole('button', { name: '확인' })).toBeDefined();
  });

  it('does not render when isOpen is false', () => {
    render(
      <Modal
        isOpen={false}
        title="안내"
        description="숨겨진 메시지"
      />
    );

    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('closes and calls onClose when Escape key is pressed', () => {
    const handleClose = vi.fn();
    render(
      <Modal
        isOpen={true}
        title="창 닫기 테스트"
        onClose={handleClose}
      />
    );

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(handleClose).toHaveBeenCalledTimes(1);
  });

  it('restores focus to previous element when modal closes', async () => {
    // Create an external button that had focus before opening modal
    const button = document.createElement('button');
    button.textContent = '열기 버튼';
    document.body.appendChild(button);
    button.focus();
    expect(document.activeElement).toBe(button);

    const { rerender } = render(
      <Modal
        isOpen={true}
        title="포커스 복귀 테스트"
        confirmText="확인"
      />
    );

    // Modal is opened
    expect(screen.getByRole('dialog')).toBeDefined();

    // Now close the modal
    rerender(
      <Modal
        isOpen={false}
        title="포커스 복귀 테스트"
        confirmText="확인"
      />
    );

    // Verify focus is restored to the external button
    expect(document.activeElement).toBe(button);
    document.body.removeChild(button);
  });
});
