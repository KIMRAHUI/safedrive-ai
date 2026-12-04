/**
 * @vitest-environment jsdom
 */
import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { Button } from '../../src/components/common/Button';

afterEach(() => {
  cleanup();
});

describe('Button component', () => {
  it('renders children correctly', () => {
    render(<Button>확인</Button>);
    expect(screen.getByRole('button', { name: '확인' })).toBeDefined();
  });

  it('handles loading state: becomes disabled and does not trigger onClick', () => {
    const handleClick = vi.fn();
    render(
      <Button loading onClick={handleClick}>
        제출하기
      </Button>
    );

    const button = screen.getByRole('button') as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(button.hasAttribute('disabled')).toBe(true);

    fireEvent.click(button);
    expect(handleClick).not.toHaveBeenCalled();
  });

  it('maintains size styles when loading is true', () => {
    const { rerender } = render(
      <Button size="lg" loading={false}>
        다음
      </Button>
    );
    const normalButton = screen.getByRole('button');
    expect(normalButton.className).toContain('min-h-[52px]');
    expect(normalButton.className).toContain('px-6');
    expect(normalButton.className).toContain('text-[17px]');

    rerender(
      <Button size="lg" loading={true}>
        다음
      </Button>
    );
    const loadingButton = screen.getByRole('button');
    // Height and padding classes are preserved exactly
    expect(loadingButton.className).toContain('min-h-[52px]');
    expect(loadingButton.className).toContain('px-6');
    expect(loadingButton.className).toContain('text-[17px]');
    expect(loadingButton.className).toContain('opacity-60');
    expect(loadingButton.className).toContain('cursor-not-allowed');
    expect(loadingButton.className).toContain('pointer-events-none');
  });

  it('maintains size styles for md size as well', () => {
    render(
      <Button size="md" loading={true}>
        저장
      </Button>
    );
    const button = screen.getByRole('button');
    expect(button.className).toContain('min-h-[48px]');
    expect(button.className).toContain('px-4');
    expect(button.className).toContain('text-[15px]');
  });
});
