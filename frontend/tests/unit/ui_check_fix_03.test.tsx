// @vitest-environment jsdom
import { describe, it, expect, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { ReviewStep } from '../../src/components/analysis/ReviewStep';

describe('UI check 3rd-round regressions (ReviewStep evidence thumbnails)', () => {
  afterEach(() => {
    cleanup();
  });

  it('renders evidence image on success and shows error message + retry button on failure', () => {
    render(
      <MemoryRouter>
        <ReviewStep
          analysisId="rev-1"
          draft={{ title: '제목', body: '본문' }}
          evidenceTimes={[0.0]}
          onApprove={() => {}}
        />
      </MemoryRouter>
    );

    const img = screen.getByAltText('0:00 장면') as HTMLImageElement;
    expect(img).toBeDefined();
    expect(img.getAttribute('src')).toBe('/api/analyses/rev-1/evidence/1');

    // Simulate image load error
    fireEvent.error(img);

    expect(screen.getByTestId('evidence-thumb-error-1')).toBeDefined();
    expect(screen.getByText('사진을 불러오지 못했어요')).toBeDefined();

    // Retry restores image with cache-busting query param
    const retryBtn = screen.getByTestId('evidence-thumb-retry-1');
    fireEvent.click(retryBtn);

    const retriedImg = screen.getByAltText('0:00 장면') as HTMLImageElement;
    expect(retriedImg.getAttribute('src')).toBe('/api/analyses/rev-1/evidence/1?retry=1');
  });
});
