import { describe, it, expect } from 'vitest';
import {
  validateVideoDuration,
  validateVideoSize,
  validateVideoFormat,
  MAX_VIDEO_SIZE,
} from '../../src/lib/videoValidation';

describe('videoValidation', () => {
  describe('duration boundary tests', () => {
    it('2.9 seconds should be rejected (too short)', () => {
      const result = validateVideoDuration(2.9);
      expect(result.valid).toBe(false);
      expect(result.error).toContain('영상이 너무 짧습니다');
    });

    it('3.0 seconds should be accepted (lower bound)', () => {
      const result = validateVideoDuration(3.0);
      expect(result.valid).toBe(true);
      expect(result.error).toBeUndefined();
    });

    it('15.0 seconds should be accepted (upper bound)', () => {
      const result = validateVideoDuration(15.0);
      expect(result.valid).toBe(true);
      expect(result.error).toBeUndefined();
    });

    it('15.1 seconds should be rejected (too long)', () => {
      const result = validateVideoDuration(15.1);
      expect(result.valid).toBe(false);
      expect(result.error).toContain('영상이 너무 깁니다');
    });
  });

  describe('size boundary tests', () => {
    it('exact 100MB should be accepted', () => {
      const result = validateVideoSize(MAX_VIDEO_SIZE);
      expect(result.valid).toBe(true);
      expect(result.error).toBeUndefined();
    });

    it('100MB + 1 byte should be rejected', () => {
      const result = validateVideoSize(MAX_VIDEO_SIZE + 1);
      expect(result.valid).toBe(false);
      expect(result.error).toContain('100MB 이하여야 합니다');
    });

    it('10MB should be accepted', () => {
      const result = validateVideoSize(10 * 1024 * 1024);
      expect(result.valid).toBe(true);
      expect(result.error).toBeUndefined();
    });
  });

  describe('format tests', () => {
    it('.mp4 should be accepted', () => {
      const res = validateVideoFormat('sample.mp4', 'video/mp4');
      expect(res.valid).toBe(true);
    });

    it('.mov should be accepted', () => {
      const res = validateVideoFormat('sample.mov', 'video/quicktime');
      expect(res.valid).toBe(true);
    });

    it('uppercase .MP4 should be accepted', () => {
      const res = validateVideoFormat('sample.MP4');
      expect(res.valid).toBe(true);
    });

    it('.avi should be rejected', () => {
      const res = validateVideoFormat('sample.avi', 'video/x-msvideo');
      expect(res.valid).toBe(false);
      expect(res.error).toContain('mp4 또는 mov');
    });

    it('.mkv should be rejected', () => {
      const res = validateVideoFormat('sample.mkv', 'video/x-matroska');
      expect(res.valid).toBe(false);
    });

    it('.png should be rejected', () => {
      const res = validateVideoFormat('sample.png', 'image/png');
      expect(res.valid).toBe(false);
    });
  });
});
