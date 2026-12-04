import { describe, it, expect } from 'vitest';
import {
  toKstIsoString,
  formatKoreanChatDateTime,
  getMaxDateTimeLocal,
} from '../../src/components/analysis/IntakeStep';

describe('IntakeStep datetime helpers', () => {
  describe('toKstIsoString', () => {
    it('appends seconds and +09:00 KST timezone to datetime-local string', () => {
      expect(toKstIsoString('2026-10-18T15:20')).toBe('2026-10-18T15:20:00+09:00');
    });

    it('appends +09:00 when seconds are already present', () => {
      expect(toKstIsoString('2026-10-18T15:20:30')).toBe('2026-10-18T15:20:30+09:00');
    });

    it('returns empty string when input is empty', () => {
      expect(toKstIsoString('')).toBe('');
      expect(toKstIsoString('   ')).toBe('');
    });
  });

  describe('formatKoreanChatDateTime', () => {
    it('formats datetime-local string to readable Korean am/pm format', () => {
      expect(formatKoreanChatDateTime('2026-10-18T15:20')).toBe(
        '2026년 10월 18일 오후 3시 20분'
      );
      expect(formatKoreanChatDateTime('2026-10-18T09:05')).toBe(
        '2026년 10월 18일 오전 9시 05분'
      );
      expect(formatKoreanChatDateTime('2026-01-01T00:00')).toBe(
        '2026년 1월 1일 오전 12시 00분'
      );
      expect(formatKoreanChatDateTime('2026-12-31T12:00')).toBe(
        '2026년 12월 31일 오후 12시 00분'
      );
    });

    it('returns empty string on empty input', () => {
      expect(formatKoreanChatDateTime('')).toBe('');
    });
  });

  describe('getMaxDateTimeLocal', () => {
    it('returns valid YYYY-MM-DDTHH:mm format representing current local time', () => {
      const maxVal = getMaxDateTimeLocal();
      expect(maxVal).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/);
      const currentYear = new Date().getFullYear().toString();
      expect(maxVal.startsWith(currentYear)).toBe(true);
    });
  });
});
