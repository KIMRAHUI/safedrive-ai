import { describe, it, expect } from 'vitest';
import {
  computeReportDeadline,
  isReportDeadlinePassed,
  formatDeadlineDateKst,
} from '../../src/lib/deadline';

describe('T19-3: computeReportDeadline and Report Deadline Rules', () => {
  // Helper to convert Date to KST day of week string
  function getKstDayOfWeek(d: Date): string {
    const kst = new Date(d.getTime() + 9 * 60 * 60 * 1000);
    const days = ['일', '월', '화', '수', '목', '금', '토'];
    return days[kst.getUTCDay()];
  }

  /* -------------------------------------------------------------------------- */
  /* 1. 월→수                                                                    */
  /* -------------------------------------------------------------------------- */
  it('calculates Monday -> Wednesday deadline', () => {
    // 2026-10-19 is Monday
    const occurredAt = new Date('2026-10-19T10:00:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('수');
    expect(formatDeadlineDateKst(deadline)).toBe('10월 21일');

    // Deadline time is 23:59:59.999 KST (14:59:59.999 UTC)
    expect(deadline.toISOString()).toBe('2026-10-21T14:59:59.999Z');

    // Not passed right before 24:00 KST
    const beforeDeadline = new Date('2026-10-21T23:59:59.000+09:00');
    expect(isReportDeadlinePassed(occurredAt, beforeDeadline)).toBe(false);

    // Passed at 00:00:00 KST the next day
    const afterDeadline = new Date('2026-10-22T00:00:00.000+09:00');
    expect(isReportDeadlinePassed(occurredAt, afterDeadline)).toBe(true);
  });

  /* -------------------------------------------------------------------------- */
  /* 2. 금→월 (2일째가 일요일이라 다음 첫 평일인 월요일)                             */
  /* -------------------------------------------------------------------------- */
  it('calculates Friday -> Monday deadline (Sunday roll over to Monday)', () => {
    // 2026-10-23 is Friday
    const occurredAt = new Date('2026-10-23T14:30:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('월');
    expect(formatDeadlineDateKst(deadline)).toBe('10월 26일');
    expect(deadline.toISOString()).toBe('2026-10-26T14:59:59.999Z');

    const sunNight = new Date('2026-10-25T23:00:00+09:00');
    expect(isReportDeadlinePassed(occurredAt, sunNight)).toBe(false);

    const monNight = new Date('2026-10-26T23:59:59+09:00');
    expect(isReportDeadlinePassed(occurredAt, monNight)).toBe(false);

    const tueMorning = new Date('2026-10-27T00:00:01+09:00');
    expect(isReportDeadlinePassed(occurredAt, tueMorning)).toBe(true);
  });

  /* -------------------------------------------------------------------------- */
  /* 3. 토→월                                                                    */
  /* -------------------------------------------------------------------------- */
  it('calculates Saturday -> Monday deadline', () => {
    // 2026-10-24 is Saturday (+2 days is Monday)
    const occurredAt = new Date('2026-10-24T18:00:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('월');
    expect(formatDeadlineDateKst(deadline)).toBe('10월 26일');
    expect(deadline.toISOString()).toBe('2026-10-26T14:59:59.999Z');
  });

  /* -------------------------------------------------------------------------- */
  /* 4. 일→화                                                                    */
  /* -------------------------------------------------------------------------- */
  it('calculates Sunday -> Tuesday deadline', () => {
    // 2026-10-25 is Sunday (+2 days is Tuesday)
    const occurredAt = new Date('2026-10-25T08:00:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('화');
    expect(formatDeadlineDateKst(deadline)).toBe('10월 27일');
    expect(deadline.toISOString()).toBe('2026-10-27T14:59:59.999Z');
  });

  /* -------------------------------------------------------------------------- */
  /* 5. 월말 경계                                                                */
  /* -------------------------------------------------------------------------- */
  it('handles month-end boundary correctly (10/30 Fri -> 11/2 Mon)', () => {
    // 2026-10-30 is Friday. +2 days is 2026-11-01 (Sunday) -> rolls to Monday 2026-11-02
    const occurredAt = new Date('2026-10-30T12:00:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('월');
    expect(formatDeadlineDateKst(deadline)).toBe('11월 2일');
    expect(deadline.toISOString()).toBe('2026-11-02T14:59:59.999Z');
  });

  /* -------------------------------------------------------------------------- */
  /* 6. 연말 경계                                                                */
  /* -------------------------------------------------------------------------- */
  it('handles year-end boundary correctly (12/31 Thu -> 1/4 Mon)', () => {
    // 2026-12-31 is Thursday. +2 days is 2027-01-02 (Saturday) -> rolls to Monday 2027-01-04
    const occurredAt = new Date('2026-12-31T20:00:00+09:00');
    const deadline = computeReportDeadline(occurredAt);

    expect(getKstDayOfWeek(deadline)).toBe('월');
    expect(formatDeadlineDateKst(deadline)).toBe('1월 4일');
    expect(deadline.toISOString()).toBe('2027-01-04T14:59:59.999Z');
  });

  /* -------------------------------------------------------------------------- */
  /* 7. 한국 시간대 경계 (UTC 15:00 전후)                                          */
  /* -------------------------------------------------------------------------- */
  it('handles UTC 15:00 KST midnight boundary strictly', () => {
    // 2026-10-19T14:59:59Z is 2026-10-19 23:59:59 KST (Monday) -> Wednesday 10/21
    const beforeBoundary = new Date('2026-10-19T14:59:59.000Z');
    const deadlineBefore = computeReportDeadline(beforeBoundary);
    expect(getKstDayOfWeek(deadlineBefore)).toBe('수');
    expect(formatDeadlineDateKst(deadlineBefore)).toBe('10월 21일');

    // 2026-10-19T15:00:00Z is 2026-10-20 00:00:00 KST (Tuesday) -> Thursday 10/22
    const afterBoundary = new Date('2026-10-19T15:00:00.000Z');
    const deadlineAfter = computeReportDeadline(afterBoundary);
    expect(getKstDayOfWeek(deadlineAfter)).toBe('목');
    expect(formatDeadlineDateKst(deadlineAfter)).toBe('10월 22일');
  });
});
