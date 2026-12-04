/**
 * 교통위반 신고 기한 계산 모듈 (SPEC T19-3)
 *
 * [실제 안전신문고 행정 기준]
 * - 교통위반은 위반일 다음날부터 2일 이내에 제보한 건만 처분될 수 있습니다.
 * - 마감일 = 위반일 + 2일 (달력 기준, 한국 시간대 UTC+9).
 * - 2일째가 주말(토요일·일요일)이면 다음 평일(월요일)까지 연장됩니다.
 * - 마감 시각은 해당 마감일 24:00 (다음 날 00:00:00 직전인 23:59:59.999 KST)입니다.
 * - [주의]: 법정 공휴일은 공식 공휴일 API 연동 없이 본 계산에서 반영하지 않습니다 (안내 문구 및 주석 명시).
 */

/**
 * 위반 일시(occurredAt)를 기준으로 신고 처분 가능 마감 시각(KST 24:00)을 반환합니다.
 */
export function computeReportDeadline(occurredAt: Date | string): Date {
  const occDate = typeof occurredAt === 'string' ? new Date(occurredAt) : occurredAt;
  if (isNaN(occDate.getTime())) {
    throw new Error('유효하지 않은 일시입니다.');
  }

  // 한국 시간대(KST = UTC + 9시간) 달력 날짜 계산
  const kstOccMs = occDate.getTime() + 9 * 60 * 60 * 1000;
  const kstDate = new Date(kstOccMs);

  const year = kstDate.getUTCFullYear();
  const month = kstDate.getUTCMonth();
  const date = kstDate.getUTCDate();

  // 위반일 + 2일 (달력 기준)
  const targetKstDate = new Date(Date.UTC(year, month, date + 2, 0, 0, 0, 0));
  const dayOfWeek = targetKstDate.getUTCDay(); // 0 = Sun, 6 = Sat

  if (dayOfWeek === 6) {
    // 토요일 -> 다음 첫 평일(월요일, +2일)
    targetKstDate.setUTCDate(targetKstDate.getUTCDate() + 2);
  } else if (dayOfWeek === 0) {
    // 일요일 -> 다음 첫 평일(월요일, +1일)
    targetKstDate.setUTCDate(targetKstDate.getUTCDate() + 1);
  }

  const targetYear = targetKstDate.getUTCFullYear();
  const targetMonth = targetKstDate.getUTCMonth();
  const targetDay = targetKstDate.getUTCDate();

  // 해당 마감일 24:00 KST (다음 날 00:00 직전인 23:59:59.999 KST = 14:59:59.999 UTC)
  return new Date(Date.UTC(targetYear, targetMonth, targetDay, 14, 59, 59, 999));
}

/**
 * 주어진 기준 시각(now, 기본값 현재 시각)이 마감 시각을 넘었는지 확인합니다.
 */
export function isReportDeadlinePassed(
  occurredAt: Date | string,
  now: Date = new Date()
): boolean {
  try {
    const deadline = computeReportDeadline(occurredAt);
    return now.getTime() > deadline.getTime();
  } catch {
    return false;
  }
}

/**
 * 마감일을 한국 시간대(KST) "M월 D일" 문자열로 포맷팅합니다.
 */
export function formatDeadlineDateKst(deadline: Date): string {
  const kstMs = deadline.getTime() + 9 * 60 * 60 * 1000;
  const kstDate = new Date(kstMs);
  const m = kstDate.getUTCMonth() + 1;
  const d = kstDate.getUTCDate();
  return `${m}월 ${d}일`;
}
