const CHOSEONG = [
  'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ',
  'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

const HANGUL_BASE = 0xac00;
const HANGUL_END = 0xd7a3;

/**
 * Converts Hangul syllables to their initial consonants (초성).
 */
export function toChoseong(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code >= HANGUL_BASE && code <= HANGUL_END) {
      const idx = Math.floor((code - HANGUL_BASE) / 588);
      out += CHOSEONG[idx];
    } else {
      out += text[i];
    }
  }
  return out;
}

function charMatchesHangulInput(targetChar: string, queryChar: string, isLastQueryChar: boolean): boolean {
  const tc = targetChar.toLowerCase();
  const qc = queryChar.toLowerCase();
  if (tc === qc) return true;

  const qCode = qc.charCodeAt(0);
  const tCode = tc.charCodeAt(0);

  // Single initial consonant jamo (ㄱ..ㅎ) matches any syllable with that choseong
  if (CHOSEONG.includes(qc) && tCode >= HANGUL_BASE && tCode <= HANGUL_END) {
    const tCho = CHOSEONG[Math.floor((tCode - HANGUL_BASE) / 588)];
    return tCho === qc;
  }

  // Last IME-composing syllable without final consonant (jongseong === 0) matches same cho+jung range
  if (
    isLastQueryChar &&
    qCode >= HANGUL_BASE &&
    qCode <= HANGUL_END &&
    (qCode - HANGUL_BASE) % 28 === 0 &&
    tCode >= qCode &&
    tCode <= qCode + 27
  ) {
    return true;
  }

  return false;
}

/**
 * Returns a positive relevance score if `text` matches `query` (supporting Korean IME
 * progressive typing and choseong queries like `ㄱ` or `ㅂㅅ`), or 0 if no match.
 */
export function scoreHangulMatch(text: string, query: string): number {
  const q = query.trim().toLowerCase();
  if (!q) return 1;

  const lower = text.toLowerCase();
  const qLen = q.length;
  if (lower.length < qLen) return 0;

  let bestScore = 0;
  for (let i = 0; i <= lower.length - qLen; i += 1) {
    let matched = true;
    for (let j = 0; j < qLen; j += 1) {
      if (!charMatchesHangulInput(lower[i + j], q[j], j === qLen - 1)) {
        matched = false;
        break;
      }
    }
    if (!matched) continue;

    const isWordStart = i === 0 || /\s/.test(lower[i - 1]);
    const isExactSubstring = lower.slice(i, i + qLen) === q;
    const base = (isExactSubstring ? 100 : 60) + (isWordStart ? 30 : 0) - i * 0.01;
    if (base > bestScore) {
      bestScore = base;
    }
  }

  return bestScore;
}
