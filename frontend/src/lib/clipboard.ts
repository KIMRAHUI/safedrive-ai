/**
 * 클립보드 복사 헬퍼 (T19-3)
 *
 * 1. navigator.clipboard.writeText 우선 시도
 * 2. 실패하거나 지원하지 않는 브라우저 환경에서는 textarea + document.execCommand('copy') 폴백
 */
export async function copyTextWithFallback(text: string): Promise<boolean> {
  // 1. Try modern clipboard API
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Proceed to fallback
  }

  // 2. Legacy fallback via hidden textarea selection
  try {
    if (typeof document !== 'undefined') {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.setAttribute('readonly', '');
      textarea.style.position = 'fixed';
      textarea.style.top = '-9999px';
      textarea.style.left = '-9999px';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      const successful = document.execCommand('copy');
      document.body.removeChild(textarea);
      return successful;
    }
    return false;
  } catch {
    return false;
  }
}
