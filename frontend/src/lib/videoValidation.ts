export interface VideoValidationResult {
  valid: boolean;
  error?: string;
  duration?: number;
}

export const MAX_VIDEO_SIZE = 100 * 1024 * 1024; // 100MB
export const MIN_VIDEO_DURATION = 3; // 3 seconds
export const MAX_VIDEO_DURATION = 15; // 15 seconds

export const ALLOWED_EXTENSIONS = ['.mp4', '.mov'];
export const ALLOWED_MIME_TYPES = ['video/mp4', 'video/quicktime'];

export function validateVideoFormat(filename: string, mimeType?: string): { valid: boolean; error?: string } {
  const ext = filename.slice(filename.lastIndexOf('.')).toLowerCase();
  const isExtAllowed = ALLOWED_EXTENSIONS.includes(ext);
  const isMimeAllowed = !mimeType || ALLOWED_MIME_TYPES.includes(mimeType.toLowerCase());

  if (!isExtAllowed && !isMimeAllowed) {
    return {
      valid: false,
      error: 'mp4 또는 mov 형식의 영상만 올릴 수 있습니다.',
    };
  }
  return { valid: true };
}

export function validateVideoSize(size: number): { valid: boolean; error?: string } {
  if (size > MAX_VIDEO_SIZE) {
    return {
      valid: false,
      error: '영상 파일은 100MB 이하여야 합니다.',
    };
  }
  return { valid: true };
}

export function validateVideoDuration(duration: number): { valid: boolean; error?: string } {
  if (duration < MIN_VIDEO_DURATION) {
    return {
      valid: false,
      error: '영상이 너무 짧습니다. 3~15초 길이의 영상을 올려 주세요.',
    };
  }
  if (duration > MAX_VIDEO_DURATION) {
    return {
      valid: false,
      error: '영상이 너무 깁니다. 3~15초 길이의 영상을 올려 주세요.',
    };
  }
  return { valid: true };
}

export async function validateVideoFile(file: File): Promise<VideoValidationResult> {
  // 1. Format check
  const formatRes = validateVideoFormat(file.name, file.type);
  if (!formatRes.valid) {
    return formatRes;
  }

  // 2. Size check
  const sizeRes = validateVideoSize(file.size);
  if (!sizeRes.valid) {
    return sizeRes;
  }

  // 3. Duration check via HTMLVideoElement
  return new Promise((resolve) => {
    // If not in browser (e.g., node test environment without HTMLVideoElement), handle safely
    if (typeof window === 'undefined' || typeof document.createElement !== 'function') {
      resolve({ valid: true });
      return;
    }

    const video = document.createElement('video');
    video.preload = 'metadata';

    const objectUrl = URL.createObjectURL(file);

    video.onloadedmetadata = () => {
      URL.revokeObjectURL(objectUrl);
      const duration = video.duration;

      if (duration < MIN_VIDEO_DURATION) {
        resolve({
          valid: false,
          error: '영상이 너무 짧습니다. 3~15초 길이의 영상을 올려 주세요.',
          duration,
        });
        return;
      }

      if (duration > MAX_VIDEO_DURATION) {
        resolve({
          valid: false,
          error: '영상이 너무 깁니다. 3~15초 길이의 영상을 올려 주세요.',
          duration,
        });
        return;
      }

      resolve({
        valid: true,
        duration,
      });
    };

    video.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      resolve({
        valid: false,
        error: '영상을 불러오는 데 실패했습니다. 손상되었거나 지원하지 않는 영상 파일입니다.',
      });
    };

    video.src = objectUrl;
  });
}
