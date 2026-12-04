import contextlib
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from google import genai
from google.genai import errors
from pydantic import BaseModel, Field

from app.config import settings
from app.observability import trace_generation

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
logger = logging.getLogger(__name__)


class VideoDetection(BaseModel):
    violation_type: Literal["lane_change", "center_line", "none"] = Field(
        description="위반 유형 (lane_change: 진로변경 위반, center_line: 중앙선 침범, none: 위반 없음)"
    )
    start_time: str = Field(description="MM:SS.s, 소수 첫째 자리까지(예: 00:03.4). 정수 초도 허용")
    end_time: str = Field(description="MM:SS.s, 소수 첫째 자리까지(예: 00:05.8). 정수 초도 허용")
    confidence: float = Field(ge=0.0, le=1.0, description="위반 탐지 신뢰도 (0.0~1.0)")
    vehicle_box: list[int] = Field(
        description="위반 차량 바운딩 박스 [ymin, xmin, ymax, xmax] 0-1000 정규화, 구간 중간 프레임 기준"
    )
    plate_boxes: list[list[int]] = Field(
        description="보이는 모든 번호판 영역 좌표 [ymin, xmin, ymax, xmax]"
    )
    lane_marking: Literal["white_solid", "yellow_center", "other", "unknown"] = Field(
        description="식별된 노면 차선 종류"
    )
    rationale: str = Field(description="차선 종류, 차량 궤적 및 시각 정보를 근거로 한 위반 서술 (2~3문장)")


class VideoAnalysis(BaseModel):
    detections: list[VideoDetection] = Field(description="위반 탐지 결과 목록")
    video_quality_note: str = Field(description="영상 품질 및 비고")


class VehicleTrack(BaseModel):
    vehicle: str = Field(description="차종·색 등 짧은 설명")
    camera_side: Literal["front", "rear", "unknown"] = Field(description="카메라 방향")
    nearest_line: Literal["white_solid", "white_dashed", "yellow_center", "none", "unknown"] = Field(
        description="가장 가까운 차선 종류"
    )
    side_at_start: str = Field(description="처음 프레임에서 그 선의 어느 쪽인지")
    side_at_end: str = Field(description="마지막 프레임에서")
    crossed: bool = Field(description="차선을 넘었는지 여부")
    in_intersection: bool = Field(description="교차로 내인지 여부")
    note: str = Field(description="한 문장")


class VideoAnalysisV3(BaseModel):
    vehicle_tracks: list[VehicleTrack] = Field(
        description="차량 추적 목록 (최대 5개)",
        max_length=5,
    )
    detections: list[VideoDetection] = Field(description="위반 탐지 결과 목록")
    video_quality_note: str = Field(description="영상 품질 및 비고")


def parse_time_to_seconds(time_str: str) -> float:
    """MM:SS.s 또는 SS.s 형식의 시간 문자열을 초 단위 float로 변환합니다."""
    if not isinstance(time_str, str):
        raise ValueError(f"Invalid time format: '{time_str}'")  # noqa: TRY004

    parts = time_str.strip().split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
            if val < 0:
                raise ValueError
            return val
        elif len(parts) == 2:
            m = float(parts[0])
            s = float(parts[1])
            if m < 0 or s < 0:
                raise ValueError
            return m * 60.0 + s
        elif len(parts) == 3:
            h = float(parts[0])
            m = float(parts[1])
            s = float(parts[2])
            if h < 0 or m < 0 or s < 0:
                raise ValueError
            return h * 3600.0 + m * 60.0 + s
        else:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(f"Invalid time format: '{time_str}'")


def load_prompt_template(version: str | None = None) -> str:
    ver = version if version is not None else settings.PROMPT_VERSION
    prompt_path = Path(__file__).resolve().parent.parent / "graph" / "prompts" / f"video_{ver}.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def _extract_retry_delay(exc: Exception) -> float | None:
    """Extract retry delay in seconds from exception if present."""
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", {}) or {}
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after:
            try:
                return float(retry_after)
            except (ValueError, TypeError):
                pass
    msg = str(exc).lower()
    import re
    m = re.search(r"retry after (\d+)\s*s", msg)
    if m:
        return float(m.group(1))
    return None


def _is_daily_rate_limit(exc: Exception) -> bool:
    """429 중 일일 한도 초과("per day" 문구 또는 서버가 알린 대기 시간 > 600초)인지 확인합니다."""
    exc_msg = str(exc).lower()
    if "per day" in exc_msg:
        return True
    delay = _extract_retry_delay(exc)
    return bool(delay is not None and delay > 600.0)


def _is_retryable_exception(exc: Exception) -> bool:
    """5xx, 타임아웃/네트워크 오류만 재시도 대상인지 확인합니다."""
    if _is_daily_rate_limit(exc):
        return False

    if isinstance(exc, (errors.ServerError, httpx.TimeoutException, httpx.NetworkError, TimeoutError)):
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            status_code = code

    return bool(status_code is not None and 500 <= status_code < 600)


class MaxRequestsReachedError(RuntimeError):
    """Raised when total HTTP request attempts reach or exceed max_requests cap."""


class HTTPXTrackerHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.request_count = 0
        self.status_code_counts: dict[str, int] = {}

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if "POST" in msg and "interactions" in msg:
                self.request_count += 1
                import re
                match = re.search(r'"HTTP/\d\.\d\s+(\d{3})', msg)
                code = match.group(1) if match else "other"
                self.status_code_counts[code] = self.status_code_counts.get(code, 0) + 1
        except (AttributeError, ValueError, TypeError, KeyError) as err:
            logger.debug(f"HTTPXTrackerHandler error: {err}")


def analyze_video(
    video_path: str,
    selected_type: str = "auto",
    fps: float | None = None,
    media_resolution: str | None = None,
    client: Any | None = None,
    inter_request_delay: float = 0.0,
    max_clip_seconds: float = 360.0,
    model: str | None = None,
    max_requests: int | None = None,
    tracker_handler: Any | None = None,
    prompt_version: str | None = None,
    deadline: float | None = None,
) -> tuple[VideoAnalysis | VideoAnalysisV3, dict[str, Any], int, int, dict[str, int]]:
    """Gemini API를 사용하여 영상의 교통법규 위반 가능성을 분석하고 (VideoAnalysis | VideoAnalysisV3, usage, attempts_count, http_requests_count, status_code_counts)를 반환합니다."""
    clip_start_time = time.time()
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Deadline exceeded before video analysis started")
    v_path = Path(video_path)
    if not v_path.exists():
        alt_path = ROOT_DIR / video_path
        if alt_path.exists():
            v_path = alt_path
        else:
            raise FileNotFoundError(f"Video file not found: {video_path}")

    target_fps = fps if fps is not None else settings.VIDEO_FPS
    _target_res = media_resolution if media_resolution is not None else settings.VIDEO_MEDIA_RESOLUTION
    model_id = model if model else settings.require_gemini_video_model()

    if client is None:
        api_key = settings.require_gemini_api_key()
        client = genai.Client(
            api_key=api_key,
            http_options=genai.types.HttpOptions(
                retry_options=genai.types.HttpRetryOptions(attempts=1)
            ),
        )
        if hasattr(client, "interactions") and hasattr(client.interactions, "sdk_configuration"):
            client.interactions.sdk_configuration.retry_config = None

    prompt_template = load_prompt_template(version=prompt_version)
    prompt_text = prompt_template.format(selected_type=selected_type)

    resolved_prompt_version = prompt_version if prompt_version is not None else settings.PROMPT_VERSION
    analysis_model = VideoAnalysisV3 if resolved_prompt_version == "v3" else VideoAnalysis

    need_temp_ascii = False
    try:
        v_path.name.encode("ascii")
    except UnicodeEncodeError:
        need_temp_ascii = True

    if need_temp_ascii:
        tmp_dir_obj = tempfile.TemporaryDirectory()
        upload_path = Path(tmp_dir_obj.name) / "input_video.mp4"
        shutil.copy2(v_path, upload_path)
    else:
        tmp_dir_obj = None
        upload_path = v_path

    if inter_request_delay > 0:
        logger.info(f"Sleeping {inter_request_delay}s before API upload/request...")
        time.sleep(inter_request_delay)

    uploaded_file = None
    attempts_count = 0
    deletion_failed = False

    tracker = HTTPXTrackerHandler()
    httpx_logger = logging.getLogger("httpx")
    old_level = httpx_logger.level
    httpx_logger.setLevel(logging.INFO)
    httpx_logger.addHandler(tracker)

    api_call_exception = None
    analysis = None
    usage = None

    gen_trace = trace_generation(
        name="analyze_video",
        model=model_id,
        input_data={
            "video_path": str(video_path),
            "selected_type": selected_type,
            "fps": target_fps,
        },
    ).__enter__()

    try:
        if time.time() - clip_start_time > max_clip_seconds:
            raise TimeoutError("Clip analysis exceeded 6 minutes limit")

        uploaded_file = client.files.upload(file=str(upload_path))
        mime_type = getattr(uploaded_file, "mime_type", "video/mp4") or "video/mp4"

        file_name = getattr(uploaded_file, "name", None)
        if file_name and hasattr(client.files, "get"):
            start_wait = time.time()
            active_confirmed = False
            last_state = None

            while time.time() - start_wait < 60.0:
                if time.time() - clip_start_time > max_clip_seconds:
                    raise TimeoutError("Clip analysis exceeded 6 minutes limit")
                if deadline is not None and time.time() >= deadline:
                    raise TimeoutError("Deadline exceeded while waiting for file upload")

                f_info = client.files.get(name=file_name)
                state = getattr(f_info, "state", None)
                last_state = state
                state_str = str(getattr(state, "name", state)).upper()

                if "FAILED" in state_str:
                    raise RuntimeError(f"File upload failed with state: {state}")
                if "ACTIVE" in state_str:
                    active_confirmed = True
                    break
                time.sleep(1.0)

            if not active_confirmed:
                raise TimeoutError(f"File state did not become ACTIVE within 60s. Current state: {last_state}")

        processing_config: dict[str, Any] = {
            "type": "static",
            "fps": target_fps,
        }
        video_item: dict[str, Any] = {
            "type": "video",
            "uri": getattr(uploaded_file, "uri", ""),
            "mime_type": mime_type,
            "processing": processing_config,
        }
        if _target_res:
            video_item["resolution"] = _target_res

        max_503_retries = 2
        max_429_pm_retries = 2
        pm_429_count = 0
        retry_503_count = 0
        backoff_delays = [20.0, 40.0]
        last_exception = None

        while True:
            now = time.time()
            if now - clip_start_time > max_clip_seconds:
                raise TimeoutError("Clip analysis exceeded 6 minutes limit")
            if deadline is not None and now >= deadline:
                raise TimeoutError("Deadline exceeded before API call")

            remaining = (deadline - now) if deadline is not None else 120.0
            if remaining <= 1.0:
                raise TimeoutError("Insufficient remaining time for API call")
            attempt_timeout = min(120, max(1, int(remaining)))

            if max_requests is not None and tracker_handler is not None and tracker_handler.request_count >= max_requests:
                logger.warning(
                    f"Reached max_requests cap ({max_requests}) before attempt {attempts_count + 1}. Stopping."
                )
                raise MaxRequestsReachedError(f"max_requests cap ({max_requests}) reached")

            attempts_count += 1
            attempt_start = time.time()
            try:
                response = client.interactions.create(
                    model=model_id,
                    input=[
                        video_item,
                        {"type": "text", "text": prompt_text},
                    ],
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": analysis_model.model_json_schema(),
                    },
                    timeout=attempt_timeout,
                )

                duration = time.time() - attempt_start
                logger.info(f"Gemini API attempt {attempts_count} succeeded in {duration:.2f}s")

                output_text = getattr(response, "output_text", None)
                if not isinstance(output_text, str):
                    raise TypeError("Gemini API response does not contain output_text string")

                analysis = analysis_model.model_validate_json(output_text)

                usage_obj = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
                if usage_obj is not None:
                    prompt_tokens = getattr(usage_obj, "total_input_tokens", None)
                    if prompt_tokens is None:
                        prompt_tokens = getattr(usage_obj, "prompt_token_count", None)

                    candidates_tokens = getattr(usage_obj, "total_output_tokens", None)
                    if candidates_tokens is None:
                        candidates_tokens = getattr(usage_obj, "candidates_token_count", None)

                    total_tokens = getattr(usage_obj, "total_tokens", None)
                    if total_tokens is None:
                        total_tokens = getattr(usage_obj, "total_token_count", None)
                else:
                    prompt_tokens = None
                    candidates_tokens = None
                    total_tokens = None

                usage = {
                    "prompt_token_count": prompt_tokens,
                    "candidates_token_count": candidates_tokens,
                    "total_token_count": total_tokens,
                }
                break

            except Exception as exc:  # noqa: BLE001
                duration = time.time() - attempt_start
                logger.info(f"Gemini API attempt {attempts_count} failed in {duration:.2f}s: {exc}")
                last_exception = exc

                if (
                    isinstance(exc, (httpx.TimeoutException, TimeoutError)) or "timed out" in str(exc).lower()
                ) and tracker_handler is not None:
                    tracker_handler.request_count += 1
                    tracker_handler.status_code_counts["timeout"] = (
                        tracker_handler.status_code_counts.get("timeout", 0) + 1
                    )

                if _is_daily_rate_limit(exc):
                    api_call_exception = exc
                    break

                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    code = getattr(exc, "code", None)
                    if isinstance(code, int):
                        status_code = code

                if status_code == 429 or "429" in str(exc):
                    if pm_429_count < max_429_pm_retries:
                        if deadline is not None and (time.time() + 65.0 >= deadline):
                            logger.warning(
                                f"429 rate limit hit on attempt {attempts_count}, but deadline exceeded. Stopping retry."
                            )
                            api_call_exception = exc
                            break
                        pm_429_count += 1
                        logger.warning(
                            f"429 Per-minute rate limit hit on attempt {attempts_count}: {exc}. Waiting 65s before retry ({pm_429_count}/{max_429_pm_retries})..."
                        )
                        time.sleep(65.0)
                        continue
                    else:
                        api_call_exception = exc
                        break
                elif _is_retryable_exception(exc):
                    if retry_503_count < max_503_retries:
                        delay = backoff_delays[min(retry_503_count, len(backoff_delays) - 1)]
                        if deadline is not None and (time.time() + delay >= deadline):
                            logger.warning(
                                f"Retryable error on attempt {attempts_count}, but deadline exceeded ({delay}s required). Stopping retry."
                            )
                            api_call_exception = exc
                            break
                        retry_503_count += 1
                        logger.warning(
                            f"Retryable error on attempt {attempts_count}: {exc}. Retrying in {delay}s..."
                        )
                        time.sleep(delay)
                        continue
                    else:
                        api_call_exception = exc
                        break
                else:
                    api_call_exception = exc
                    break

        if api_call_exception is None and analysis is None and last_exception:
            api_call_exception = last_exception

    except Exception as exc:  # noqa: BLE001
        api_call_exception = exc

    finally:
        if uploaded_file and getattr(uploaded_file, "name", None):
            try:
                delete_config = genai.types.DeleteFileConfig(
                    http_options=genai.types.HttpOptions(timeout=30000)
                )
                client.files.delete(name=str(uploaded_file.name), config=delete_config)
            except Exception as delete_exc:  # noqa: BLE001
                deletion_failed = True
                logger.warning(f"Failed to delete uploaded file '{uploaded_file.name}': {delete_exc}")

        if tmp_dir_obj:
            with contextlib.suppress(OSError, Exception):
                tmp_dir_obj.cleanup()

        httpx_logger.removeHandler(tracker)
        httpx_logger.setLevel(old_level)

    if api_call_exception:
        gen_trace.__exit__(type(api_call_exception), api_call_exception, api_call_exception.__traceback__)
        raise api_call_exception

    if usage is None:
        usage = {
            "prompt_token_count": None,
            "candidates_token_count": None,
            "total_token_count": None,
        }
    usage["deletion_failed"] = deletion_failed

    http_requests_count = tracker.request_count if tracker.request_count > 0 else attempts_count
    status_code_counts = dict(tracker.status_code_counts)
    if not status_code_counts and attempts_count > 0:
        status_code_counts["200"] = attempts_count

    assert analysis is not None
    gen_trace.record_success(
        output=analysis.model_dump() if hasattr(analysis, "model_dump") else analysis,
        usage=usage,
        extra_metadata={"attempts": attempts_count, "http_requests": http_requests_count},
    )
    gen_trace.__exit__(None, None, None)
    return analysis, usage, attempts_count, http_requests_count, status_code_counts
