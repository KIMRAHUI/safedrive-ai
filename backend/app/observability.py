from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal

from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler

from app.config import settings
from app.domain.terms import PHONE_REGEX, PLATE_REGEX, RRN_REGEX

logger = logging.getLogger(__name__)

# 한국 번호판 정규식 (지역명 선택 포함, 날짜/시각/조문 단위 음절 제외)
KOREAN_PLATE_REGEX = re.compile(
    r"(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s*)?"
    r"(?<!\d)\d{2,3}(?![년월일시분초조항호])[가-힣]\s*\d{4}(?!\d)"
)

# 프롬프트 내 자유 텍스트/장소 라인 마스킹
_PROMPT_LINE_MASK_REGEX = re.compile(
    r"^(\s*-\s*(?:추가\s*설명|신고자\s*설명|발생\s*장소)\s*:\s*)(.+)$",
    re.MULTILINE,
)

# 한국 도로명/지번 주소 패턴 (문장 내 주소 문자열 마스킹용)
_KOREAN_ADDRESS_REGEX = re.compile(
    r"(?:서울특별시|서울시|부산광역시|대구광역시|인천광역시|광주광역시|대전광역시|울산광역시|세종특별자치시|"
    r"경기도|강원특별자치도|강원도|충청북도|충청남도|전북특별자치도|전라북도|전라남도|경상북도|경상남도|제주특별자치도)"
    r"(?:\s+[가-힣0-9]+(?:시|군|구|읍|면|동|가|로|길|대로))+"
    r"(?:\s+\d+(?:-\d+)?)?"
)

# data URI (base64 이미지/미디어)
_DATA_URI_REGEX = re.compile(
    r"data:(?:image|video|application/octet-stream)[^,\s]*;base64,[A-Za-z0-9+/=\r\n]+",
    re.IGNORECASE,
)

# 긴 순수 base64 문자열 (최소 128자 이상)
_RAW_BASE64_REGEX = re.compile(r"^[A-Za-z0-9+/=\r\n]{128,}$")

# 영상/프레임 파일 경로 패턴 (단순 '증거 1.jpg' 파일명 인용은 제외하고 경로 구분자가 있거나 영상 확장자인 경우만 매칭)
_VIDEO_FILE_REGEX = re.compile(
    r"(?:[A-Za-z]:[\\/]|(?:\.\.?[\\/])|[\\/])?[^\s\"'<>|]*\.(?:mp4|mov|avi|mkv|webm|m4v)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_IMAGE_PATH_REGEX = re.compile(
    r"(?:[A-Za-z]:[\\/]|(?:\.\.?[\\/])|[^\s\"'<>|]+[\\/])[^\s\"'<>|]*\.(?:jpg|jpeg|png|bmp|webp)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 글자 수로 마스킹할 dict 키 목록 (extra_note, 신고자 설명, 주소 필드)
MASKED_LENGTH_KEYS: frozenset[str] = frozenset(
    {
        "extra_note",
        "description",
        "신고자 설명",
        "reporter_note",
        "user_note",
        "road_address",
        "jibun_address",
        "place_name",
        "address_road",
        "address_jibun",
        "address",
    }
)

# 이미지/영상 경로로 생략할 dict 키 목록
IMAGE_OMIT_KEYS: frozenset[str] = frozenset(
    {
        "video_path",
        "evidence_video_path",
        "image_bytes",
        "frame_bytes",
        "thumbnail",
        "masked_thumbnail",
        "data_uri",
        "base64",
        "image_base64",
    }
)

# Langfuse로 보내지 않을 사용자 식별자 dict 키 목록
USER_ID_KEYS: frozenset[str] = frozenset(
    {
        "user_id",
        "email",
        "kakao_id",
        "naver_id",
        "provider_id",
        "langfuse_user_id",
    }
)

_MAX_RECURSION_DEPTH = 20

_client: Any | None = None
_client_config_key: tuple[str, str, str] | None = None
_client_init_failed_key: tuple[str, str, str] | None = None


def _is_already_masked_length(text: str) -> bool:
    return bool(re.fullmatch(r"\[마스킹:\d+자\]", text.strip()))


def _mask_prompt_line(match: re.Match[str]) -> str:
    prefix = match.group(1)
    val = match.group(2).strip()
    if val in ("", "없음", "[장소]", "미상") or _is_already_masked_length(val):
        return match.group(0)
    return f"{prefix}[마스킹:{len(val)}자]"


def _mask_string(text: str) -> str:
    if not text:
        return text

    stripped = text.strip()
    if stripped in ("[개인정보]", "[차량번호]", "[이미지 생략]", "[마스킹 실패]") or _is_already_masked_length(stripped):
        return text

    # 1. 전체가 base64 데이터 URI이거나 JPEG/PNG raw base64 헤더인 경우
    if (
        stripped.startswith(("data:image/", "data:video/", "data:application/octet-stream"))
        or (stripped.startswith("data:") and ";base64," in stripped)
        or (stripped.startswith(("/9j/", "iVBORw0KGgo")) and len(stripped) >= 24 and " " not in stripped)
        or _RAW_BASE64_REGEX.fullmatch(stripped)
    ):
        return "[이미지 생략]"

    # 2. 전체가 영상 파일 경로이거나 디렉터리를 포함한 이미지 파일 경로인 경우
    if _VIDEO_FILE_REGEX.fullmatch(stripped) or _IMAGE_PATH_REGEX.fullmatch(stripped):
        return "[이미지 생략]"

    result = text

    # 3. 문자열 내부에 포함된 base64 data URI 및 영상/이미지 경로 치환
    result = _DATA_URI_REGEX.sub("[이미지 생략]", result)
    result = _VIDEO_FILE_REGEX.sub("[이미지 생략]", result)
    result = _IMAGE_PATH_REGEX.sub("[이미지 생략]", result)

    # 4. 프롬프트 내 '- 추가 설명:', '- 신고자 설명:', '- 발생 장소:' 라인 치환
    result = _PROMPT_LINE_MASK_REGEX.sub(_mask_prompt_line, result)

    # 5. 도로명/지번 주소 패턴 치환 -> [마스킹:N자]
    result = _KOREAN_ADDRESS_REGEX.sub(lambda m: f"[마스킹:{len(m.group(0))}자]", result)

    # 6. 전화번호 및 주민등록번호 치환 (domain/terms.py의 PHONE_REGEX, RRN_REGEX 재사용) -> [개인정보]
    result = PHONE_REGEX.sub("[개인정보]", result)
    result = RRN_REGEX.sub("[개인정보]", result)

    # 7. 한국 차량번호 치환 -> [차량번호]
    result = KOREAN_PLATE_REGEX.sub("[차량번호]", result)
    result = PLATE_REGEX.sub("[차량번호]", result)

    return result


def _mask_recursive(data: Any, depth: int = 0) -> Any:
    if depth > _MAX_RECURSION_DEPTH:
        raise ValueError("Maximum recursion depth exceeded during masking")

    if data is None or isinstance(data, (bool, int, float)):
        return data

    if isinstance(data, (bytes, bytearray, memoryview)):
        return "[이미지 생략]"

    if type(data).__name__ in ("LangfuseMedia", "LangfuseMediaReference"):
        return "[이미지 생략]"

    if isinstance(data, str):
        return _mask_string(data)

    if isinstance(data, Mapping):
        masked_dict: dict[Any, Any] = {}
        for k, v in data.items():
            key_str = str(k)

            if key_str in USER_ID_KEYS:
                masked_dict[k] = None
                continue

            if key_str in IMAGE_OMIT_KEYS:
                masked_dict[k] = "[이미지 생략]" if v is not None and v != "" else v
                continue

            if key_str == "path" and isinstance(v, str) and v.strip():
                masked_dict[k] = "[이미지 생략]"
                continue

            if key_str in ("plate_number", "plate") and isinstance(v, str) and v.strip():
                if v.strip() in ("[차량번호]", "[차량번호 입력]"):
                    masked_dict[k] = v
                else:
                    masked_dict[k] = "[차량번호]"
                continue

            if key_str in MASKED_LENGTH_KEYS:
                if v is None or v == "":
                    masked_dict[k] = v
                elif isinstance(v, str):
                    if _is_already_masked_length(v):
                        masked_dict[k] = v
                    else:
                        masked_dict[k] = f"[마스킹:{len(v)}자]"
                else:
                    s_val = str(v)
                    masked_dict[k] = f"[마스킹:{len(s_val)}자]"
                continue

            if key_str == "location" and isinstance(v, str):
                if v.strip() in ("", "[장소]", "미상") or _is_already_masked_length(v):
                    masked_dict[k] = v
                else:
                    masked_dict[k] = f"[마스킹:{len(v)}자]"
                continue

            masked_dict[k] = _mask_recursive(v, depth + 1)
        return masked_dict

    if isinstance(data, list):
        return [_mask_recursive(item, depth + 1) for item in data]

    if isinstance(data, tuple):
        return tuple(_mask_recursive(item, depth + 1) for item in data)

    if isinstance(data, set):
        return [_mask_recursive(item, depth + 1) for item in data]

    if hasattr(data, "model_dump") and callable(data.model_dump):
        return _mask_recursive(data.model_dump(), depth + 1)

    return _mask_string(str(data))


def mask_sensitive_data(data: Any = None, **kwargs: Any) -> Any:
    """Langfuse 전송 직전 전체 데이터에 적용되는 동기 마스킹 함수."""
    if data is None and "data" in kwargs:
        data = kwargs["data"]
    try:
        return _mask_recursive(data, depth=0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse masking failed (%s); returning fallback placeholder.", type(exc).__name__)
        return "[마스킹 실패]"


_MODEL_PRICES_PATH = Path(__file__).resolve().parent / "model_prices.json"
_trace_usage_lock = threading.Lock()
_trace_usage_totals: dict[str, dict[str, Any]] = {}


def load_model_prices(prices_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """model_prices.json에서 모델별 단가 테이블을 로드합니다."""
    path = prices_path or _MODEL_PRICES_PATH
    try:
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        models = raw.get("models") if isinstance(raw, Mapping) else None
        if isinstance(models, Mapping):
            return {str(k): dict(v) for k, v in models.items() if isinstance(v, Mapping)}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load model_prices.json (%s).", type(exc).__name__)
    return {}


def calculate_cost_details(
    model: str | None,
    usage_details: dict[str, int] | None,
    prices: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float] | None:
    """토큰 사용량과 모델 단가 테이블로 USD 비용(cost_details)을 계산하는 순수 함수.

    단가가 없거나 null이면 None을 반환합니다.
    """
    if not model or not usage_details or not isinstance(usage_details, Mapping):
        return None

    price_table = load_model_prices() if prices is None else prices
    if not price_table:
        return None

    normalized_model = model.removeprefix("models/")
    entry = price_table.get(model) or price_table.get(normalized_model)
    if not entry or not isinstance(entry, Mapping):
        return None

    input_price = entry.get("input_per_1m_usd")
    output_price = entry.get("output_per_1m_usd")

    input_tokens = int(usage_details.get("input") or 0)
    output_tokens = int(usage_details.get("output") or 0)

    if input_price is None:
        return None
    if output_tokens > 0 and output_price is None:
        return None

    input_cost = round((input_tokens / 1_000_000.0) * float(input_price), 8)
    output_cost = (
        round((output_tokens / 1_000_000.0) * float(output_price), 8)
        if output_price is not None
        else 0.0
    )
    total_cost = round(input_cost + output_cost, 8)
    return {"input": input_cost, "output": output_cost, "total": total_cost}


def _record_trace_usage(
    trace_id: str | None,
    usage_details: dict[str, int] | None,
    model: str | None,
    cost_details: dict[str, float] | None,
) -> None:
    if not trace_id:
        return
    with _trace_usage_lock:
        bucket = _trace_usage_totals.setdefault(
            trace_id,
            {
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "has_cost": False,
                "models": [],
            },
        )
        bucket["total_calls"] += 1
        if usage_details:
            in_tok = int(usage_details.get("input") or 0)
            out_tok = int(usage_details.get("output") or 0)
            tot_tok = int(usage_details.get("total") or (in_tok + out_tok))
            bucket["total_input_tokens"] += in_tok
            bucket["total_output_tokens"] += out_tok
            bucket["total_tokens"] += tot_tok
        if cost_details and "total" in cost_details:
            bucket["total_cost_usd"] = round(bucket["total_cost_usd"] + float(cost_details["total"]), 8)
            bucket["has_cost"] = True
        if model and model not in bucket["models"]:
            bucket["models"].append(model)


def _extract_trace_id_from_observation(observation: Any, client: Any) -> str | None:
    if observation is not None:
        obs_trace_id = getattr(observation, "trace_id", None)
        if isinstance(obs_trace_id, str) and obs_trace_id:
            return obs_trace_id
        otel_span = getattr(observation, "_otel_span", None)
        if otel_span is not None and hasattr(otel_span, "get_span_context"):
            span_ctx = otel_span.get_span_context()
            if getattr(span_ctx, "is_valid", False) and getattr(span_ctx, "trace_id", 0):
                return format(span_ctx.trace_id, "032x")
    if client is not None and hasattr(client, "get_current_trace_id"):
        cur = client.get_current_trace_id()
        if isinstance(cur, str) and cur:
            return cur
    return None


def reset_langfuse_client() -> None:
    """단위 테스트용 클라이언트 상태 초기화 헬퍼."""
    global _client, _client_config_key, _client_init_failed_key
    _client = None
    _client_config_key = None
    _client_init_failed_key = None
    with _trace_usage_lock:
        _trace_usage_totals.clear()


def get_langfuse_client() -> Any | None:
    """설정에 키가 있으면 마스킹과 LANGFUSE_HOST가 적용된 Langfuse 클라이언트를 반환하고, 없으면 None을 반환합니다."""
    global _client, _client_config_key, _client_init_failed_key

    if not settings.LANGFUSE_ENABLED:
        return None

    pub_key = (settings.LANGFUSE_PUBLIC_KEY or "").strip()
    sec_key = (settings.LANGFUSE_SECRET_KEY or "").strip()
    host_url = (settings.LANGFUSE_HOST or "https://cloud.langfuse.com").strip()

    if not pub_key or not sec_key:
        return None

    cfg_key = (pub_key, sec_key, host_url)
    if _client is not None and _client_config_key == cfg_key:
        return _client

    if _client_init_failed_key == cfg_key:
        return None

    try:
        os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] = "false"
        client = Langfuse(
            public_key=pub_key,
            secret_key=sec_key,
            base_url=host_url,
            host=host_url,
            mask=mask_sensitive_data,
        )
        _client = client
        _client_config_key = cfg_key
        _client_init_failed_key = None
        return _client
    except Exception as exc:  # noqa: BLE001
        _client = None
        _client_config_key = None
        _client_init_failed_key = cfg_key
        logger.warning("Langfuse initialization failed (%s); tracing disabled.", type(exc).__name__)
        return None


def get_trace_id_for_analysis(analysis_id: str) -> str:
    """analysis_id를 시드로 결정적 Langfuse trace_id(32자 hex)를 생성합니다."""
    return str(Langfuse.create_trace_id(seed=str(analysis_id)))


def get_langfuse_callback_handler(analysis_id: str | None = None) -> Any | None:
    """LangGraph 실행에 연결할 Langfuse CallbackHandler를 생성합니다."""
    client = get_langfuse_client()
    if client is None:
        return None

    pub_key = (settings.LANGFUSE_PUBLIC_KEY or "").strip()
    try:
        if analysis_id:
            trace_id = get_trace_id_for_analysis(analysis_id)
            return CallbackHandler(
                public_key=pub_key,
                trace_context={"trace_id": trace_id},
            )
        return CallbackHandler(public_key=pub_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse CallbackHandler initialization failed (%s); skipping callback.", type(exc).__name__)
        return None


def build_langgraph_config(analysis_id: str) -> dict[str, Any]:
    """workflow.py의 LangGraph 호출용 config 생성 헬퍼."""
    config: dict[str, Any] = {"configurable": {"thread_id": analysis_id}}
    handler = get_langfuse_callback_handler(analysis_id=analysis_id)
    if handler is not None:
        config["callbacks"] = [handler]
        config["metadata"] = {"langfuse_session_id": str(analysis_id)}
    return config


def _normalize_usage_details(usage: dict[str, Any] | None) -> dict[str, int] | None:
    if not usage or not isinstance(usage, Mapping):
        return None

    details: dict[str, int] = {}
    input_tokens = usage.get("input")
    if input_tokens is None:
        input_tokens = usage.get("prompt_token_count")
    if input_tokens is None:
        input_tokens = usage.get("total_input_tokens")

    output_tokens = usage.get("output")
    if output_tokens is None:
        output_tokens = usage.get("candidates_token_count")
    if output_tokens is None:
        output_tokens = usage.get("total_output_tokens")

    total_tokens = usage.get("total")
    if total_tokens is None:
        total_tokens = usage.get("total_token_count")
    if total_tokens is None:
        total_tokens = usage.get("total_tokens")

    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
        details["input"] = input_tokens
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
        details["output"] = output_tokens
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
        details["total"] = total_tokens

    return details if details else None


def extract_genai_usage(response: Any) -> dict[str, int] | None:
    """google-genai 응답 객체에서 토큰 사용량(usage / usage_metadata)을 추출합니다."""
    if response is None:
        return None
    usage_obj = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
    if usage_obj is None:
        return None

    if isinstance(usage_obj, Mapping):
        return _normalize_usage_details(dict(usage_obj))

    raw = {
        "prompt_token_count": getattr(usage_obj, "total_input_tokens", None)
        if getattr(usage_obj, "total_input_tokens", None) is not None
        else getattr(usage_obj, "prompt_token_count", None),
        "candidates_token_count": getattr(usage_obj, "total_output_tokens", None)
        if getattr(usage_obj, "total_output_tokens", None) is not None
        else getattr(usage_obj, "candidates_token_count", None),
        "total_token_count": getattr(usage_obj, "total_tokens", None)
        if getattr(usage_obj, "total_tokens", None) is not None
        else getattr(usage_obj, "total_token_count", None),
    }
    return _normalize_usage_details(raw)


class _GenerationTraceContext:
    """직접 호출(google-genai)을 Langfuse generation/embedding으로 기록하는 컨텍스트 매니저."""

    def __init__(
        self,
        *,
        name: str,
        model: str | None,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
        as_type: Literal["generation", "embedding"] = "generation",
    ) -> None:
        self.name = name
        self.model = model
        self.input_data = input_data
        self.metadata = dict(metadata or {})
        self.as_type = as_type
        self.start_time = time.perf_counter()
        self._observation: Any = None
        self._trace_id: str | None = None
        self._completed = False

    def __enter__(self) -> "_GenerationTraceContext":
        client = get_langfuse_client()
        if client is not None:
            try:
                self._observation = client.start_observation(
                    name=self.name,
                    as_type=self.as_type,
                    model=self.model,
                    input=self.input_data,
                    metadata=self.metadata if self.metadata else None,
                )
                self._trace_id = _extract_trace_id_from_observation(self._observation, client)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse generation start failed (%s); continuing without tracing.", type(exc).__name__)
                self._observation = None
        return self

    def record_success(
        self,
        *,
        output: Any = None,
        usage: dict[str, Any] | None = None,
        model: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._completed = True
        if self._observation is None:
            return
        try:
            latency_ms = round((time.perf_counter() - self.start_time) * 1000.0, 2)
            meta = dict(self.metadata)
            if extra_metadata:
                meta.update(extra_metadata)
            meta["latency_ms"] = latency_ms
            meta["success"] = True

            resolved_model = model or self.model
            usage_details = _normalize_usage_details(usage)
            cost_details = calculate_cost_details(resolved_model, usage_details)

            update_kwargs: dict[str, Any] = {
                "output": output,
                "level": "DEFAULT",
                "metadata": meta,
            }
            if model:
                update_kwargs["model"] = model
            if usage_details:
                update_kwargs["usage_details"] = usage_details
            if cost_details is not None:
                update_kwargs["cost_details"] = cost_details

            self._observation.update(**update_kwargs)
            _record_trace_usage(self._trace_id, usage_details, resolved_model, cost_details)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse generation update failed (%s); ignoring.", type(exc).__name__)

    def record_error(
        self,
        exc: BaseException,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._completed = True
        if self._observation is None:
            return
        try:
            latency_ms = round((time.perf_counter() - self.start_time) * 1000.0, 2)
            meta = dict(self.metadata)
            if extra_metadata:
                meta.update(extra_metadata)
            meta["latency_ms"] = latency_ms
            meta["success"] = False
            self._observation.update(
                level="ERROR",
                status_message=str(exc) or type(exc).__name__,
                metadata=meta,
            )
        except Exception as update_exc:  # noqa: BLE001
            logger.warning("Langfuse generation error update failed (%s); ignoring.", type(update_exc).__name__)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        if self._observation is not None:
            try:
                if exc_val is not None and not self._completed:
                    self.record_error(exc_val)
                self._observation.end()
            except Exception as end_exc:  # noqa: BLE001
                logger.warning("Langfuse generation end failed (%s); ignoring.", type(end_exc).__name__)
        return False


def trace_generation(
    *,
    name: str,
    model: str | None,
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
    as_type: Literal["generation", "embedding"] = "generation",
) -> _GenerationTraceContext:
    return _GenerationTraceContext(
        name=name,
        model=model,
        input_data=input_data,
        metadata=metadata,
        as_type=as_type,
    )


def trace_embedding(
    *,
    name: str,
    model: str | None,
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
) -> _GenerationTraceContext:
    return _GenerationTraceContext(
        name=name,
        model=model,
        input_data=input_data,
        metadata=metadata,
        as_type="embedding",
    )


def record_report_trace_summary(analysis_id: str, report_id: str) -> None:
    """신고서 확정 시 동일 trace에 report_id와 토큰·호출 합계 metadata를 남깁니다."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        trace_id = get_trace_id_for_analysis(analysis_id)
        with _trace_usage_lock:
            totals = _trace_usage_totals.pop(trace_id, None) or {
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "has_cost": False,
                "models": [],
            }

        summary_meta: dict[str, Any] = {
            "report_id": str(report_id),
            "analysis_id": str(analysis_id),
            "total_input_tokens": totals["total_input_tokens"],
            "total_output_tokens": totals["total_output_tokens"],
            "total_tokens": totals["total_tokens"],
            "total_calls": totals["total_calls"],
            "models": totals["models"],
        }
        if totals.get("has_cost"):
            summary_meta["total_cost_usd"] = totals["total_cost_usd"]

        with propagate_attributes(
            session_id=str(analysis_id),
            metadata={"report_id": str(report_id)},
        ):
            obs = client.start_observation(
                name="report_finalized",
                as_type="span",
                trace_context={"trace_id": trace_id},
                metadata=summary_meta,
                output={"report_id": str(report_id)},
            )
            obs.end()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse report summary failed (%s); ignoring.", type(exc).__name__)


def flush_langfuse() -> None:
    """FastAPI 종료 시 또는 스크립트 종료 시 Langfuse 큐를 flush합니다."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse flush failed (%s).", type(exc).__name__)
