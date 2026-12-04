import logging
import re
from typing import Any

from app.config import settings
from app.db.repository import (
    AnalysisRepository,
    DuplicateNicknameError,
    get_repository_instance,
)
from app.graph.nodes import get_session_dir, safe_delete

logger = logging.getLogger(__name__)

ALLOWED_PROVIDERS = ("kakao", "naver", "dev")
NICKNAME_PATTERN = re.compile(r"^[가-힣a-zA-Z0-9_]+$")


class InvalidNicknameError(ValueError):
    """닉네임 길이 또는 허용 문자 규칙 위반."""


def validate_nickname_format(raw_value: str | None) -> tuple[bool, str, str | None]:
    """닉네임 앞뒤 공백 제거 후 길이(2~16자)와 허용 문자(한글·영문·숫자·밑줄)를 검사합니다.

    Returns:
        (is_valid, cleaned_nickname, error_reason)
    """
    if raw_value is None or not isinstance(raw_value, str):
        return False, "", "닉네임은 2~16자여야 합니다."

    cleaned = raw_value.strip()
    if len(cleaned) < 2 or len(cleaned) > 16:
        return False, cleaned, "닉네임은 공백을 제외한 2~16자여야 합니다."

    if not NICKNAME_PATTERN.match(cleaned):
        return False, cleaned, "닉네임은 한글, 영문, 숫자, 밑줄(_)만 사용할 수 있습니다."

    return True, cleaned, None


def find_or_create(
    provider: str,
    provider_user_id: str,
    repo: AnalysisRepository | None = None,
) -> dict[str, Any]:
    """(provider, provider_user_id)로 사용자를 찾거나 생성하고 last_login_at을 갱신합니다."""
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"허용되지 않는 provider입니다: {provider}")
    if not provider_user_id or not str(provider_user_id).strip():
        raise ValueError("provider_user_id가 비어 있습니다.")

    target_repo = repo or get_repository_instance()
    return target_repo.find_or_create_user(provider, str(provider_user_id).strip())


def get_by_id(
    user_id: str,
    repo: AnalysisRepository | None = None,
) -> dict[str, Any] | None:
    """drive_users.id로 사용자를 조회합니다."""
    if not user_id or not str(user_id).strip():
        return None
    target_repo = repo or get_repository_instance()
    return target_repo.get_user_by_id(str(user_id).strip())


def nickname_available(
    value: str | None,
    repo: AnalysisRepository | None = None,
) -> dict[str, Any]:
    """닉네임 사용 가능 여부(형식 및 중복)를 확인하여 {available, reason}을 반환합니다."""
    is_valid, cleaned, reason = validate_nickname_format(value)
    if not is_valid:
        return {"available": False, "reason": reason}

    target_repo = repo or get_repository_instance()
    if target_repo.is_nickname_taken(cleaned):
        return {"available": False, "reason": "이미 사용 중인 닉네임입니다."}

    return {"available": True, "reason": None}


def set_nickname(
    user_id: str,
    value: str | None,
    repo: AnalysisRepository | None = None,
) -> dict[str, Any]:
    """닉네임 형식을 검증하고 중복이 아니면 사용자의 닉네임을 설정·변경합니다.

    Raises:
        InvalidNicknameError: 길이(2~16) 또는 문자 규칙 위반 시
        DuplicateNicknameError: 이미 사용 중인 닉네임일 때
    """
    is_valid, cleaned, reason = validate_nickname_format(value)
    if not is_valid:
        raise InvalidNicknameError(reason or "유효하지 않은 닉네임입니다.")

    target_repo = repo or get_repository_instance()
    updated = target_repo.set_user_nickname(str(user_id).strip(), cleaned)
    if not updated:
        raise ValueError("사용자를 찾을 수 없습니다.")
    return updated


def delete_user(
    user_id: str,
    repo: AnalysisRepository | None = None,
) -> bool:
    """사용자의 진행 중 세션 임시 폴더를 safe_delete로 정리하고 drive_users 행을 삭제합니다."""
    uid = str(user_id).strip()
    target_repo = repo or get_repository_instance()

    # 1. 진행 중 세션 임시 폴더 및 체크포인트 정리
    analysis_ids = target_repo.list_user_analysis_ids(uid)
    for a_id in analysis_ids:
        session_dir = get_session_dir(a_id)
        if session_dir.exists():
            safe_delete(session_dir, is_dir=True)
        if settings.CHECKPOINTER == "postgres":
            try:
                from app.graph.checkpointer import delete_thread_checkpoints

                delete_thread_checkpoints(a_id)
            except Exception as exc:
                logger.warning(
                    "체크포인트 삭제 실패 (analysis_id=%s, error=%s)",
                    a_id,
                    type(exc).__name__,
                )

    # 2. drive_users 행 삭제 (analyses, reports, feedback은 외래키 cascade로 함께 삭제됨)
    return target_repo.delete_user(uid)
