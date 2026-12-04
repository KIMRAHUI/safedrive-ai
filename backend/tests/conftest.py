import os
from collections.abc import Iterator

# 테스트가 개발자 .env에 좌우되지 않고 .env 없는 CI 환경에서도 동작하도록
# app.config.settings 로드 전에 테스트 전용 더미 환경 변수를 고정합니다.
_TEST_ENV_DEFAULTS = {
    "APP_ENV": "test",
    "AUTH_JWT_SECRET": "test-only-jwt-secret-key-at-least-32-chars",
    "CHECKPOINTER": "memory",
    "DATABASE_URL": "postgresql://postgres:postgres@127.0.0.1:1/postgres?connect_timeout=1",
    "GEMINI_VIDEO_MODEL": "gemini-3.8-flash",
    "GEMINI_EMBED_MODEL": "gemini-embedding-2",
    "GEMINI_TEXT_MODEL": "gemini-3.5-flash-lite",
    "GEMINI_JUDGE_MODEL": "gemini-3.5-flash-lite",
}
# Set SAFEDRIVE_INTEGRATION=1 to skip dummy overrides and use real DB/.env settings.
if os.environ.get("SAFEDRIVE_INTEGRATION") != "1":
    for _k, _v in _TEST_ENV_DEFAULTS.items():
        os.environ[_k] = _v

import pytest  # noqa: E402

from app.config import settings  # noqa: E402
from app.observability import reset_langfuse_client  # noqa: E402


@pytest.fixture(autouse=True)
def _disable_langfuse_in_unit_tests(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """단위 테스트 실행 시 기본적으로 LANGFUSE_ENABLED=False로 두어 외부 네트워크 전송을 막습니다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", False)
    reset_langfuse_client()
    yield
    reset_langfuse_client()
