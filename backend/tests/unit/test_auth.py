import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.auth.jwt import (
    OAUTH_STATE_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    create_session_token,
)
from app.auth.oauth_kakao import (
    KAKAO_TOKEN_URL,
    KAKAO_USER_ME_URL,
)
from app.auth.oauth_naver import (
    NAVER_TOKEN_URL,
    NAVER_USER_ME_URL,
)
from app.auth.providers import set_oauth_http_transport
from app.config import Settings, settings
from app.db.repository import (
    InMemoryAnalysisRepository,
    set_current_now_fn,
    set_repository_instance,
)
from app.graph.checkpointer import reset_memory_checkpointer
from app.main import app
from app.rate_limit import reset_rate_limiter
from app.services.cleanup import reset_cleanup_timer
from app.services.event_manager import event_manager

TEST_JWT_SECRET = "test_only_jwt_secret_key_32_bytes_minimum_value_0123456789"
TEST_FRONT_URL = "http://localhost:5173"
TEST_KAKAO_CLIENT_ID = "test_kakao_rest_api_key_dummy"
TEST_KAKAO_CLIENT_SECRET = "test_kakao_client_secret_dummy"
TEST_KAKAO_REDIRECT_URI = "http://localhost:8000/auth/kakao/callback"
TEST_NAVER_CLIENT_ID = "test_naver_client_id_dummy"
TEST_NAVER_CLIENT_SECRET = "test_naver_client_secret_dummy"
TEST_NAVER_REDIRECT_URI = "http://localhost:8000/auth/naver/callback"


@pytest.fixture(autouse=True)
def setup_auth_test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """모든 테스트를 실제 카카오·네이버·DB 없이 tmp_path와 인메모리 저장소로 격리합니다."""
    session_dir = tmp_path / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_dir))
    monkeypatch.setattr(settings, "APP_ENV", "local")
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")
    monkeypatch.setattr(settings, "FRONT_URL", TEST_FRONT_URL)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "KAKAO_REST_API_KEY", TEST_KAKAO_CLIENT_ID)
    monkeypatch.setattr(settings, "KAKAO_CLIENT_SECRET", TEST_KAKAO_CLIENT_SECRET)
    monkeypatch.setattr(settings, "KAKAO_REDIRECT_URI", TEST_KAKAO_REDIRECT_URI)
    monkeypatch.setattr(settings, "NAVER_CLIENT_ID", TEST_NAVER_CLIENT_ID)
    monkeypatch.setattr(settings, "NAVER_CLIENT_SECRET", TEST_NAVER_CLIENT_SECRET)
    monkeypatch.setattr(settings, "NAVER_REDIRECT_URI", TEST_NAVER_REDIRECT_URI)

    repo = InMemoryAnalysisRepository()
    set_repository_instance(repo)
    set_current_now_fn(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()
    set_oauth_http_transport(None)

    yield repo

    set_oauth_http_transport(None)
    set_current_now_fn(None)
    set_repository_instance(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()


def make_kakao_mock_transport(
    provider_user_id: int | str = 123456789,
    access_token: str = "mock_kakao_access_token_value",
    token_status: int = 200,
    user_status: int = 200,
    raise_timeout: bool = False,
) -> httpx.MockTransport:
    """카카오 토큰 교환 및 사용자 조회 응답을 흉내 내는 MockTransport."""

    def handler(request: httpx.Request) -> httpx.Response:
        if raise_timeout:
            raise httpx.ReadTimeout("Mock provider timeout", request=request)

        url_str = str(request.url)
        if url_str.startswith(KAKAO_TOKEN_URL):
            if token_status != 200:
                return httpx.Response(
                    token_status,
                    json={"error": "invalid_grant", "error_code": "KOE320"},
                )
            return httpx.Response(
                200,
                json={
                    "token_type": "bearer",
                    "access_token": access_token,
                    "expires_in": 21599,
                },
            )
        if url_str.startswith(KAKAO_USER_ME_URL):
            if user_status != 200:
                return httpx.Response(user_status, json={"msg": "unauthorized", "code": -401})
            return httpx.Response(
                200,
                json={
                    "id": provider_user_id,
                    "connected_at": "2026-10-12T00:00:00Z",
                },
            )
        return httpx.Response(404, json={"error": "not_found"})

    return httpx.MockTransport(handler)


def make_naver_mock_transport(
    provider_user_id: str | None = "naver_uid_987654",
    access_token: str = "mock_naver_access_token_value",
    token_status: int = 200,
    token_error_in_200: str | None = None,
    token_error_description: str = "sensitive_error_description_should_not_be_logged",
    user_status: int = 200,
    resultcode: str = "00",
    raise_timeout: bool = False,
    captured_token_requests: list[dict[str, list[str]]] | None = None,
) -> httpx.MockTransport:
    """네이버 토큰 교환 및 프로필 조회(/v1/nid/me) 응답을 흉내 내는 MockTransport."""

    def handler(request: httpx.Request) -> httpx.Response:
        if raise_timeout:
            raise httpx.ReadTimeout("Mock naver timeout", request=request)

        url_str = str(request.url)
        if url_str.startswith(NAVER_TOKEN_URL):
            if captured_token_requests is not None:
                body_str = request.content.decode("utf-8")
                captured_token_requests.append(parse_qs(body_str))

            if token_status != 200:
                return httpx.Response(
                    token_status,
                    json={
                        "error": "invalid_request",
                        "error_description": token_error_description,
                    },
                )
            if token_error_in_200 is not None:
                return httpx.Response(
                    200,
                    json={
                        "error": token_error_in_200,
                        "error_description": token_error_description,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "access_token": access_token,
                    "refresh_token": "mock_refresh_token",
                    "token_type": "bearer",
                    "expires_in": "3600",
                },
            )
        if url_str.startswith(NAVER_USER_ME_URL):
            if user_status != 200:
                return httpx.Response(
                    user_status,
                    json={"resultcode": "024", "message": "Authentication failed"},
                )
            resp_obj = {}
            if provider_user_id is not None:
                resp_obj["id"] = provider_user_id
            return httpx.Response(
                200,
                json={
                    "resultcode": resultcode,
                    "message": "success" if resultcode == "00" else "failure",
                    "response": resp_obj,
                },
            )
        return httpx.Response(404, json={"error": "not_found"})

    return httpx.MockTransport(handler)


def test_auth_jwt_secret_missing_or_short_raises_error():
    """AUTH_JWT_SECRET이 없거나 32자 미만이면 설정 로드에서 오류가 나는지 확인합니다."""
    with pytest.raises((ValidationError, ValueError)):
        Settings(_env_file=None, AUTH_JWT_SECRET="")

    with pytest.raises((ValidationError, ValueError)):
        Settings(_env_file=None, AUTH_JWT_SECRET="short_secret_under_32_chars")

    valid_settings = Settings(_env_file=None, AUTH_JWT_SECRET="a" * 32)
    assert len(valid_settings.require_auth_jwt_secret()) == 32


@pytest.mark.asyncio
async def test_provider_config_lazy_validation(monkeypatch: pytest.MonkeyPatch):
    """카카오 설정만 있고 네이버 설정이 없을 때(또는 반대일 때) 서버 시작은 되고 해당 로그인 엔드포인트 호출 시 오류가 나는지 확인합니다."""
    # 1. 카카오 설정만 있고 네이버 설정이 없는 Settings 인스턴스 생성 성공 확인
    s_kakao_only = Settings(
        _env_file=None,
        AUTH_JWT_SECRET="a" * 32,
        KAKAO_REST_API_KEY="k_id",
        KAKAO_CLIENT_SECRET="k_sec",
        KAKAO_REDIRECT_URI="http://localhost:8000/auth/kakao/callback",
        NAVER_CLIENT_ID="",
        NAVER_CLIENT_SECRET="",
        NAVER_REDIRECT_URI="",
    )
    assert s_kakao_only.require_kakao_oauth_config()[0] == "k_id"
    with pytest.raises(ValueError, match="NAVER_CLIENT_ID"):
        s_kakao_only.require_naver_oauth_config()

    # 2. 네이버 설정만 있고 카카오 설정이 없는 Settings 인스턴스 생성 성공 확인
    s_naver_only = Settings(
        _env_file=None,
        AUTH_JWT_SECRET="a" * 32,
        KAKAO_REST_API_KEY="",
        KAKAO_CLIENT_SECRET="",
        KAKAO_REDIRECT_URI="",
        NAVER_CLIENT_ID="n_id",
        NAVER_CLIENT_SECRET="n_sec",
        NAVER_REDIRECT_URI="http://localhost:8000/auth/naver/callback",
    )
    assert s_naver_only.require_naver_oauth_config()[0] == "n_id"
    with pytest.raises(ValueError, match="KAKAO_REST_API_KEY"):
        s_naver_only.require_kakao_oauth_config()

    # 3. 엔드포인트 호출 시 설정 누락 오류 발생 확인
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(settings, "NAVER_CLIENT_ID", "")
        with pytest.raises(ValueError, match="NAVER_CLIENT_ID"):
            await client.get("/auth/naver/login")

        monkeypatch.setattr(settings, "NAVER_CLIENT_ID", TEST_NAVER_CLIENT_ID)
        monkeypatch.setattr(settings, "KAKAO_REST_API_KEY", "")
        with pytest.raises(ValueError, match="KAKAO_REST_API_KEY"):
            await client.get("/auth/kakao/login")


@pytest.mark.asyncio
async def test_kakao_login_sets_state_cookie_and_redirects(monkeypatch: pytest.MonkeyPatch):
    """GET /auth/kakao/login 호출 시 sd_oauth_state 쿠키 속성과 인가 주소 302 리다이렉트를 검증합니다."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. local 환경
        resp = await client.get("/auth/kakao/login", follow_redirects=False)
        assert resp.status_code == 302
        location = resp.headers["location"]
        assert location.startswith("https://kauth.kakao.com/oauth/authorize?")
        assert f"client_id={TEST_KAKAO_CLIENT_ID}" in location
        assert "response_type=code" in location
        assert "state=" in location

        set_cookie_header = resp.headers.get("set-cookie", "")
        assert OAUTH_STATE_COOKIE_NAME in set_cookie_header
        assert "HttpOnly" in set_cookie_header
        assert "SameSite=lax" in set_cookie_header
        assert "Max-Age=300" in set_cookie_header
        assert "Secure" not in set_cookie_header

        # 2. production 환경에서는 Secure 포함
        monkeypatch.setattr(settings, "APP_ENV", "production")
        resp_prod = await client.get("/auth/kakao/login", follow_redirects=False)
        assert resp_prod.status_code == 302
        set_cookie_prod = resp_prod.headers.get("set-cookie", "")
        assert "Secure" in set_cookie_prod


@pytest.mark.asyncio
async def test_kakao_callback_state_errors_and_provider_failures():
    """카카오 콜백에서 state 불일치(302 ?error=state), state 누락(302 ?error=state), code 누락(302 ?error=code), 동의 취소(cancelled), 타임아웃(provider)을 검증합니다."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. state 불일치 -> 302 /login?error=state + 쿠키 삭제
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "expected_state_value")
        resp_mismatch = await client.get(
            "/auth/kakao/callback",
            params={"code": "dummy_code", "state": "wrong_state_value"},
            follow_redirects=False,
        )
        assert resp_mismatch.status_code == 302
        assert resp_mismatch.headers["location"] == f"{TEST_FRONT_URL}/login?error=state"
        assert "Max-Age=0" in resp_mismatch.headers.get("set-cookie", "")

        # 2. state 누락 (쿼리 state 없음) -> 302 /login?error=state
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "expected_state_value")
        resp_missing_query = await client.get(
            "/auth/kakao/callback",
            params={"code": "dummy_code"},
            follow_redirects=False,
        )
        assert resp_missing_query.status_code == 302
        assert resp_missing_query.headers["location"] == f"{TEST_FRONT_URL}/login?error=state"
        assert "Max-Age=0" in resp_missing_query.headers.get("set-cookie", "")

        # 3. state 쿠키 누락 -> 302 /login?error=state
        client.cookies.clear()
        resp_missing_cookie = await client.get(
            "/auth/kakao/callback",
            params={"code": "dummy_code", "state": "some_state"},
            follow_redirects=False,
        )
        assert resp_missing_cookie.status_code == 302
        assert resp_missing_cookie.headers["location"] == f"{TEST_FRONT_URL}/login?error=state"
        assert "Max-Age=0" in resp_missing_cookie.headers.get("set-cookie", "")

        # 4. code 누락 -> 302 /login?error=code
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "valid_state_for_code_test")
        resp_missing_code = await client.get(
            "/auth/kakao/callback",
            params={"state": "valid_state_for_code_test"},
            follow_redirects=False,
        )
        assert resp_missing_code.status_code == 302
        assert resp_missing_code.headers["location"] == f"{TEST_FRONT_URL}/login?error=code"
        assert "Max-Age=0" in resp_missing_code.headers.get("set-cookie", "")

        # 4. error=access_denied -> FRONT_URL/login?error=cancelled
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_for_cancel")
        resp_cancel = await client.get(
            "/auth/kakao/callback",
            params={"error": "access_denied", "state": "state_for_cancel"},
            follow_redirects=False,
        )
        assert resp_cancel.status_code == 302
        assert resp_cancel.headers["location"] == f"{TEST_FRONT_URL}/login?error=cancelled"
        assert "Max-Age=0" in resp_cancel.headers.get("set-cookie", "")

        # 5. 제공자 타임아웃 -> FRONT_URL/login?error=provider
        set_oauth_http_transport(make_kakao_mock_transport(raise_timeout=True))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "valid_state_timeout")
        resp_timeout = await client.get(
            "/auth/kakao/callback",
            params={"code": "valid_code", "state": "valid_state_timeout"},
            follow_redirects=False,
        )
        assert resp_timeout.status_code == 302
        assert resp_timeout.headers["location"] == f"{TEST_FRONT_URL}/login?error=provider"
        assert "Max-Age=0" in resp_timeout.headers.get("set-cookie", "")


@pytest.mark.asyncio
async def test_first_and_second_login_and_cookie_attributes(
    setup_auth_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    """첫 로그인(행 생성 + sd_session 쿠키 + /onboarding/nickname), 두 번째 로그인(같은 id + now 기반 last_login_at 갱신),
    닉네임 설정 후 로그인(FRONT_URL/), production 쿠키 Secure 속성을 검증합니다.
    """
    repo = setup_auth_test_env
    t1 = datetime(2026, 10, 13, 1, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 13, 1, 0, 10, tzinfo=timezone.utc)
    current_time = [t1]
    repo.set_now_fn(lambda: current_time[0])

    set_oauth_http_transport(make_kakao_mock_transport(provider_user_id=777888999))
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 첫 로그인 (시각 t1)
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_login_1")
        resp1 = await client.get(
            "/auth/kakao/callback",
            params={"code": "code_1", "state": "state_login_1"},
            follow_redirects=False,
        )
        assert resp1.status_code == 302
        assert resp1.headers["location"] == f"{TEST_FRONT_URL}/onboarding/nickname"

        set_cookie_headers = resp1.headers.get_list("set-cookie")
        session_cookie_str = next(h for h in set_cookie_headers if SESSION_COOKIE_NAME in h)
        assert "HttpOnly" in session_cookie_str
        assert "SameSite=lax" in session_cookie_str
        assert "Max-Age" not in session_cookie_str
        assert "Expires" not in session_cookie_str
        assert "Secure" not in session_cookie_str

        assert len(repo.users) == 1
        user1 = next(iter(repo.users.values()))
        user1_id = user1["id"]
        first_login_at = user1["last_login_at"]
        assert first_login_at == t1.isoformat()
        assert user1["provider"] == "kakao"
        assert user1["provider_user_id"] == "777888999"
        assert user1["nickname"] is None
        assert "access_token" not in user1

        # 2. 두 번째 로그인 (시각 t2 -> 같은 id, last_login_at이 t2로 갱신됨)
        current_time[0] = t2
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_login_2")
        resp2 = await client.get(
            "/auth/kakao/callback",
            params={"code": "code_2", "state": "state_login_2"},
            follow_redirects=False,
        )
        assert resp2.status_code == 302
        assert resp2.headers["location"] == f"{TEST_FRONT_URL}/onboarding/nickname"
        assert len(repo.users) == 1
        user2 = repo.get_user_by_id(user1_id)
        assert user2 is not None
        assert user2["id"] == user1_id
        assert user2["last_login_at"] == t2.isoformat()
        assert user2["last_login_at"] > first_login_at

        # 3. 닉네임 설정 후 로그인 -> FRONT_URL/ 로 리다이렉트 & production Secure 확인
        repo.set_user_nickname(user1_id, "안전드라이버")
        monkeypatch.setattr(settings, "APP_ENV", "production")
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_login_3")
        resp3 = await client.get(
            "/auth/kakao/callback",
            params={"code": "code_3", "state": "state_login_3"},
            follow_redirects=False,
        )
        assert resp3.status_code == 302
        assert resp3.headers["location"] == f"{TEST_FRONT_URL}/"
        session_cookie_prod = next(
            h for h in resp3.headers.get_list("set-cookie") if SESSION_COOKIE_NAME in h
        )
        assert "Secure" in session_cookie_prod


@pytest.mark.asyncio
async def test_naver_login_and_callback_flow(
    setup_auth_test_env: InMemoryAnalysisRepository,
):
    """네이버 로그인 리다이렉트, state 검증(불일치·누락 400), error=access_denied, 타임아웃,
    첫/두 번째 로그인, 토큰 요청에 state 파라미터가 실제로 포함되는지 검증합니다.
    """
    repo = setup_auth_test_env
    t1 = datetime(2026, 10, 13, 2, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 13, 2, 5, 0, tzinfo=timezone.utc)
    current_time = [t1]
    repo.set_now_fn(lambda: current_time[0])

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. GET /auth/naver/login -> 302 + sd_oauth_state 쿠키
        r_login = await client.get("/auth/naver/login", follow_redirects=False)
        assert r_login.status_code == 302
        loc = r_login.headers["location"]
        assert loc.startswith("https://nid.naver.com/oauth2.0/authorize?")
        assert f"client_id={TEST_NAVER_CLIENT_ID}" in loc
        assert "response_type=code" in loc
        assert "state=" in loc
        assert OAUTH_STATE_COOKIE_NAME in r_login.headers.get("set-cookie", "")

        # 2. state 불일치 -> 302 + 쿠키 삭제
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_expected_state")
        r_mismatch = await client.get(
            "/auth/naver/callback",
            params={"code": "n_code", "state": "naver_wrong_state"},
            follow_redirects=False,
        )
        assert r_mismatch.status_code == 302
        assert r_mismatch.headers["location"] == f"{TEST_FRONT_URL}/login?error=state"
        assert "Max-Age=0" in r_mismatch.headers.get("set-cookie", "")

        # 3. state 누락 -> 302
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_expected_state")
        r_missing_state = await client.get(
            "/auth/naver/callback",
            params={"code": "n_code"},
            follow_redirects=False,
        )
        assert r_missing_state.status_code == 302
        assert r_missing_state.headers["location"] == f"{TEST_FRONT_URL}/login?error=state"
        assert "Max-Age=0" in r_missing_state.headers.get("set-cookie", "")

        # 4. error=access_denied -> /login?error=cancelled
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_cancel_state")
        r_cancel = await client.get(
            "/auth/naver/callback",
            params={"error": "access_denied", "state": "naver_cancel_state"},
            follow_redirects=False,
        )
        assert r_cancel.status_code == 302
        assert r_cancel.headers["location"] == f"{TEST_FRONT_URL}/login?error=cancelled"

        # 5. 타임아웃 -> /login?error=provider
        set_oauth_http_transport(make_naver_mock_transport(raise_timeout=True))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_timeout_state")
        r_timeout = await client.get(
            "/auth/naver/callback",
            params={"code": "n_code", "state": "naver_timeout_state"},
            follow_redirects=False,
        )
        assert r_timeout.status_code == 302
        assert r_timeout.headers["location"] == f"{TEST_FRONT_URL}/login?error=provider"

        # 6. 첫 로그인 성공 + 토큰 요청 본문에 state가 실제로 들어가는지 확인
        captured_reqs: list[dict[str, list[str]]] = []
        set_oauth_http_transport(
            make_naver_mock_transport(
                provider_user_id="naver_member_001",
                captured_token_requests=captured_reqs,
            )
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_valid_state_1")
        r_ok1 = await client.get(
            "/auth/naver/callback",
            params={"code": "naver_code_1", "state": "naver_valid_state_1"},
            follow_redirects=False,
        )
        assert r_ok1.status_code == 302
        assert r_ok1.headers["location"] == f"{TEST_FRONT_URL}/onboarding/nickname"
        assert len(captured_reqs) == 1
        assert captured_reqs[0].get("grant_type") == ["authorization_code"]
        assert captured_reqs[0].get("state") == ["naver_valid_state_1"]
        assert captured_reqs[0].get("code") == ["naver_code_1"]

        assert len(repo.users) == 1
        naver_user = next(iter(repo.users.values()))
        assert naver_user["provider"] == "naver"
        assert naver_user["provider_user_id"] == "naver_member_001"
        assert naver_user["last_login_at"] == t1.isoformat()

        # 7. 두 번째 로그인 -> 같은 id, last_login_at 갱신
        current_time[0] = t2
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "naver_valid_state_2")
        r_ok2 = await client.get(
            "/auth/naver/callback",
            params={"code": "naver_code_2", "state": "naver_valid_state_2"},
            follow_redirects=False,
        )
        assert r_ok2.status_code == 302
        assert len(repo.users) == 1
        naver_user_after = repo.get_user_by_id(naver_user["id"])
        assert naver_user_after is not None
        assert naver_user_after["id"] == naver_user["id"]
        assert naver_user_after["last_login_at"] == t2.isoformat()


@pytest.mark.asyncio
async def test_naver_specific_error_responses():
    """네이버 특유 오류(HTTP 200 본문 error, resultcode != '00', response.id 누락)를 모두 provider 오류로 처리하는지 검증합니다."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. HTTP 200인데 본문에 error가 있는 토큰 응답 -> /login?error=provider
        set_oauth_http_transport(
            make_naver_mock_transport(token_error_in_200="invalid_request")
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "st_err_200")
        r_err_200 = await client.get(
            "/auth/naver/callback",
            params={"code": "code_a", "state": "st_err_200"},
            follow_redirects=False,
        )
        assert r_err_200.status_code == 302
        assert r_err_200.headers["location"] == f"{TEST_FRONT_URL}/login?error=provider"

        # 2. /v1/nid/me의 resultcode가 "00"이 아님 -> /login?error=provider
        set_oauth_http_transport(make_naver_mock_transport(resultcode="024"))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "st_bad_rc")
        r_bad_rc = await client.get(
            "/auth/naver/callback",
            params={"code": "code_b", "state": "st_bad_rc"},
            follow_redirects=False,
        )
        assert r_bad_rc.status_code == 302
        assert r_bad_rc.headers["location"] == f"{TEST_FRONT_URL}/login?error=provider"

        # 3. /v1/nid/me에 response.id 누락 -> /login?error=provider
        set_oauth_http_transport(make_naver_mock_transport(provider_user_id=None))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "st_no_id")
        r_no_id = await client.get(
            "/auth/naver/callback",
            params={"code": "code_c", "state": "st_no_id"},
            follow_redirects=False,
        )
        assert r_no_id.status_code == 302
        assert r_no_id.headers["location"] == f"{TEST_FRONT_URL}/login?error=provider"


@pytest.mark.asyncio
async def test_same_provider_user_id_creates_separate_users_for_kakao_and_naver(
    setup_auth_test_env: InMemoryAnalysisRepository,
):
    """같은 provider_user_id 문자열이라도 kakao와 naver는 서로 다른 drive_users 행으로 생성되는지 확인합니다 (SPEC 11-5)."""
    repo = setup_auth_test_env
    shared_external_id = "999888777"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 카카오 로그인
        set_oauth_http_transport(make_kakao_mock_transport(provider_user_id=shared_external_id))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "st_kakao")
        r_kakao = await client.get(
            "/auth/kakao/callback",
            params={"code": "k_code", "state": "st_kakao"},
            follow_redirects=False,
        )
        assert r_kakao.status_code == 302

        # 2. 네이버 로그인 (같은 provider_user_id)
        set_oauth_http_transport(make_naver_mock_transport(provider_user_id=shared_external_id))
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "st_naver")
        r_naver = await client.get(
            "/auth/naver/callback",
            params={"code": "n_code", "state": "st_naver"},
            follow_redirects=False,
        )
        assert r_naver.status_code == 302

        assert len(repo.users) == 2
        users_by_provider = {u["provider"]: u for u in repo.users.values()}
        assert set(users_by_provider.keys()) == {"kakao", "naver"}
        assert users_by_provider["kakao"]["provider_user_id"] == shared_external_id
        assert users_by_provider["naver"]["provider_user_id"] == shared_external_id
        assert users_by_provider["kakao"]["id"] != users_by_provider["naver"]["id"]


@pytest.mark.asyncio
async def test_invalid_tokens_and_withdrawn_user_token(
    setup_auth_test_env: InMemoryAnalysisRepository,
):
    """만료 토큰, 다른 키로 서명한 토큰, iss가 다른 토큰, 깨진 토큰, 탈퇴한 사용자의 토큰 모두 401인지 확인합니다."""
    repo = setup_auth_test_env
    user = repo.find_or_create_user("kakao", "user_token_test")
    user_id = user["id"]

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 정상 토큰 -> 200
        valid_token = create_session_token(user_id)
        client.cookies.set(SESSION_COOKIE_NAME, valid_token)
        r_ok = await client.get("/me")
        assert r_ok.status_code == 200
        assert r_ok.json()["id"] == user_id
        # (a) get_me 응답에 token 키가 없다
        assert "token" not in r_ok.json()

        # (b) Bearer 헤더만으로는 401이다 (쿠키 없는 경우 거부)
        client.cookies.clear()
        r_bearer = await client.get("/me", headers={"Authorization": f"Bearer {valid_token}"})
        assert r_bearer.status_code == 401
        assert r_bearer.json()["error"]["code"] == "UNAUTHORIZED"

        # 2. 만료 토큰 -> 401
        expired_token = create_session_token(user_id, expires_delta_seconds=-60)
        client.cookies.set(SESSION_COOKIE_NAME, expired_token)
        r_exp = await client.get("/me")
        assert r_exp.status_code == 401

        # 3. 다른 키로 서명한 토큰 -> 401
        wrong_key_token = create_session_token(
            user_id,
            secret="another_different_secret_key_that_is_32_bytes_long_9999",
        )
        client.cookies.set(SESSION_COOKIE_NAME, wrong_key_token)
        r_wrong_key = await client.get("/me")
        assert r_wrong_key.status_code == 401

        # 4. iss가 다른 토큰 -> 401
        wrong_iss_token = create_session_token(user_id, issuer="other_service")
        client.cookies.set(SESSION_COOKIE_NAME, wrong_iss_token)
        r_wrong_iss = await client.get("/me")
        assert r_wrong_iss.status_code == 401

        # 5. 형식이 깨진 토큰 -> 401
        client.cookies.set(SESSION_COOKIE_NAME, "broken.jwt.token.format")
        r_broken = await client.get("/me")
        assert r_broken.status_code == 401

        # 6. 탈퇴한 사용자의 토큰 -> 401
        client.cookies.set(SESSION_COOKIE_NAME, valid_token)
        del_resp = await client.delete("/me", headers={"Origin": TEST_FRONT_URL})
        assert del_resp.status_code == 200
        client.cookies.set(SESSION_COOKIE_NAME, valid_token)
        r_deleted = await client.get("/me")
        assert r_deleted.status_code == 401


@pytest.mark.asyncio
async def test_origin_csrf_verification(
    setup_auth_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    """Origin이 다른 POST/PUT/DELETE는 403, production에서 Origin 없음은 403인지 확인합니다."""
    repo = setup_auth_test_env
    user = repo.find_or_create_user("kakao", "csrf_user")
    token = create_session_token(user["id"])

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        client.cookies.set(SESSION_COOKIE_NAME, token)

        # 1. Origin이 다른 POST -> 403
        r_evil_post = await client.post(
            "/auth/logout",
            headers={"Origin": "https://evil.example.com"},
        )
        assert r_evil_post.status_code == 403

        # 2. Origin이 다른 PUT -> 403
        r_evil_put = await client.put(
            "/me/nickname",
            json={"nickname": "홍길동"},
            headers={"Origin": "https://evil.example.com"},
        )
        assert r_evil_put.status_code == 403

        # 3. Origin이 다른 DELETE -> 403
        r_evil_del = await client.delete(
            "/me",
            headers={"Origin": "https://evil.example.com"},
        )
        assert r_evil_del.status_code == 403

        # 4. production에서 Origin 없음 -> 403
        monkeypatch.setattr(settings, "APP_ENV", "production")
        r_prod_no_origin = await client.post("/auth/logout")
        assert r_prod_no_origin.status_code == 403

        # 5. production에서 올바른 Origin(FRONT_URL) -> 200
        r_prod_ok = await client.post(
            "/auth/logout",
            headers={"Origin": TEST_FRONT_URL},
        )
        assert r_prod_ok.status_code == 200


@pytest.mark.asyncio
async def test_x_dev_user_in_local_and_production(monkeypatch: pytest.MonkeyPatch):
    """production에서 X-Dev-User는 401, local에서 X-Dev-User 'dev1' 두 번 호출 시 같은 drive_users id를 반환합니다."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(settings, "APP_ENV", "local")
        r1 = await client.get("/me", headers={"X-Dev-User": "dev1"})
        assert r1.status_code == 200
        r2 = await client.get("/me", headers={"X-Dev-User": "dev1"})
        assert r2.status_code == 200
        assert r1.json()["id"] == r2.json()["id"]
        assert r1.json()["provider"] == "dev"

        monkeypatch.setattr(settings, "APP_ENV", "production")
        r_prod = await client.get("/me", headers={"X-Dev-User": "dev1"})
        assert r_prod.status_code == 401


@pytest.mark.asyncio
async def test_nickname_rules_duplicate_and_strict_body_key(
    setup_auth_test_env: InMemoryAnalysisRepository,
):
    """닉네임 검증(1자, 17자, 공백만, 금지 문자 -> 거절, 중복 -> 409, value 키만 보내면 -> 400)을 확인합니다."""
    repo = setup_auth_test_env
    user_a = repo.find_or_create_user("kakao", "nick_user_a")
    user_b = repo.find_or_create_user("kakao", "nick_user_b")
    token_a = create_session_token(user_a["id"])
    token_b = create_session_token(user_b["id"])

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        client.cookies.set(SESSION_COOKIE_NAME, token_a)

        # value 키만 보내거나 허용되지 않은 키를 보내면 400 (T11 정리 3-c)
        put_value_only = await client.put("/me/nickname", json={"value": "안전운전_123"})
        assert put_value_only.status_code == 400

        put_extra_key = await client.put(
            "/me/nickname",
            json={"nickname": "안전운전_123", "value": "안전운전_123"},
        )
        assert put_extra_key.status_code == 400

        invalid_cases = [
            "가",  # 1자
            "가" * 17,  # 17자
            "    ",  # 공백만
            "  a  ",  # 앞뒤 공백 제거 후 1자
            "홍길동!",  # 특수문자
            "홍 길 동",  # 중간 공백
            "user-name",  # 하이픈 금지(밑줄만 허용)
        ]
        for bad_nick in invalid_cases:
            chk = await client.get("/me/nickname/check", params={"value": bad_nick})
            assert chk.status_code == 200
            assert chk.json()["available"] is False
            assert chk.json()["reason"] is not None

            put_resp = await client.put("/me/nickname", json={"nickname": bad_nick})
            assert put_resp.status_code == 400

        # 유효한 닉네임 (앞뒤 공백 제거 후 저장)
        chk_ok = await client.get("/me/nickname/check", params={"value": "  안전운전_123  "})
        assert chk_ok.status_code == 200
        assert chk_ok.json() == {"available": True, "reason": None}

        put_ok = await client.put("/me/nickname", json={"nickname": "  안전운전_123  "})
        assert put_ok.status_code == 200
        assert put_ok.json()["nickname"] == "안전운전_123"

        # 다른 사용자(user_b)가 같은 닉네임 중복 시도 -> check available=False, PUT 409
        client.cookies.set(SESSION_COOKIE_NAME, token_b)
        chk_dup = await client.get("/me/nickname/check", params={"value": "안전운전_123"})
        assert chk_dup.status_code == 200
        assert chk_dup.json()["available"] is False

        put_dup = await client.put("/me/nickname", json={"nickname": "안전운전_123"})
        assert put_dup.status_code == 409
        assert put_dup.json()["error"]["code"] == "DUPLICATE_NICKNAME"


@pytest.mark.asyncio
async def test_user_content_isolation_and_delete_me_cascade_and_checkpoint_warning(
    setup_auth_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """사용자 A의 쿠키로 만든 분석을 사용자 B 쿠키로 조회하면 404이며,
    A가 DELETE /me 하면 체크포인트 삭제가 실패하더라도 경고 로그(analysis_id, 예외 클래스 이름)를 남기고
    탈퇴는 성공하여 A의 분석·신고·세션 임시 폴더가 사라지고 B 것은 남는지 확인합니다.
    """
    repo = setup_auth_test_env
    user_a = repo.find_or_create_user("kakao", "isolation_user_a")
    user_b = repo.find_or_create_user("kakao", "isolation_user_b")
    token_a = create_session_token(user_a["id"])
    token_b = create_session_token(user_b["id"])

    analysis_a_id = "11111111-1111-1111-1111-111111111111"
    analysis_b_id = "22222222-2222-2222-2222-222222222222"
    report_a_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    report_b_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

    repo.create_analysis(
        {
            "id": analysis_a_id,
            "user_id": user_a["id"],
            "violation_type": "center_line",
            "status": "completed",
        }
    )
    repo.create_report(
        {
            "id": report_a_id,
            "analysis_id": analysis_a_id,
            "user_id": user_a["id"],
            "draft": {"title": "A 제목", "body": "A 본문"},
            "final": {"title": "A 제목", "body": "A 본문"},
        }
    )

    repo.create_analysis(
        {
            "id": analysis_b_id,
            "user_id": user_b["id"],
            "violation_type": "lane_change",
            "status": "completed",
        }
    )
    repo.create_report(
        {
            "id": report_b_id,
            "analysis_id": analysis_b_id,
            "user_id": user_b["id"],
            "draft": {"title": "B 제목", "body": "B 본문"},
            "final": {"title": "B 제목", "body": "B 본문"},
        }
    )

    session_base = Path(settings.SESSION_TMP_DIR)
    session_dir_a = session_base / analysis_a_id
    session_dir_b = session_base / analysis_b_id
    session_dir_a.mkdir(parents=True, exist_ok=True)
    (session_dir_a / "frame_000.jpg").write_bytes(b"dummy_a")
    session_dir_b.mkdir(parents=True, exist_ok=True)
    (session_dir_b / "frame_000.jpg").write_bytes(b"dummy_b")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 사용자 B 쿠키로 사용자 A의 분석 조회 -> 404
        client.cookies.set(SESSION_COOKIE_NAME, token_b)
        r_forbidden = await client.get(f"/analyses/{analysis_a_id}")
        assert r_forbidden.status_code == 404

        # 2. 사용자 A 쿠키로 본인 분석 조회 -> 200
        client.cookies.set(SESSION_COOKIE_NAME, token_a)
        r_own = await client.get(f"/analyses/{analysis_a_id}")
        assert r_own.status_code == 200

        # 3. 사용자 A가 DELETE /me 호출 (체크포인트 삭제 예외 시 경고 로그 + 탈퇴 성공 검증)
        monkeypatch.setattr(settings, "CHECKPOINTER", "postgres")
        caplog.set_level(logging.WARNING, logger="app")
        with patch(
            "app.graph.checkpointer.delete_thread_checkpoints",
            side_effect=RuntimeError("mock checkpoint db failure"),
        ):
            r_del_a = await client.delete("/me", headers={"Origin": TEST_FRONT_URL})

        assert r_del_a.status_code == 200
        assert "Max-Age=0" in r_del_a.headers.get("set-cookie", "")
        assert analysis_a_id in caplog.text
        assert "RuntimeError" in caplog.text
        monkeypatch.setattr(settings, "CHECKPOINTER", "memory")

        # 4. A의 사용자·분석·신고·세션 폴더는 모두 삭제되고 B 것은 남아 있는지 확인
        assert repo.get_user_by_id(user_a["id"]) is None
        assert repo.get_analysis(analysis_a_id) is None
        assert repo.get_report(report_a_id) is None
        assert not session_dir_a.exists()

        assert repo.get_user_by_id(user_b["id"]) is not None
        assert repo.get_analysis(analysis_b_id) is not None
        assert repo.get_report(report_b_id) is not None
        assert session_dir_b.exists()

        client.cookies.set(SESSION_COOKIE_NAME, token_b)
        r_b_analysis = await client.get(f"/analyses/{analysis_b_id}")
        assert r_b_analysis.status_code == 200
        r_b_reports = await client.get("/reports")
        assert r_b_reports.status_code == 200
        assert r_b_reports.json()["total"] == 1
        assert r_b_reports.json()["items"][0]["id"] == report_b_id


@pytest.mark.asyncio
async def test_code_and_access_token_never_logged(caplog: pytest.LogCaptureFixture):
    """카카오와 네이버 모두 성공 및 실패 콜백 시 로그에 code, access_token, error_description 값이 찍히지 않는지 확인합니다."""
    secret_code = "SUPER_SECRET_OAUTH_AUTH_CODE_998877"
    secret_access_token = "SUPER_SECRET_PROVIDER_ACCESS_TOKEN_112233"
    secret_error_desc = "SUPER_SECRET_NAVER_ERROR_DESCRIPTION_445566"

    caplog.set_level(logging.DEBUG, logger="app")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 카카오 정상 콜백
        set_oauth_http_transport(
            make_kakao_mock_transport(
                provider_user_id=555666,
                access_token=secret_access_token,
            )
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_log_check_1")
        r_ok = await client.get(
            "/auth/kakao/callback",
            params={"code": secret_code, "state": "state_log_check_1"},
            follow_redirects=False,
        )
        assert r_ok.status_code == 302

        # 2. 카카오 토큰 교환 실패(400) 콜백
        set_oauth_http_transport(
            make_kakao_mock_transport(
                access_token=secret_access_token,
                token_status=400,
            )
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_log_check_2")
        r_fail_kakao = await client.get(
            "/auth/kakao/callback",
            params={"code": secret_code, "state": "state_log_check_2"},
            follow_redirects=False,
        )
        assert r_fail_kakao.status_code == 302

        # 3. 네이버 정상 콜백
        set_oauth_http_transport(
            make_naver_mock_transport(
                provider_user_id="naver_log_user",
                access_token=secret_access_token,
            )
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_log_check_3")
        r_ok_naver = await client.get(
            "/auth/naver/callback",
            params={"code": secret_code, "state": "state_log_check_3"},
            follow_redirects=False,
        )
        assert r_ok_naver.status_code == 302

        # 4. 네이버 HTTP 200 error 응답 콜백
        set_oauth_http_transport(
            make_naver_mock_transport(
                access_token=secret_access_token,
                token_error_in_200="invalid_request",
                token_error_description=secret_error_desc,
            )
        )
        client.cookies.set(OAUTH_STATE_COOKIE_NAME, "state_log_check_4")
        r_fail_naver = await client.get(
            "/auth/naver/callback",
            params={"code": secret_code, "state": "state_log_check_4"},
            follow_redirects=False,
        )
        assert r_fail_naver.status_code == 302

    assert len(caplog.records) > 0
    assert secret_code not in caplog.text
    assert secret_access_token not in caplog.text
    assert secret_error_desc not in caplog.text
