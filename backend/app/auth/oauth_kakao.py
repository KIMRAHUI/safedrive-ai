import logging
from urllib.parse import urlencode

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Kakao Login REST API Official Endpoints
# Docs: https://developers.kakao.com/docs/latest/ko/kakaologin/rest-api
KAKAO_AUTHORIZE_URL = "https://kauth.kakao.com/oauth/authorize"
KAKAO_TOKEN_URL = "https://kauth.kakao.com/oauth/token"
KAKAO_USER_ME_URL = "https://kapi.kakao.com/v2/user/me"
OAUTH_TIMEOUT_SECONDS = 10.0

_CUSTOM_HTTP_TRANSPORT: httpx.AsyncBaseTransport | None = None


def set_oauth_http_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """테스트에서 httpx.MockTransport 등을 주입하기 위한 설정 함수."""
    global _CUSTOM_HTTP_TRANSPORT
    _CUSTOM_HTTP_TRANSPORT = transport


def get_oauth_http_client() -> httpx.AsyncClient:
    """10초 타임아웃이 설정된 OAuth 전용 httpx.AsyncClient를 생성합니다."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(OAUTH_TIMEOUT_SECONDS),
        transport=_CUSTOM_HTTP_TRANSPORT,
    )


class OAuthProviderError(Exception):
    """OAuth 제공자 통신 실패 또는 응답 오류."""


def build_kakao_authorize_url(state: str) -> str:
    """카카오 인가 코드 요청 URL을 생성합니다 (SPEC 11-2)."""
    if not state or not state.strip():
        raise ValueError("OAuth state 값이 필요합니다.")
    client_id, _, redirect_uri = settings.require_kakao_oauth_config()
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state.strip(),
    }
    return f"{KAKAO_AUTHORIZE_URL}?{urlencode(params)}"


async def exchange_kakao_code_for_token(
    code: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """인가 코드를 카카오 토큰 엔드포인트로 보내 access_token을 교환합니다.

    주의: code 및 발급된 access_token 값은 절대 로그나 저장소에 남기지 않습니다.
    """
    if not code or not code.strip():
        raise OAuthProviderError("인가 코드가 비어 있습니다.")

    client_id, client_secret, redirect_uri = settings.require_kakao_oauth_config()
    form_data = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "code": code.strip(),
    }
    headers = {
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    }

    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        resp = await http_client.post(KAKAO_TOKEN_URL, data=form_data, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning("Kakao token exchange timed out (timeout=%ss)", OAUTH_TIMEOUT_SECONDS)
        raise OAuthProviderError("카카오 토큰 교환 요청 시간이 초과되었습니다.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Kakao token exchange HTTP error: %s", type(exc).__name__)
        raise OAuthProviderError("카카오 토큰 교환 중 네트워크 오류가 발생했습니다.") from exc
    finally:
        if owns_client:
            await http_client.aclose()

    if resp.status_code != 200:
        err_code = "unknown"
        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                err_code = str(err_json.get("error_code") or err_json.get("error") or "unknown")
        except Exception:
            pass
        logger.warning(
            "Kakao token exchange failed: status=%d, error_code=%s",
            resp.status_code,
            err_code,
        )
        raise OAuthProviderError(f"카카오 토큰 발급 실패 (status={resp.status_code})")

    try:
        token_data = resp.json()
    except Exception as exc:
        logger.warning("Kakao token response JSON parse error")
        raise OAuthProviderError("카카오 토큰 응답 형식이 올바르지 않습니다.") from exc

    access_token = token_data.get("access_token") if isinstance(token_data, dict) else None
    if not access_token or not isinstance(access_token, str) or not access_token.strip():
        logger.warning("Kakao token response missing access_token field")
        raise OAuthProviderError("카카오 응답에 access_token이 없습니다.")

    return access_token.strip()


async def fetch_kakao_user_id(
    access_token: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """카카오 /v2/user/me 엔드포인트를 호출하여 회원번호(id)만 조회합니다.

    주의: access_token은 저장하거나 로그에 남기지 않고 호출 직후 폐기합니다.
    """
    if not access_token or not access_token.strip():
        raise OAuthProviderError("액세스 토큰이 비어 있습니다.")

    headers = {
        "Authorization": f"Bearer {access_token.strip()}",
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    }

    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        resp = await http_client.get(KAKAO_USER_ME_URL, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning("Kakao user info request timed out (timeout=%ss)", OAUTH_TIMEOUT_SECONDS)
        raise OAuthProviderError("카카오 사용자 정보 조회 시간이 초과되었습니다.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Kakao user info HTTP error: %s", type(exc).__name__)
        raise OAuthProviderError("카카오 사용자 정보 조회 중 네트워크 오류가 발생했습니다.") from exc
    finally:
        if owns_client:
            await http_client.aclose()

    if resp.status_code != 200:
        logger.warning("Kakao user info request failed: status=%d", resp.status_code)
        raise OAuthProviderError(f"카카오 사용자 정보 조회 실패 (status={resp.status_code})")

    try:
        user_data = resp.json()
    except Exception as exc:
        logger.warning("Kakao user info JSON parse error")
        raise OAuthProviderError("카카오 사용자 정보 응답 형식이 올바르지 않습니다.") from exc

    raw_id = user_data.get("id") if isinstance(user_data, dict) else None
    if raw_id is None or str(raw_id).strip() == "":
        logger.warning("Kakao user info missing 'id' field")
        raise OAuthProviderError("카카오 사용자 번호(id)를 확인할 수 없습니다.")

    return str(raw_id).strip()


async def authenticate_kakao_code(
    code: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """카카오 인가 코드로 토큰을 교환하고 사용자 번호(id)만 반환합니다 (access_token 미저장)."""
    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        access_token = await exchange_kakao_code_for_token(code, client=http_client)
        provider_user_id = await fetch_kakao_user_id(access_token, client=http_client)
        return provider_user_id
    finally:
        if owns_client:
            await http_client.aclose()
