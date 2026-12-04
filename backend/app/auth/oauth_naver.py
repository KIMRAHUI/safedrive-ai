import logging
from urllib.parse import urlencode

import httpx

from app.auth.oauth_kakao import (
    OAUTH_TIMEOUT_SECONDS,
    OAuthProviderError,
    get_oauth_http_client,
    set_oauth_http_transport,
)
from app.config import settings

logger = logging.getLogger(__name__)

# Naver Login Official Endpoints
# Docs:
# - https://developers.naver.com/docs/login/api/api.md
# - https://developers.naver.com/docs/login/profile/profile.md
NAVER_AUTHORIZE_URL = "https://nid.naver.com/oauth2.0/authorize"
NAVER_TOKEN_URL = "https://nid.naver.com/oauth2.0/token"
NAVER_USER_ME_URL = "https://openapi.naver.com/v1/nid/me"

__all__ = [
    "NAVER_AUTHORIZE_URL",
    "NAVER_TOKEN_URL",
    "NAVER_USER_ME_URL",
    "OAuthProviderError",
    "authenticate_naver_code",
    "build_naver_authorize_url",
    "exchange_naver_code_for_token",
    "fetch_naver_user_id",
    "get_oauth_http_client",
    "set_oauth_http_transport",
]


def build_naver_authorize_url(state: str) -> str:
    """네이버 인가 코드 요청 URL을 생성합니다 (SPEC 11-2)."""
    if not state or not state.strip():
        raise ValueError("OAuth state 값이 필요합니다.")
    client_id, _, redirect_uri = settings.require_naver_oauth_config()
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state.strip(),
    }
    return f"{NAVER_AUTHORIZE_URL}?{urlencode(params)}"


async def exchange_naver_code_for_token(
    code: str,
    state: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """인가 코드와 state를 네이버 토큰 엔드포인트로 보내 access_token을 교환합니다.

    - 네이버는 토큰 오류도 HTTP 200 응답 본문의 error 필드로 반환할 수 있으므로 본문 error를 함께 검사합니다.
    - 주의: code, state, access_token, error_description 값은 절대 로그나 저장소에 남기지 않습니다.
    """
    if not code or not code.strip():
        raise OAuthProviderError("인가 코드가 비어 있습니다.")
    if not state or not state.strip():
        raise OAuthProviderError("OAuth state 값이 비어 있습니다.")

    client_id, client_secret, _ = settings.require_naver_oauth_config()
    form_data = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code.strip(),
        "state": state.strip(),
    }
    headers = {
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    }

    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        resp = await http_client.post(NAVER_TOKEN_URL, data=form_data, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning("Naver token exchange timed out (timeout=%ss)", OAUTH_TIMEOUT_SECONDS)
        raise OAuthProviderError("네이버 토큰 교환 요청 시간이 초과되었습니다.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Naver token exchange HTTP error: %s", type(exc).__name__)
        raise OAuthProviderError("네이버 토큰 교환 중 네트워크 오류가 발생했습니다.") from exc
    finally:
        if owns_client:
            await http_client.aclose()

    if resp.status_code != 200:
        err_code = "unknown"
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("error"):
                err_code = str(err_json.get("error"))
        except Exception:
            pass
        logger.warning(
            "Naver token exchange failed: status=%d, error=%s",
            resp.status_code,
            err_code,
        )
        raise OAuthProviderError(f"네이버 토큰 발급 실패 (status={resp.status_code})")

    try:
        token_data = resp.json()
    except Exception as exc:
        logger.warning("Naver token response JSON parse error: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 토큰 응답 형식이 올바르지 않습니다.") from exc

    if not isinstance(token_data, dict):
        logger.warning("Naver token response is not a JSON object: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 토큰 응답 형식이 올바르지 않습니다.")

    # 네이버는 토큰 오류 시에도 HTTP 200과 함께 본문에 error 필드를 줄 수 있음
    if token_data.get("error"):
        err_code = str(token_data.get("error"))
        logger.warning(
            "Naver token exchange failed: status=%d, error=%s",
            resp.status_code,
            err_code,
        )
        raise OAuthProviderError(f"네이버 토큰 발급 실패 (error={err_code})")

    access_token = token_data.get("access_token")
    if not access_token or not isinstance(access_token, str) or not access_token.strip():
        logger.warning("Naver token response missing access_token: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 응답에 access_token이 없습니다.")

    return access_token.strip()


async def fetch_naver_user_id(
    access_token: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """네이버 /v1/nid/me 엔드포인트를 호출하여 회원 식별 번호(response.id)만 조회합니다.

    - resultcode != "00" 이거나 response.id가 없으면 실패로 처리합니다.
    - 주의: access_token은 저장하거나 로그에 남기지 않고 호출 직후 폐기합니다.
    """
    if not access_token or not access_token.strip():
        raise OAuthProviderError("액세스 토큰이 비어 있습니다.")

    headers = {
        "Authorization": f"Bearer {access_token.strip()}",
    }

    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        resp = await http_client.get(NAVER_USER_ME_URL, headers=headers)
    except httpx.TimeoutException as exc:
        logger.warning("Naver user info request timed out (timeout=%ss)", OAUTH_TIMEOUT_SECONDS)
        raise OAuthProviderError("네이버 사용자 정보 조회 시간이 초과되었습니다.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Naver user info HTTP error: %s", type(exc).__name__)
        raise OAuthProviderError("네이버 사용자 정보 조회 중 네트워크 오류가 발생했습니다.") from exc
    finally:
        if owns_client:
            await http_client.aclose()

    if resp.status_code != 200:
        err_code = "unknown"
        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                err_code = str(
                    err_json.get("resultcode") or err_json.get("errorCode") or "unknown"
                )
        except Exception:
            pass
        logger.warning(
            "Naver user info request failed: status=%d, error=%s",
            resp.status_code,
            err_code,
        )
        raise OAuthProviderError(f"네이버 사용자 정보 조회 실패 (status={resp.status_code})")

    try:
        user_data = resp.json()
    except Exception as exc:
        logger.warning("Naver user info JSON parse error: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 사용자 정보 응답 형식이 올바르지 않습니다.") from exc

    if not isinstance(user_data, dict):
        logger.warning("Naver user info response is not a JSON object: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 사용자 정보 응답 형식이 올바르지 않습니다.")

    resultcode = str(user_data.get("resultcode") or "")
    if resultcode != "00":
        logger.warning(
            "Naver user info non-success resultcode: status=%d, error=%s",
            resp.status_code,
            resultcode or "missing_resultcode",
        )
        raise OAuthProviderError(f"네이버 사용자 정보 조회 실패 (resultcode={resultcode})")

    response_obj = user_data.get("response")
    raw_id = response_obj.get("id") if isinstance(response_obj, dict) else None
    if raw_id is None or str(raw_id).strip() == "":
        logger.warning("Naver user info missing response.id field: status=%d", resp.status_code)
        raise OAuthProviderError("네이버 사용자 번호(response.id)를 확인할 수 없습니다.")

    return str(raw_id).strip()


async def authenticate_naver_code(
    code: str,
    state: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    """네이버 인가 코드와 state로 토큰을 교환하고 사용자 번호(response.id)만 반환합니다 (access_token 미저장)."""
    owns_client = client is None
    http_client = client or get_oauth_http_client()
    try:
        access_token = await exchange_naver_code_for_token(code, state, client=http_client)
        provider_user_id = await fetch_naver_user_id(access_token, client=http_client)
        return provider_user_id
    finally:
        if owns_client:
            await http_client.aclose()
