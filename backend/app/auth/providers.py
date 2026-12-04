import httpx

from app.auth.oauth_kakao import (
    OAuthProviderError,
    authenticate_kakao_code,
    build_kakao_authorize_url,
    get_oauth_http_client,
    set_oauth_http_transport,
)
from app.auth.oauth_naver import (
    authenticate_naver_code,
    build_naver_authorize_url,
)

__all__ = [
    "OAuthProviderError",
    "authenticate_provider_code",
    "build_provider_authorize_url",
    "get_oauth_http_client",
    "set_oauth_http_transport",
]


def build_provider_authorize_url(provider: str, state: str) -> str:
    """제공자 이름(kakao, naver)별 인가 URL을 반환합니다."""
    if provider == "kakao":
        return build_kakao_authorize_url(state)
    if provider == "naver":
        return build_naver_authorize_url(state)
    raise ValueError(f"지원하지 않는 OAuth 제공자입니다: {provider}")


async def authenticate_provider_code(
    provider: str,
    code: str,
    state: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> str:
    """제공자 이름(kakao, naver)별 코드 교환 및 사용자 식별 번호 조회를 수행합니다."""
    if provider == "kakao":
        return await authenticate_kakao_code(code, client=client)
    if provider == "naver":
        return await authenticate_naver_code(code, state=state or "", client=client)
    raise ValueError(f"지원하지 않는 OAuth 제공자입니다: {provider}")
