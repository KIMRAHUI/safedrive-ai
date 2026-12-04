from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from app.config import settings

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "safedrive"
SESSION_COOKIE_NAME = "sd_session"
OAUTH_STATE_COOKIE_NAME = "sd_oauth_state"
SESSION_MAX_AGE_SECONDS = 7 * 24 * 60 * 60  # 7일 (604800초)
OAUTH_STATE_MAX_AGE_SECONDS = 5 * 60  # 5분 (300초)


def create_session_token(
    user_id: str,
    secret: str | None = None,
    expires_delta_seconds: int = SESSION_MAX_AGE_SECONDS,
    issuer: str = JWT_ISSUER,
) -> str:
    """사용자 ID(sub)에 대한 HS256 세션 JWT를 발급합니다."""
    if not user_id or not str(user_id).strip():
        raise ValueError("user_id가 필요합니다.")

    signing_secret = secret if secret is not None else settings.require_auth_jwt_secret()
    if len(signing_secret.strip()) < 32:
        raise ValueError("AUTH_JWT_SECRET은 32자 이상이어야 합니다.")

    now = datetime.now(timezone.utc)
    iat = int(now.timestamp())
    exp = int((now + timedelta(seconds=expires_delta_seconds)).timestamp())

    payload: dict[str, Any] = {
        "sub": str(user_id).strip(),
        "iat": iat,
        "exp": exp,
        "iss": issuer,
    }
    return jwt.encode(payload, signing_secret, algorithm=JWT_ALGORITHM)


def verify_session_token(
    token: str,
    secret: str | None = None,
    expected_issuer: str = JWT_ISSUER,
) -> str:
    """세션 JWT의 서명, 만료(exp), 발급자(iss), 필수 클레임(sub, iat, exp, iss)을 검증하고 sub를 반환합니다."""
    if not token or not isinstance(token, str) or not token.strip():
        raise jwt.InvalidTokenError("토큰이 비어 있습니다.")

    verifying_secret = secret if secret is not None else settings.require_auth_jwt_secret()
    if len(verifying_secret.strip()) < 32:
        raise ValueError("AUTH_JWT_SECRET은 32자 이상이어야 합니다.")

    payload = jwt.decode(
        token.strip(),
        verifying_secret,
        algorithms=[JWT_ALGORITHM],
        issuer=expected_issuer,
        options={"require": ["sub", "iat", "exp", "iss"]},
    )
    sub = payload.get("sub")
    if not sub or not isinstance(sub, str) or not sub.strip():
        raise jwt.InvalidTokenError("유효하지 않은 sub 클레임입니다.")

    return sub.strip()
