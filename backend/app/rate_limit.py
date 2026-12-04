import re

import jwt
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette import status

from app.auth.jwt import SESSION_COOKIE_NAME, verify_session_token
from app.config import settings

DEV_USER_PATTERN = re.compile(r"^[a-zA-Z0-9]{1,32}$")


def get_ip_key(request: Request) -> str:
    """클라이언트 IP 기준 속도 제한 키를 반환합니다."""
    addr = get_remote_address(request) or "127.0.0.1"
    return f"ip:{addr}"


def get_user_or_ip_key(request: Request) -> str:
    """인증된 사용자 ID(없으면 클라이언트 IP) 기준 속도 제한 키를 반환합니다."""
    state_uid = getattr(request.state, "user_id", None)
    if state_uid:
        return f"user:{state_uid}"

    session_token = request.cookies.get(SESSION_COOKIE_NAME)
    if session_token:
        try:
            uid = verify_session_token(session_token)
            return f"user:{uid}"
        except (jwt.PyJWTError, ValueError):
            pass

    if settings.APP_ENV in ("local", "test"):
        x_dev_user = request.headers.get("X-Dev-User")
        if x_dev_user and DEV_USER_PATTERN.match(x_dev_user):
            return f"user:dev:{x_dev_user}"

    return get_ip_key(request)


import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    limiter = Limiter(
        key_func=get_user_or_ip_key,
        default_limits=["60/minute"],
        config_filename="",
    )


def reset_rate_limiter() -> None:
    """테스트에서 속도 제한 카운터를 초기화합니다."""
    limiter.reset()


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """속도 제한 초과 시 공통 오류 형식 429 응답을 반환합니다 (SPEC 13-1)."""
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "error": {
                "code": "RATE_LIMITED",
                "message": "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
            }
        },
    )
