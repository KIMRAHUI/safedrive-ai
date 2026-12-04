import re
from typing import Annotated

import jwt
from fastapi import Depends, Header, HTTPException, Request, status

from app.auth.jwt import SESSION_COOKIE_NAME, verify_session_token
from app.auth.users import find_or_create, get_by_id
from app.config import settings
from app.db.repository import AnalysisRepository, get_repository_instance

DEV_USER_PATTERN = re.compile(r"^[a-zA-Z0-9]{1,32}$")


def get_repository() -> AnalysisRepository:
    """Repository dependency injection provider."""
    return get_repository_instance()


async def get_current_user_id(
    request: Request,
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
    x_dev_user: Annotated[str | None, Header(alias="X-Dev-User")] = None,
) -> str:
    """쿠키 sd_session JWT 검증(기본) 또는 local/test 환경의 X-Dev-User 헤더로 user_id를 확인합니다.

    - 기본: 쿠키 sd_session -> HS256 서명·exp·iss("safedrive") 검증 -> drive_users 존재 여부 확인. 실패 시 401.
    - APP_ENV가 local·test일 때만 X-Dev-User 헤더(1~32자 영숫자 문자열, 예: "dev1") 허용 ->
      drive_users에 provider="dev", provider_user_id=값으로 find_or_create 후 id 반환.
    - production에서는 X-Dev-User를 무시하고 401 반환.
    """
    session_token = request.cookies.get(SESSION_COOKIE_NAME)
    if session_token:
        try:
            user_id = verify_session_token(session_token)
        except (jwt.PyJWTError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "UNAUTHORIZED", "message": "유효하지 않거나 만료된 세션입니다."},
            )

        user = get_by_id(user_id, repo=repo)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"code": "UNAUTHORIZED", "message": "존재하지 않거나 탈퇴한 사용자입니다."},
            )
        uid = str(user["id"])
        request.state.user_id = uid
        return uid

    if settings.APP_ENV in ("local", "test") and x_dev_user is not None:
        if not DEV_USER_PATTERN.match(x_dev_user):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "code": "UNAUTHORIZED",
                    "message": "유효하지 않은 X-Dev-User 형식입니다. (1~32자 영숫자만 허용)",
                },
            )
        user = find_or_create("dev", x_dev_user, repo=repo)
        uid = str(user["id"])
        request.state.user_id = uid
        return uid

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "UNAUTHORIZED", "message": "인증이 필요합니다."},
    )
