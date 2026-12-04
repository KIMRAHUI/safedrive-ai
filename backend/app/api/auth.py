import hmac
import logging
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict

from app.auth.jwt import (
    OAUTH_STATE_COOKIE_NAME,
    OAUTH_STATE_MAX_AGE_SECONDS,
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    create_session_token,
)
from app.auth.providers import (
    OAuthProviderError,
    authenticate_provider_code,
    build_provider_authorize_url,
)
from app.auth.users import (
    InvalidNicknameError,
    delete_user,
    find_or_create,
    get_by_id,
    nickname_available,
    set_nickname,
)
from app.config import settings
from app.db.repository import AnalysisRepository, DuplicateNicknameError
from app.deps import get_current_user_id, get_repository
from app.rate_limit import get_ip_key, limiter

logger = logging.getLogger(__name__)

auth_router = APIRouter()
me_router = APIRouter()


class NicknameUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nickname: str


def _is_secure_cookie() -> bool:
    return settings.APP_ENV == "production"


def _set_oauth_state_cookie(response: Response, state: str) -> None:
    response.set_cookie(
        key=OAUTH_STATE_COOKIE_NAME,
        value=state,
        max_age=OAUTH_STATE_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_is_secure_cookie(),
        path="/",
    )


def _delete_oauth_state_cookie(response: Response) -> None:
    response.delete_cookie(
        key=OAUTH_STATE_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_secure_cookie(),
    )


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=_is_secure_cookie(),
        path="/",
    )


def _delete_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_secure_cookie(),
    )


def _handle_provider_login(provider: str) -> RedirectResponse:
    """제공자(kakao, naver) 공통 인가 리다이렉트 및 state 쿠키 설정."""
    state = secrets.token_urlsafe(32)
    authorize_url = build_provider_authorize_url(provider, state)
    response = RedirectResponse(url=authorize_url, status_code=status.HTTP_302_FOUND)
    _set_oauth_state_cookie(response, state)
    return response


async def _handle_provider_callback(
    provider: str,
    request: Request,
    repo: AnalysisRepository,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """제공자(kakao, naver) 공통 OAuth 콜백 처리."""
    # 1. 사용자가 동의를 취소하는 등 제공자에서 error 파라미터를 보낸 경우
    if error is not None and error.strip() != "":
        logger.info("OAuth callback returned error parameter from %s: %s", provider, error)
        redirect = RedirectResponse(
            url=f"{settings.FRONT_URL}/login?error=cancelled",
            status_code=status.HTTP_302_FOUND,
        )
        _delete_oauth_state_cookie(redirect)
        return redirect

    # 2. 쿠키 state와 쿼리 state 상수 시간 비교 (불일치·누락 시 /login?error=state 리다이렉트 + 쿠키 삭제)
    cookie_state = request.cookies.get(OAUTH_STATE_COOKIE_NAME)
    if (
        not cookie_state
        or not state
        or not hmac.compare_digest(cookie_state.encode("utf-8"), state.encode("utf-8"))
    ):
        logger.warning("OAuth state validation failed for provider=%s", provider)
        redirect = RedirectResponse(
            url=f"{settings.FRONT_URL}/login?error=state",
            status_code=status.HTTP_302_FOUND,
        )
        _delete_oauth_state_cookie(redirect)
        return redirect

    if not code or not code.strip():
        logger.warning("OAuth callback missing code parameter for provider=%s", provider)
        redirect = RedirectResponse(
            url=f"{settings.FRONT_URL}/login?error=code",
            status_code=status.HTTP_302_FOUND,
        )
        _delete_oauth_state_cookie(redirect)
        return redirect

    # 3. 토큰 교환 및 사용자 번호 조회 (code·access_token 로그/저장 금지)
    try:
        provider_user_id = await authenticate_provider_code(provider, code=code, state=state)
    except OAuthProviderError:
        logger.warning("OAuth provider exchange failed for provider=%s", provider)
        redirect = RedirectResponse(
            url=f"{settings.FRONT_URL}/login?error=provider",
            status_code=status.HTTP_302_FOUND,
        )
        _delete_oauth_state_cookie(redirect)
        return redirect

    # 4. drive_users 조회 또는 생성 (last_login_at 갱신)
    user = find_or_create(provider, provider_user_id, repo=repo)

    # 5. 세션 JWT 발급 및 쿠키 설정, 닉네임 유무에 따라 302 리다이렉트
    session_token = create_session_token(str(user["id"]))
    if user.get("nickname"):
        target_url = f"{settings.FRONT_URL}/"
    else:
        target_url = f"{settings.FRONT_URL}/onboarding/nickname"

    redirect = RedirectResponse(url=target_url, status_code=status.HTTP_302_FOUND)
    _delete_oauth_state_cookie(redirect)
    _set_session_cookie(redirect, session_token)
    return redirect


@auth_router.get("/kakao/login")
@limiter.limit("10/minute", key_func=get_ip_key)
async def kakao_login(request: Request) -> RedirectResponse:
    """카카오 OAuth 인가 주소로 302 리다이렉트하며 sd_oauth_state 쿠키를 설정합니다."""
    return _handle_provider_login("kakao")


@auth_router.get("/kakao/callback")
async def kakao_callback(
    request: Request,
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """카카오 OAuth 콜백을 처리하여 세션을 발급하고 프론트엔드로 리다이렉트합니다."""
    return await _handle_provider_callback(
        provider="kakao",
        request=request,
        repo=repo,
        code=code,
        state=state,
        error=error,
    )


@auth_router.get("/naver/login")
@limiter.limit("10/minute", key_func=get_ip_key)
async def naver_login(request: Request) -> RedirectResponse:
    """네이버 OAuth 인가 주소로 302 리다이렉트하며 sd_oauth_state 쿠키를 설정합니다."""
    return _handle_provider_login("naver")


@auth_router.get("/naver/callback")
async def naver_callback(
    request: Request,
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """네이버 OAuth 콜백을 처리하여 세션을 발급하고 프론트엔드로 리다이렉트합니다."""
    return await _handle_provider_callback(
        provider="naver",
        request=request,
        repo=repo,
        code=code,
        state=state,
        error=error,
    )


@auth_router.post("/logout")
async def logout(
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> Response:
    """현재 세션을 로그아웃하고 sd_session 쿠키를 삭제합니다."""
    resp = JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "logged_out"},
    )
    _delete_session_cookie(resp)
    return resp


@me_router.get("")
async def get_me(
    user_id: Annotated[str, Depends(get_current_user_id)],
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
) -> dict:
    """현재 로그인한 사용자의 프로필(id, provider, nickname, daily_remaining)을 반환합니다."""
    user = get_by_id(user_id, repo=repo)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "UNAUTHORIZED", "message": "사용자를 찾을 수 없습니다."},
        )
    used_today = repo.count_user_daily_analyses(str(user["id"]))
    daily_remaining = max(0, settings.DAILY_ANALYSIS_LIMIT - used_today)
    return {
        "id": str(user["id"]),
        "provider": user["provider"],
        "nickname": user.get("nickname"),
        "daily_remaining": daily_remaining,
    }


@me_router.get("/nickname/check")
async def check_nickname(
    user_id: Annotated[str, Depends(get_current_user_id)],
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
    value: str = Query(default=""),
) -> dict:
    """닉네임 형식 및 중복 여부를 검사하여 {available, reason}을 반환합니다."""
    return nickname_available(value, repo=repo)


@me_router.put("/nickname")
async def update_nickname(
    payload: NicknameUpdateRequest,
    user_id: Annotated[str, Depends(get_current_user_id)],
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
) -> dict:
    """현재 사용자의 닉네임을 설정·변경합니다 (형식 오류 400, 중복 409)."""
    try:
        updated = set_nickname(user_id, payload.nickname, repo=repo)
    except InvalidNicknameError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_NICKNAME", "message": str(exc)},
        )
    except DuplicateNicknameError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "DUPLICATE_NICKNAME", "message": str(exc)},
        )

    return {
        "id": str(updated["id"]),
        "provider": updated["provider"],
        "nickname": updated.get("nickname"),
    }


@me_router.delete("")
async def withdraw_me(
    user_id: Annotated[str, Depends(get_current_user_id)],
    repo: Annotated[AnalysisRepository, Depends(get_repository)],
) -> Response:
    """회원 탈퇴: 진행 중 세션 임시 폴더 정리, drive_users 삭제(cascade), 세션 쿠키 삭제."""
    delete_user(user_id, repo=repo)
    resp = JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "deleted"},
    )
    _delete_session_cookie(resp)
    return resp
