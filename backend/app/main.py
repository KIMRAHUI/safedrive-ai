from contextlib import asynccontextmanager
import hmac
import logging
import time
from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.analyses import router as analyses_router
from app.api.auth import auth_router, me_router
from app.api.reports import router as reports_router
from app.config import settings
from app.domain.violation_types import get_violation_types_public_payload
from app.observability import flush_langfuse
from app.rate_limit import limiter, rate_limit_exceeded_handler
from app.services.cleanup import run_cleanup

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 시 만료된 분석 및 임시 파일 정리를 1회 실행합니다 (SPEC 13-1)."""
    try:
        run_cleanup(dry_run=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Startup cleanup failed: %s", type(exc).__name__)
    yield
    flush_langfuse()


app = FastAPI(
    title="SafeDrive AI API",
    version="0.1.0",
    description="블랙박스 영상 기반 교통법규 위반 분석 및 안전신문고 신고 초안 생성 API",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)


@app.middleware("http")
async def verify_origin_middleware(request: Request, call_next):
    """CSRF 방어용 Origin 검사 미들웨어 (SPEC 11-4).

    - POST·PUT·DELETE 요청은 Origin 헤더가 settings.FRONT_URL과 정확히 같을 때만 허용(다르면 403).
    - Origin이 없는 요청은 APP_ENV가 local·test이거나 외부 스케줄러용 /admin/cleanup일 때만 허용하고,
      그 외 production에서는 403 반환.
    """
    if request.method in ("POST", "PUT", "DELETE"):
        origin = request.headers.get("origin")
        if origin is not None:
            if origin != settings.FRONT_URL:
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={
                        "error": {
                            "code": "FORBIDDEN_ORIGIN",
                            "message": "허용되지 않는 Origin 헤더입니다.",
                        }
                    },
                )
        else:
            if settings.APP_ENV not in ("local", "test") and request.url.path != "/admin/cleanup":
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={
                        "error": {
                            "code": "MISSING_ORIGIN",
                            "message": "Origin 헤더가 필요합니다.",
                        }
                    },
                )

    return await call_next(request)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """요청마다 한 줄 로그를 남기고 X-Request-ID 응답 헤더를 추가합니다 (SPEC 13-1).

    쿼리 문자열·쿠키·본문·헤더 값은 로그에 기록하지 않습니다.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start_perf = time.perf_counter()

    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start_perf) * 1000.0
    raw_uid = getattr(request.state, "user_id", None)
    user_short = str(raw_uid)[:8] if raw_uid else "-"

    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%d ms=%.2f user_id=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        user_short,
    )
    return response


# CORS setup: FRONT_URL만 허용 + allow_credentials=True (SPEC 11-4)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONT_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Uniform Error Response Handlers: {"error": {"code": "...", "message": "..."}}
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        if "error" in exc.detail:
            content = exc.detail
        elif "code" in exc.detail and "message" in exc.detail:
            content = {"error": exc.detail}
        else:
            content = {"error": {"code": str(exc.status_code), "message": str(exc.detail)}}
    else:
        content = {"error": {"code": str(exc.status_code), "message": str(exc.detail)}}
    return JSONResponse(status_code=exc.status_code, content=content)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    first_error = exc.errors()[0] if exc.errors() else {}
    msg = first_error.get("msg", "입력값이 올바르지 않습니다.")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": {"code": "VALIDATION_ERROR", "message": str(msg)}},
    )


# Routers
app.include_router(auth_router, prefix="/auth", tags=["Auth"])
app.include_router(me_router, prefix="/me", tags=["Me"])
app.include_router(analyses_router, prefix="/analyses", tags=["Analyses"])
app.include_router(reports_router, prefix="/reports", tags=["Reports"])


@app.post("/admin/cleanup", tags=["Admin"])
async def admin_cleanup(
    dry_run: bool = Query(default=False),
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
):
    """외부 스케줄러/관리자용 수동 정리 엔드포인트 (SPEC 13-1).

    ADMIN_API_KEY가 비어 있으면 404, 키가 없거나 틀리면 403을 반환합니다.
    """
    configured_key = settings.ADMIN_API_KEY
    if not configured_key or not configured_key.strip():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": "요청한 경로를 찾을 수 없습니다."},
        )

    if not x_admin_key or not hmac.compare_digest(
        x_admin_key.encode("utf-8"),
        configured_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "FORBIDDEN", "message": "유효하지 않은 관리자 키입니다."},
        )

    return run_cleanup(dry_run=dry_run)


@app.get("/violation-types", tags=["System"])
async def list_violation_types():
    """로그인 없이 조회 가능한 위반 유형 목록 (SPEC 14-6-1, 순서는 표 순서)."""
    return get_violation_types_public_payload()


@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "ok",
        "env": settings.APP_ENV,
        "service": "SafeDrive AI API",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
