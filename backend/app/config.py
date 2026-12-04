from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App
    APP_ENV: str = "local"
    FRONT_URL: str = "http://localhost:5173"
    API_URL: str = "http://localhost:8000"

    # Supabase & DB
    SUPABASE_URL: str = "https://example.supabase.co"
    SUPABASE_SECRET_KEY: str = ""
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/postgres"
    CHECKPOINTER: Literal["memory", "postgres"] = "memory"

    # Gemini LLM
    GEMINI_API_KEY: str = ""
    GEMINI_VIDEO_MODEL: str = ""
    GEMINI_TEXT_MODEL: str = ""
    GEMINI_JUDGE_MODEL: str = ""
    GEMINI_EMBED_MODEL: str = ""
    GEMINI_DRAFT_MODEL: str = "gemini-3.5-flash-lite"
    DRAFT_PROMPT_VERSION: str = "v7"
    EMBED_DIM: int = 768

    # Video & Analysis
    GEMINI_VIDEO_FALLBACK_MODEL: str = "gemini-3.5-flash-lite"
    VIDEO_PRIMARY_TIMEOUT_SEC: int = 60
    VIDEO_FALLBACK_TIMEOUT_SEC: int = 40
    VIDEO_FPS: float = 5.0
    EVAL_FRAME_RATE: int = 5
    VIDEO_MEDIA_RESOLUTION: str = "high"
    PROMPT_VERSION: str = "v2"

    # Candidate & Evidence Settings (T05)
    CANDIDATE_INTERVAL_SEC: float = 0.5
    CANDIDATE_MAX_FRAMES: int = 120
    CANDIDATE_MAX_SIDE: int = 720
    MAX_EVIDENCE_IMAGES: int = 4
    EVIDENCE_FONT_PATH: str = ""
    EVIDENCE_DRAW_BOX: bool = False

    # Auth & OAuth (T11, T12)
    AUTH_JWT_SECRET: str = ""
    KAKAO_REST_API_KEY: str = ""
    KAKAO_CLIENT_SECRET: str = ""
    KAKAO_REDIRECT_URI: str = ""
    NAVER_CLIENT_ID: str = ""
    NAVER_CLIENT_SECRET: str = ""
    NAVER_REDIRECT_URI: str = ""

    # Law API
    LAW_API_OC: str = ""

    # Langfuse
    LANGFUSE_ENABLED: bool = True
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # Session & Temporary paths (T09)
    SESSION_TMP_DIR: str = "data/tmp/sessions"

    # Limits & Admin
    DAILY_ANALYSIS_LIMIT: int = 10
    GLOBAL_DAILY_ANALYSIS_LIMIT: int = 100
    MIN_VIDEO_SECONDS: int = 3
    MAX_VIDEO_SECONDS: int = 15
    MAX_VIDEO_MB: int = 100
    ADMIN_API_KEY: str = ""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("AUTH_JWT_SECRET")
    @classmethod
    def validate_auth_jwt_secret(cls, v: str) -> str:
        if not v or len(v.strip()) < 32:
            raise ValueError("AUTH_JWT_SECRET이 설정되지 않았거나 32자 미만입니다.")
        return v

    @field_validator("FRONT_URL")
    @classmethod
    def validate_front_url(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("FRONT_URL이 설정되지 않았습니다.")
        return v.strip().rstrip("/")

    @field_validator("APP_ENV")
    @classmethod
    def validate_app_env(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("APP_ENV가 설정되지 않았습니다.")
        return v.strip()

    def require_auth_jwt_secret(self) -> str:
        if not self.AUTH_JWT_SECRET or len(self.AUTH_JWT_SECRET.strip()) < 32:
            raise ValueError("AUTH_JWT_SECRET이 설정되지 않았거나 32자 미만입니다.")
        return self.AUTH_JWT_SECRET

    def require_kakao_oauth_config(self) -> tuple[str, str, str]:
        if not self.KAKAO_REST_API_KEY or not self.KAKAO_REST_API_KEY.strip():
            raise ValueError("KAKAO_REST_API_KEY가 설정되지 않았습니다.")
        if not self.KAKAO_CLIENT_SECRET or not self.KAKAO_CLIENT_SECRET.strip():
            raise ValueError("KAKAO_CLIENT_SECRET이 설정되지 않았습니다.")
        if not self.KAKAO_REDIRECT_URI or not self.KAKAO_REDIRECT_URI.strip():
            raise ValueError("KAKAO_REDIRECT_URI가 설정되지 않았습니다.")
        return (
            self.KAKAO_REST_API_KEY.strip(),
            self.KAKAO_CLIENT_SECRET.strip(),
            self.KAKAO_REDIRECT_URI.strip(),
        )

    def require_naver_oauth_config(self) -> tuple[str, str, str]:
        if not self.NAVER_CLIENT_ID or not self.NAVER_CLIENT_ID.strip():
            raise ValueError("NAVER_CLIENT_ID가 설정되지 않았습니다.")
        if not self.NAVER_CLIENT_SECRET or not self.NAVER_CLIENT_SECRET.strip():
            raise ValueError("NAVER_CLIENT_SECRET이 설정되지 않았습니다.")
        if not self.NAVER_REDIRECT_URI or not self.NAVER_REDIRECT_URI.strip():
            raise ValueError("NAVER_REDIRECT_URI가 설정되지 않았습니다.")
        return (
            self.NAVER_CLIENT_ID.strip(),
            self.NAVER_CLIENT_SECRET.strip(),
            self.NAVER_REDIRECT_URI.strip(),
        )

    def require_gemini_api_key(self) -> str:
        if not self.GEMINI_API_KEY or self.GEMINI_API_KEY.strip() in ("", "dummy", "dummy_key"):
            raise ValueError("GEMINI_API_KEY가 설정되지 않았습니다. .env 파일에 올바른 API 키를 설정해주세요.")
        return self.GEMINI_API_KEY

    def require_gemini_video_model(self) -> str:
        if not self.GEMINI_VIDEO_MODEL or not self.GEMINI_VIDEO_MODEL.strip():
            raise ValueError("GEMINI_VIDEO_MODEL이 설정되지 않았습니다. .env 파일에 올바른 모델명을 설정해주세요.")
        return self.GEMINI_VIDEO_MODEL

    def require_gemini_text_model(self) -> str:
        if not self.GEMINI_TEXT_MODEL or not self.GEMINI_TEXT_MODEL.strip():
            raise ValueError("GEMINI_TEXT_MODEL이 설정되지 않았습니다. .env 파일에 올바른 모델명을 설정해주세요.")
        return self.GEMINI_TEXT_MODEL

    def require_gemini_judge_model(self) -> str:
        if not self.GEMINI_JUDGE_MODEL or not self.GEMINI_JUDGE_MODEL.strip():
            raise ValueError("GEMINI_JUDGE_MODEL이 설정되지 않았습니다. .env 파일에 올바른 모델명을 설정해주세요.")
        return self.GEMINI_JUDGE_MODEL

    def require_gemini_embed_model(self) -> str:
        if not self.GEMINI_EMBED_MODEL or not self.GEMINI_EMBED_MODEL.strip():
            raise ValueError("GEMINI_EMBED_MODEL이 설정되지 않았습니다. .env 파일에 올바른 모델명을 설정해주세요.")
        return self.GEMINI_EMBED_MODEL

    def require_gemini_draft_model(self) -> str:
        return self.GEMINI_DRAFT_MODEL or "gemini-3.5-flash-lite"


settings = Settings()

