# syntax=docker/dockerfile:1

# --- Builder Stage ---
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /workspace/backend

# 의존성 레이어 캐싱을 위해 메타데이터와 lock 파일 먼저 복사
COPY pyproject.toml uv.lock ./

# dev/lab extra를 제외하고 운영 의존성만 가상환경(.venv)에 설치
RUN uv sync --frozen --no-dev --no-install-project

# 앱 소스 복사 후 프로젝트 설치 (non-editable)
COPY app ./app
RUN uv sync --frozen --no-dev --no-editable


# --- Runtime Stage ---
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/workspace/backend/.venv/bin:$PATH" \
    PORT=8080

# OpenCV(opencv-python-headless) 및 kiwipiepy 최소 런타임 공유 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 비루트 사용자 생성
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /usr/sbin/nologin --create-home appuser

WORKDIR /workspace/backend

# 가상환경과 앱 코드만 복사 (root 소유, 읽기/실행 전용)
COPY --from=builder /workspace/backend/.venv /workspace/backend/.venv
COPY --from=builder /workspace/backend/app /workspace/backend/app

# 런타임 쓰기가 필요한 경로만 생성 후 appuser에게 쓰기 권한 부여
# - data/tmp/sessions: SESSION_TMP_DIR 기본값 (업로드 영상, 후보 프레임, 증거 파일)
# - data/law/embeddings: app/rag/retrieve.py 임베딩 캐시 기본 경로
RUN mkdir -p /workspace/backend/data/tmp/sessions /workspace/backend/data/law/embeddings && \
    chown -R appuser:appuser /workspace/backend/data

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers --forwarded-allow-ips=${FORWARDED_ALLOW_IPS:-*}"]
