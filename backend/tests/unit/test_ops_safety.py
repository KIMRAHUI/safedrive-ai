import asyncio
import io
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.auth.jwt import SESSION_COOKIE_NAME, create_session_token
from app.config import settings
from app.db.repository import (
    InMemoryAnalysisRepository,
    get_daily_boundary_utc,
    set_current_now_fn,
    set_repository_instance,
)
from app.graph.build import build_graph
from app.graph.checkpointer import reset_memory_checkpointer
from app.main import app
from app.rate_limit import reset_rate_limiter
from app.services.cleanup import reset_cleanup_timer, run_cleanup
from app.services.event_manager import event_manager

TEST_JWT_SECRET = "test_only_jwt_secret_key_32_bytes_minimum_value_0123456789"
TEST_FRONT_URL = "http://localhost:5173"
TEST_KAKAO_CLIENT_ID = "test_kakao_rest_api_key_dummy"
TEST_KAKAO_CLIENT_SECRET = "test_kakao_client_secret_dummy"
TEST_KAKAO_REDIRECT_URI = "http://localhost:8000/auth/kakao/callback"


@pytest.fixture(autouse=True)
def setup_ops_test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """모든 테스트를 실제 DB·Gemini·OAuth 없이 인메모리 저장소와 tmp_path로 격리합니다."""
    session_dir = tmp_path / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_dir))
    monkeypatch.setattr(settings, "APP_ENV", "local")
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")
    monkeypatch.setattr(settings, "FRONT_URL", TEST_FRONT_URL)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "KAKAO_REST_API_KEY", TEST_KAKAO_CLIENT_ID)
    monkeypatch.setattr(settings, "KAKAO_CLIENT_SECRET", TEST_KAKAO_CLIENT_SECRET)
    monkeypatch.setattr(settings, "KAKAO_REDIRECT_URI", TEST_KAKAO_REDIRECT_URI)
    monkeypatch.setattr(settings, "DAILY_ANALYSIS_LIMIT", 10)
    monkeypatch.setattr(settings, "GLOBAL_DAILY_ANALYSIS_LIMIT", 100)
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "")

    repo = InMemoryAnalysisRepository()
    set_repository_instance(repo)
    set_current_now_fn(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()

    yield repo

    set_current_now_fn(None)
    set_repository_instance(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()


def make_dummy_video_bytes(duration_sec: float = 4.0, fps: float = 5.0) -> bytes:
    """테스트용 4초 MP4 영상 바이트 생성."""
    import tempfile

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        tmp_name = f.name

    out = cv2.VideoWriter(tmp_name, fourcc, fps, (320, 240))
    n_frames = int(duration_sec * fps)
    for _ in range(n_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        out.write(frame)
    out.release()

    video_bytes = Path(tmp_name).read_bytes()
    Path(tmp_name).unlink(missing_ok=True)
    return video_bytes


@pytest.mark.asyncio
async def test_daily_limit_per_user_and_utc_midnight_reset(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """하루 한도: 10번째 성공(실패·중단 포함 카운트), 11번째 429 DAILY_LIMIT_EXCEEDED('매일 오전 9시' 포함),
    UTC 자정 넘어간 시각 주입 시 다시 통과하는지 검증합니다.
    """
    repo = setup_ops_test_env
    day1_time = datetime(2026, 10, 13, 14, 30, 0, tzinfo=timezone.utc)
    current_clock = [day1_time]
    set_current_now_fn(lambda: current_clock[0])
    repo.set_now_fn(lambda: current_clock[0])

    boundary = get_daily_boundary_utc()
    assert boundary == datetime(2026, 10, 13, 0, 0, 0, tzinfo=timezone.utc)

    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    headers = {"X-Dev-User": "limitUser1"}
    transport = ASGITransport(app=app)

    terminal_cycle = ["completed", "failed", "aborted"]

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1~10번째 생성 모두 성공 (동시 진행 제한에 걸리지 않도록 직전 분석을 completed/failed/aborted로 전환)
            for idx in range(10):
                reset_rate_limiter()
                files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
                resp = await client.post(
                    "/analyses",
                    files=files,
                    data={"violation_type": "center_line"},
                    headers=headers,
                )
                assert resp.status_code == 202, f"{idx + 1}번째 요청이 실패했습니다: {resp.text}"
                a_id = resp.json()["analysis_id"]
                repo.update_analysis(a_id, {"status": terminal_cycle[idx % len(terminal_cycle)]})

            # 11번째 요청 -> 429 DAILY_LIMIT_EXCEEDED, 메시지에 "매일 오전 9시" 포함
            reset_rate_limiter()
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            resp_11 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert resp_11.status_code == 429
            err = resp_11.json()["error"]
            assert err["code"] == "DAILY_LIMIT_EXCEEDED"
            assert "매일 오전 9시" in err["message"]

            # 다음 날 UTC 자정 이후(KST 오전 9시 이후)로 시각 이동 -> 다시 202 성공
            current_clock[0] = datetime(2026, 10, 14, 0, 0, 5, tzinfo=timezone.utc)
            reset_rate_limiter()
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            resp_next_day = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert resp_next_day.status_code == 202


@pytest.mark.asyncio
async def test_global_daily_limit(
    setup_ops_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    """전체 한도: GLOBAL_DAILY_ANALYSIS_LIMIT=2로 낮춘 뒤 다른 사용자 2명이 1건씩 쓰면
    3번째 사용자는 429 SERVICE_DAILY_LIMIT을 받는지 검증합니다.
    """
    monkeypatch.setattr(settings, "GLOBAL_DAILY_ANALYSIS_LIMIT", 2)
    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    transport = ASGITransport(app=app)

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for u in ("userOne", "userTwo"):
                files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
                r = await client.post(
                    "/analyses",
                    files=files,
                    data={"violation_type": "lane_change"},
                    headers={"X-Dev-User": u},
                )
                assert r.status_code == 202

            # 3번째 사용자 -> 429 SERVICE_DAILY_LIMIT
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r3 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "lane_change"},
                headers={"X-Dev-User": "userThree"},
            )
            assert r3.status_code == 429
            err = r3.json()["error"]
            assert err["code"] == "SERVICE_DAILY_LIMIT"
            assert "매일 오전 9시" in err["message"]


@pytest.mark.asyncio
async def test_in_progress_conflict_and_resume_after_terminal(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """동시 진행: awaiting_inputs 상태에서 같은 사용자가 다시 업로드하면 409 ANALYSIS_IN_PROGRESS,
    completed나 aborted 뒤에는 통과하는지 검증합니다.
    """
    repo = setup_ops_test_env
    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    headers = {"X-Dev-User": "concurrentUser"}
    transport = ASGITransport(app=app)

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r1 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r1.status_code == 202
            a1_id = r1.json()["analysis_id"]

            # awaiting_inputs 상태로 변경 후 재업로드 -> 409 ANALYSIS_IN_PROGRESS
            repo.update_analysis(a1_id, {"status": "awaiting_inputs"})
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_conflict = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r_conflict.status_code == 409
            assert r_conflict.json()["error"]["code"] == "ANALYSIS_IN_PROGRESS"

            # completed로 변경 후 재업로드 -> 202 통과
            repo.update_analysis(a1_id, {"status": "completed"})
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r2 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r2.status_code == 202
            a2_id = r2.json()["analysis_id"]

            # aborted로 변경 후 재업로드 -> 202 통과 (속도 제한 초기화 후 확인)
            repo.update_analysis(a2_id, {"status": "aborted"})
            reset_rate_limiter()
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r3 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r3.status_code == 202


@pytest.mark.asyncio
async def test_get_me_daily_remaining():
    """GET /me: daily_remaining이 10에서 분석 생성 후 9로 줄어드는지 확인합니다."""
    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    headers = {"X-Dev-User": "meUser"}
    transport = ASGITransport(app=app)

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_before = await client.get("/me", headers=headers)
            assert r_before.status_code == 200
            assert r_before.json()["daily_remaining"] == 10

            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_post = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r_post.status_code == 202

            r_after = await client.get("/me", headers=headers)
            assert r_after.status_code == 200
            assert r_after.json()["daily_remaining"] == 9


@pytest.mark.asyncio
async def test_rate_limits_on_analyses_and_kakao_login(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """속도 제한: POST /analyses 4번째 연속 요청 429 RATE_LIMITED,
    /auth/kakao/login 11번째 연속 요청 429 RATE_LIMITED를 확인합니다.
    """
    repo = setup_ops_test_env
    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    headers = {"X-Dev-User": "rateUser"}
    transport = ASGITransport(app=app)

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. POST /analyses: 분당 3회 허용, 4번째 429 RATE_LIMITED
            for i in range(3):
                files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
                r = await client.post(
                    "/analyses",
                    files=files,
                    data={"violation_type": "center_line"},
                    headers=headers,
                )
                assert r.status_code == 202
                repo.update_analysis(r.json()["analysis_id"], {"status": "completed"})

            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r4 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r4.status_code == 429
            assert r4.json()["error"]["code"] == "RATE_LIMITED"

            # 2. /auth/kakao/login: IP당 분당 10회 허용, 11번째 429 RATE_LIMITED
            reset_rate_limiter()
            for i in range(10):
                r_login = await client.get("/auth/kakao/login", follow_redirects=False)
                assert r_login.status_code == 302

            r_login_11 = await client.get("/auth/kakao/login", follow_redirects=False)
            assert r_login_11.status_code == 429
            assert r_login_11.json()["error"]["code"] == "RATE_LIMITED"


def _set_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


@pytest.mark.asyncio
async def test_run_cleanup_all_rules_and_dry_run(
    setup_ops_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    """정리 작업(run_cleanup)의 모든 규칙과 dry_run=True 동작을 검증합니다:
    - 25시간 전 awaiting_inputs 분석 -> expired 전환, 세션 폴더 삭제, 체크포인트 삭제 호출, 구독자 expired 이벤트
    - 2시간 전 awaiting_inputs 분석 -> 유지
    - 40분 전 영상 파일이 남은 running 세션 폴더 -> 영상 파일만 삭제, 후보 프레임 폴더는 유지
    - DB에 없는 20분 전 세션 폴더 -> 삭제, 5분 전 폴더 -> 유지
    - dry_run=True -> 파일·DB 상태 그대로이고 대상 목록만 반환
    """
    repo = setup_ops_test_env
    now = datetime(2026, 10, 13, 12, 0, 0, tzinfo=timezone.utc)
    set_current_now_fn(lambda: now)
    repo.set_now_fn(lambda: now)

    session_base = Path(settings.SESSION_TMP_DIR)
    user = repo.find_or_create_user("kakao", "cleanup_user")
    uid = user["id"]

    # 1. 25시간 전 awaiting_inputs 분석
    a_expired = "10000000-0000-0000-0000-000000000001"
    t_25h_ago = (now - timedelta(hours=25)).isoformat()
    repo.analyses[a_expired] = {
        "id": a_expired,
        "user_id": uid,
        "violation_type": "center_line",
        "status": "awaiting_inputs",
        "regenerate_count": 0,
        "created_at": t_25h_ago,
        "updated_at": t_25h_ago,
    }
    dir_expired = session_base / a_expired
    dir_expired.mkdir(parents=True)
    (dir_expired / "cand.jpg").write_bytes(b"img")
    _set_mtime(dir_expired, now - timedelta(hours=25))

    # 2. 2시간 전 awaiting_inputs 분석 (유지 대상)
    a_active = "20000000-0000-0000-0000-000000000002"
    t_2h_ago = (now - timedelta(hours=2)).isoformat()
    repo.analyses[a_active] = {
        "id": a_active,
        "user_id": uid,
        "violation_type": "center_line",
        "status": "awaiting_inputs",
        "regenerate_count": 0,
        "created_at": t_2h_ago,
        "updated_at": t_2h_ago,
    }
    dir_active = session_base / a_active
    dir_active.mkdir(parents=True)
    (dir_active / "cand.jpg").write_bytes(b"img")
    _set_mtime(dir_active, now - timedelta(hours=2))

    # 3. 40분 전 영상 파일이 남은 running 세션 폴더 (영상만 삭제, 후보 프레임 폴더는 유지)
    a_running = "30000000-0000-0000-0000-000000000003"
    t_40m_ago = (now - timedelta(minutes=40)).isoformat()
    repo.analyses[a_running] = {
        "id": a_running,
        "user_id": uid,
        "violation_type": "lane_change",
        "status": "running",
        "regenerate_count": 0,
        "created_at": t_40m_ago,
        "updated_at": t_40m_ago,
    }
    dir_running = session_base / a_running
    cand_subdir = dir_running / "candidates"
    cand_subdir.mkdir(parents=True)
    cand_img = cand_subdir / "cand_000.jpg"
    cand_img.write_bytes(b"frame")
    old_video = dir_running / "source.mp4"
    old_video.write_bytes(b"video")
    _set_mtime(old_video, now - timedelta(minutes=40))
    _set_mtime(cand_img, now - timedelta(minutes=40))
    _set_mtime(dir_running, now - timedelta(minutes=40))

    # 4. DB에 없는 20분 전 세션 폴더 (삭제 대상) & 5분 전 세션 폴더 (유지 대상)
    orphan_old_id = "40000000-0000-0000-0000-000000000004"
    dir_orphan_old = session_base / orphan_old_id
    dir_orphan_old.mkdir(parents=True)
    _set_mtime(dir_orphan_old, now - timedelta(minutes=20))

    orphan_young_id = "50000000-0000-0000-0000-000000000005"
    dir_orphan_young = session_base / orphan_young_id
    dir_orphan_young.mkdir(parents=True)
    _set_mtime(dir_orphan_young, now - timedelta(minutes=5))

    # SSE 구독자 등록 (a_expired)
    sub_entry = event_manager.register_queue(a_expired)
    _, sub_q = sub_entry

    monkeypatch.setattr(settings, "CHECKPOINTER", "postgres")
    deleted_threads: list[str] = []

    with patch(
        "app.services.cleanup.delete_thread_checkpoints",
        side_effect=lambda tid: deleted_threads.append(tid),
    ):
        # A. dry_run=True 검증: 아무것도 삭제·변경되지 않고 대상 목록만 반환
        dry_summary = run_cleanup(now=now, dry_run=True)
        assert dry_summary["dry_run"] is True
        assert dry_summary["targets"]["expired_analyses"] == [a_expired]
        assert dry_summary["targets"]["orphan_dirs"] == [orphan_old_id]
        assert dry_summary["targets"]["expired_video_files"] == [f"{a_running}/source.mp4"]
        assert repo.get_analysis(a_expired)["status"] == "awaiting_inputs"
        assert dir_expired.exists()
        assert old_video.exists()
        assert dir_orphan_old.exists()
        assert dir_orphan_young.exists()
        assert deleted_threads == []
        assert sub_q.empty()

        # B. dry_run=False 검증: 실제 정리 수행
        real_summary = run_cleanup(now=now, dry_run=False)
        assert real_summary["dry_run"] is False
        assert real_summary["expired_analyses_count"] == 1
        assert real_summary["deleted_orphan_dirs_count"] == 1
        assert real_summary["expired_video_files_count"] == 1

        # 25시간 전 분석 -> status="expired", 폴더 삭제, 체크포인트 삭제 호출, expired SSE 이벤트 발행
        assert repo.get_analysis(a_expired)["status"] == "expired"
        assert not dir_expired.exists()
        assert deleted_threads == [a_expired]
        await asyncio.sleep(0.01)
        assert not sub_q.empty()
        ev = sub_q.get_nowait()
        assert ev["event"] == "expired"

        # 2시간 전 분석 -> 그대로 유지
        assert repo.get_analysis(a_active)["status"] == "awaiting_inputs"
        assert dir_active.exists()

        # 40분 전 영상이 있던 running 폴더 -> 영상만 지워지고 후보 프레임 폴더는 유지
        assert not old_video.exists()
        assert cand_subdir.exists()
        assert cand_img.exists()

        # DB에 없는 20분 전 폴더 -> 삭제, 5분 전 폴더 -> 유지
        assert not dir_orphan_old.exists()
        assert dir_orphan_young.exists()

    event_manager.unregister_queue(a_expired, sub_entry)


@pytest.mark.asyncio
async def test_admin_cleanup_endpoint_auth(monkeypatch: pytest.MonkeyPatch):
    """/admin/cleanup: ADMIN_API_KEY 미설정 시 404, 키 없음·틀림 시 403, 일치 시 200 반환을 확인합니다."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 키 미설정 -> 404
        monkeypatch.setattr(settings, "ADMIN_API_KEY", "")
        r_404 = await client.post("/admin/cleanup")
        assert r_404.status_code == 404

        # 2. 키 설정 후 헤더 누락 -> 403
        monkeypatch.setattr(settings, "ADMIN_API_KEY", "test_admin_secret_key_value")
        r_no_key = await client.post("/admin/cleanup")
        assert r_no_key.status_code == 403

        # 3. 틀린 키 -> 403
        r_wrong_key = await client.post(
            "/admin/cleanup",
            headers={"X-Admin-Key": "wrong_admin_key"},
        )
        assert r_wrong_key.status_code == 403

        # 4. 올바른 키 (dry_run=true) -> 200
        r_ok = await client.post(
            "/admin/cleanup?dry_run=true",
            headers={"X-Admin-Key": "test_admin_secret_key_value"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["dry_run"] is True
        assert "targets" in body


def _parse_sse_text(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                ev_data = json.loads(line[len("data: ") :])
        if ev_name:
            events.append((ev_name, ev_data))
    return events


@pytest.mark.asyncio
async def test_sse_snapshot_for_awaiting_review_and_completed(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """SSE snapshot: awaiting_review 상태 분석에 연결하면 첫 이벤트가 snapshot이고 draft와 regenerate_left 포함,
    completed 분석에 연결하면 snapshot 한 번 보내고 즉시 종료하는지 확인합니다.
    """
    repo = setup_ops_test_env
    user = repo.find_or_create_user("dev", "sseUser")
    uid = user["id"]
    headers = {"X-Dev-User": "sseUser"}

    # 1. awaiting_review 분석 + 체크포인트(또는 분석 상태)의 draft 확인
    a_review_id = "aaaaaaaa-0000-0000-0000-000000000001"
    sample_draft = {
        "title": "[중앙선 침범 의심 신고] 테헤란로 123",
        "body": "중앙선을 침범한 것으로 보입니다.",
        "legal_basis": [{"law_name": "도로교통법", "article_no": "13", "paragraph_no": 3}],
    }
    sample_cand = {"violation_type": "center_line", "confidence": 0.9}
    repo.create_analysis(
        {
            "id": a_review_id,
            "user_id": uid,
            "violation_type": "center_line",
            "status": "awaiting_review",
            "ai_candidate": sample_cand,
            "regenerate_count": 0,
            "draft": sample_draft,
        }
    )
    # 이전 메모리 history가 있어도 중복 전송되지 않아야 함
    event_manager.publish(a_review_id, "node", {"step": "old_step", "status": "done"})

    async def _trigger_complete_soon():
        await asyncio.sleep(0.05)
        event_manager.publish(a_review_id, "completed", {"report_id": "rep-1"})

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        asyncio.create_task(_trigger_complete_soon())
        resp_review = await client.get(f"/analyses/{a_review_id}/events", headers=headers)
        assert resp_review.status_code == 200
        parsed = _parse_sse_text(resp_review.text)
        # 첫 이벤트는 snapshot, 그 뒤 실시간 completed 이벤트 (이전 history인 old_step은 재전송 안 됨)
        assert [ev[0] for ev in parsed] == ["snapshot", "completed"]
        snap_payload = parsed[0][1]
        assert snap_payload["status"] == "awaiting_review"
        assert snap_payload["draft"] == sample_draft
        assert snap_payload["regenerate_left"] == 1
        assert snap_payload["ai_candidate"] == sample_cand

        # 2. completed 분석에 연결하면 snapshot 한 번 보내고 즉시 종료
        a_done_id = "bbbbbbbb-0000-0000-0000-000000000002"
        repo.create_analysis(
            {
                "id": a_done_id,
                "user_id": uid,
                "violation_type": "lane_change",
                "status": "completed",
                "regenerate_count": 1,
            }
        )
        resp_done = await client.get(f"/analyses/{a_done_id}/events", headers=headers)
        assert resp_done.status_code == 200
        parsed_done = _parse_sse_text(resp_done.text)
        assert len(parsed_done) == 1
        assert parsed_done[0][0] == "snapshot"
        assert parsed_done[0][1]["status"] == "completed"
        assert parsed_done[0][1]["regenerate_left"] == 0


@pytest.mark.asyncio
async def test_request_logging_middleware_masks_query_and_cookies(
    setup_ops_test_env: InMemoryAnalysisRepository,
    caplog: pytest.LogCaptureFixture,
):
    """요청 로그: 응답에 X-Request-ID 헤더가 포함되고,
    로그 한 줄에 request_id, method, path, status, ms, user_id 앞 8자가 찍히며,
    쿼리 파라미터 값(?code=secret_code_123)과 쿠키 값이 절대 찍히지 않는지 확인합니다.
    """
    repo = setup_ops_test_env
    user = repo.find_or_create_user("kakao", "log_test_user")
    uid = str(user["id"])
    secret_cookie_token = create_session_token(uid)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        client.cookies.set(SESSION_COOKIE_NAME, secret_cookie_token)
        with caplog.at_level(logging.INFO, logger="app.main"):
            resp = await client.get("/me?code=secret_code_123&token=top_secret_query_val")

        assert resp.status_code == 200
        req_id = resp.headers.get("X-Request-ID")
        assert req_id is not None and len(req_id) > 0

        log_text = caplog.text
        assert f"request_id={req_id}" in log_text
        assert "method=GET" in log_text
        assert "path=/me" in log_text
        assert "status=200" in log_text
        assert f"user_id={uid[:8]}" in log_text

        # 쿼리 문자열 값과 쿠키 토큰 값이 로그에 없어야 함
        assert "secret_code_123" not in log_text
        assert "top_secret_query_val" not in log_text
        assert secret_cookie_token not in log_text


@pytest.mark.asyncio
async def test_cleanup_boundary_values(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """정리 작업 경계값 테스트(시각 주입, 각 경계의 바로 안쪽·바깥쪽):
    - 미완료 분석 updated_at 23시간 59분 전 -> 유지, 24시간 1분 전 -> expired
    - 세션 폴더의 영상 파일 29분 전 -> 유지, 31분 전 -> 삭제
    - DB에 없는 폴더 9분 전 -> 유지, 11분 전 -> 삭제
    """
    repo = setup_ops_test_env
    now = datetime(2026, 10, 13, 15, 0, 0, tzinfo=timezone.utc)
    set_current_now_fn(lambda: now)
    repo.set_now_fn(lambda: now)

    session_base = Path(settings.SESSION_TMP_DIR)
    user = repo.find_or_create_user("kakao", "boundary_user")
    uid = user["id"]

    # 1. 미완료 분석 updated_at: 23시간 59분(유지) vs 24시간 1분(expired)
    a_23h59m = "b0000000-0000-0000-0000-000000000001"
    t_23h59m = (now - timedelta(hours=23, minutes=59)).isoformat()
    repo.analyses[a_23h59m] = {
        "id": a_23h59m,
        "user_id": uid,
        "violation_type": "center_line",
        "status": "awaiting_inputs",
        "regenerate_count": 0,
        "created_at": t_23h59m,
        "updated_at": t_23h59m,
    }
    dir_23h59m = session_base / a_23h59m
    dir_23h59m.mkdir(parents=True)
    _set_mtime(dir_23h59m, now - timedelta(hours=23, minutes=59))

    a_24h01m = "b0000000-0000-0000-0000-000000000002"
    t_24h01m = (now - timedelta(hours=24, minutes=1)).isoformat()
    repo.analyses[a_24h01m] = {
        "id": a_24h01m,
        "user_id": uid,
        "violation_type": "center_line",
        "status": "awaiting_inputs",
        "regenerate_count": 0,
        "created_at": t_24h01m,
        "updated_at": t_24h01m,
    }
    dir_24h01m = session_base / a_24h01m
    dir_24h01m.mkdir(parents=True)
    _set_mtime(dir_24h01m, now - timedelta(hours=24, minutes=1))

    # 2. 세션 폴더의 영상 파일: 29분(유지) vs 31분(삭제)
    a_vid_test = "b0000000-0000-0000-0000-000000000003"
    t_1h = (now - timedelta(hours=1)).isoformat()
    repo.analyses[a_vid_test] = {
        "id": a_vid_test,
        "user_id": uid,
        "violation_type": "lane_change",
        "status": "running",
        "regenerate_count": 0,
        "created_at": t_1h,
        "updated_at": t_1h,
    }
    dir_vid_test = session_base / a_vid_test
    dir_vid_test.mkdir(parents=True)
    vid_29m = dir_vid_test / "video_29m.mp4"
    vid_31m = dir_vid_test / "video_31m.mp4"
    vid_29m.write_bytes(b"v29")
    vid_31m.write_bytes(b"v31")
    _set_mtime(vid_29m, now - timedelta(minutes=29))
    _set_mtime(vid_31m, now - timedelta(minutes=31))
    _set_mtime(dir_vid_test, now - timedelta(hours=1))

    # 3. DB에 없는 폴더: 9분(유지) vs 11분(삭제)
    orphan_9m_id = "b0000000-0000-0000-0000-000000000004"
    dir_orphan_9m = session_base / orphan_9m_id
    dir_orphan_9m.mkdir(parents=True)
    _set_mtime(dir_orphan_9m, now - timedelta(minutes=9))

    orphan_11m_id = "b0000000-0000-0000-0000-000000000005"
    dir_orphan_11m = session_base / orphan_11m_id
    dir_orphan_11m.mkdir(parents=True)
    _set_mtime(dir_orphan_11m, now - timedelta(minutes=11))

    summary = run_cleanup(now=now, dry_run=False)

    # 미완료 분석 경계 확인
    assert repo.get_analysis(a_23h59m)["status"] == "awaiting_inputs"
    assert dir_23h59m.exists()
    assert repo.get_analysis(a_24h01m)["status"] == "expired"
    assert not dir_24h01m.exists()
    assert summary["targets"]["expired_analyses"] == [a_24h01m]

    # 영상 파일 경계 확인
    assert vid_29m.exists()
    assert not vid_31m.exists()
    assert summary["targets"]["expired_video_files"] == [f"{a_vid_test}/video_31m.mp4"]

    # 고아 폴더 경계 확인
    assert dir_orphan_9m.exists()
    assert not dir_orphan_11m.exists()
    assert summary["targets"]["orphan_dirs"] == [orphan_11m_id]


@pytest.mark.asyncio
async def test_daily_limit_utc_midnight_boundary(
    setup_ops_test_env: InMemoryAnalysisRepository,
):
    """하루 경계 시각 테스트: UTC 23:59:59에 10건 -> 같은 시각 11번째 429,
    2초 뒤인 다음 날 UTC 00:00:01에는 202로 통과하는지 검증합니다.
    """
    repo = setup_ops_test_env
    t_before_midnight = datetime(2026, 10, 13, 23, 59, 59, tzinfo=timezone.utc)
    t_after_midnight = datetime(2026, 10, 14, 0, 0, 1, tzinfo=timezone.utc)
    current_clock = [t_before_midnight]
    set_current_now_fn(lambda: current_clock[0])
    repo.set_now_fn(lambda: current_clock[0])

    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    headers = {"X-Dev-User": "midnightUser"}
    transport = ASGITransport(app=app)

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for _ in range(10):
                reset_rate_limiter()
                files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
                r = await client.post(
                    "/analyses",
                    files=files,
                    data={"violation_type": "center_line"},
                    headers=headers,
                )
                assert r.status_code == 202
                repo.update_analysis(r.json()["analysis_id"], {"status": "completed"})

            # UTC 23:59:59에 11번째 요청 -> 429 DAILY_LIMIT_EXCEEDED
            reset_rate_limiter()
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_11 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r_11.status_code == 429
            assert r_11.json()["error"]["code"] == "DAILY_LIMIT_EXCEEDED"

            # UTC 00:00:01 (2초 뒤) -> 202 통과
            current_clock[0] = t_after_midnight
            reset_rate_limiter()
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_next = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers,
            )
            assert r_next.status_code == 202


@pytest.mark.asyncio
async def test_rejected_requests_leave_no_trace_in_db_or_session_dir(
    setup_ops_test_env: InMemoryAnalysisRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    """거절된 요청은 흔적이 없다: 429(DAILY_LIMIT_EXCEEDED, SERVICE_DAILY_LIMIT)와
    409(ANALYSIS_IN_PROGRESS) 각각에서 요청 전후로 analyses 행 수와 SESSION_TMP_DIR 아래 폴더 목록이 같음을 확인합니다.
    """
    repo = setup_ops_test_env
    session_base = Path(settings.SESSION_TMP_DIR)
    video_bytes = make_dummy_video_bytes(duration_sec=4.0)
    transport = ASGITransport(app=app)

    def _list_session_dirs() -> list[str]:
        return sorted(p.name for p in session_base.iterdir() if p.is_dir())

    with patch("app.api.analyses.start_phase1_async"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. 409 ANALYSIS_IN_PROGRESS 검증
            headers_u1 = {"X-Dev-User": "traceUser1"}
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_ok = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers_u1,
            )
            assert r_ok.status_code == 202
            a1_id = r_ok.json()["analysis_id"]
            repo.update_analysis(a1_id, {"status": "awaiting_inputs"})

            before_count_409 = len(repo.analyses)
            before_dirs_409 = _list_session_dirs()

            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_409 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers_u1,
            )
            assert r_409.status_code == 409
            assert r_409.json()["error"]["code"] == "ANALYSIS_IN_PROGRESS"
            assert len(repo.analyses) == before_count_409
            assert _list_session_dirs() == before_dirs_409

            # 2. 429 DAILY_LIMIT_EXCEEDED 검증
            repo.update_analysis(a1_id, {"status": "completed"})
            monkeypatch.setattr(settings, "DAILY_ANALYSIS_LIMIT", 1)
            reset_rate_limiter()

            before_count_user_429 = len(repo.analyses)
            before_dirs_user_429 = _list_session_dirs()

            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_user_429 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers_u1,
            )
            assert r_user_429.status_code == 429
            assert r_user_429.json()["error"]["code"] == "DAILY_LIMIT_EXCEEDED"
            assert len(repo.analyses) == before_count_user_429
            assert _list_session_dirs() == before_dirs_user_429

            # 3. 429 SERVICE_DAILY_LIMIT 검증
            monkeypatch.setattr(settings, "DAILY_ANALYSIS_LIMIT", 10)
            monkeypatch.setattr(settings, "GLOBAL_DAILY_ANALYSIS_LIMIT", 1)
            headers_u2 = {"X-Dev-User": "traceUser2"}
            reset_rate_limiter()

            before_count_global_429 = len(repo.analyses)
            before_dirs_global_429 = _list_session_dirs()

            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            r_global_429 = await client.post(
                "/analyses",
                files=files,
                data={"violation_type": "center_line"},
                headers=headers_u2,
            )
            assert r_global_429.status_code == 429
            assert r_global_429.json()["error"]["code"] == "SERVICE_DAILY_LIMIT"
            assert len(repo.analyses) == before_count_global_429
            assert _list_session_dirs() == before_dirs_global_429


def test_safe_delete_rejects_outside_session_tmp_dir(tmp_path: Path):
    """safe_delete가 SESSION_TMP_DIR 밖 경로(tmp_path의 다른 폴더에 만든 파일·폴더)를 거절하고
    그 파일과 폴더가 그대로 남아 있는지 확인합니다.
    """
    from app.graph.nodes import safe_delete

    outside_dir = tmp_path / "outside_folder"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_file = outside_dir / "important_eval_video.mp4"
    outside_file.write_bytes(b"must_not_be_deleted")

    session_base = Path(settings.SESSION_TMP_DIR)
    valid_session_dir = session_base / "some-session-id"
    valid_session_dir.mkdir(parents=True, exist_ok=True)

    # 1. target_path가 외부 파일이고 session_dir도 외부인 경우 -> 거절
    deleted_1, warn_1 = safe_delete(outside_file, session_dir=outside_dir, is_dir=False)
    assert deleted_1 is False
    assert warn_1 is not None
    assert outside_file.exists()

    # 2. target_path가 외부 파일이고 session_dir은 유효한 세션 폴더인 경우 -> 거절
    deleted_2, warn_2 = safe_delete(outside_file, session_dir=valid_session_dir, is_dir=False)
    assert deleted_2 is False
    assert warn_2 is not None
    assert outside_file.exists()

    # 3. target_path가 외부 디렉토리 자체인 경우 -> 거절
    deleted_3, warn_3 = safe_delete(outside_dir, session_dir=outside_dir, is_dir=True)
    assert deleted_3 is False
    assert warn_3 is not None
    assert outside_dir.exists()
    assert outside_file.exists()

    # 4. SESSION_TMP_DIR 루트 자체를 지우려 하는 경우 -> 거절
    deleted_4, warn_4 = safe_delete(session_base, session_dir=session_base, is_dir=True)
    assert deleted_4 is False
    assert warn_4 is not None
    assert session_base.exists()

