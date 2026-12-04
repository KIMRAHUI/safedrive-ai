import asyncio
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import tempfile
import uuid
import zipfile
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.db.repository import (
    InMemoryAnalysisRepository,
    set_current_now_fn,
    set_repository_instance,
)
from app.graph.checkpointer import reset_memory_checkpointer
from app.graph.nodes import build_evidence, finalize, get_session_dir
from app.main import app
from app.rate_limit import reset_rate_limiter
from app.services.cleanup import reset_cleanup_timer, run_cleanup
from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    build_template_draft,
    validate_draft,
)
from app.services.event_manager import event_manager


@pytest.fixture(autouse=True)
def setup_test_env(tmp_path, monkeypatch):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_dir))
    monkeypatch.setattr(settings, "APP_ENV", "local")
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")

    repo = InMemoryAnalysisRepository()
    set_repository_instance(repo)
    set_current_now_fn(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()

    yield repo


# ---------------------------------------------------------------------------
# 1. Draft v7 Validation and Template Tests
# ---------------------------------------------------------------------------
def test_draft_v7_validation_and_template_both_modes():
    candidates = [{
        "chunk_id": "road_traffic_act:14:5",
        "citation": "도로교통법 제14조 제5항",
        "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        "is_required": True,
        "article_no": "14",
        "paragraph_no": 5,
    }]

    # Photos 4 mode template & validation
    d_input_photos = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-20T14:30:00+09:00",
        location={"road_address": "서울특별시 중구 세종대로 110"},
        plate_number="12가3456",
        evidence=[
            EvidenceScene(file_name=f"증거{i}.jpg", time_sec=float(i))
            for i in range(1, 5)
        ],
        evidence_mode="photos4",
    )
    tmpl_photos = build_template_draft(d_input_photos, candidates)
    assert "첨부한 증거1.jpg, 증거2.jpg, 증거3.jpg, 증거4.jpg에서" in tmpl_photos.body
    assert "첨부한 증거 사진 4장을 확인하시어" in tmpl_photos.body
    assert "영상" not in tmpl_photos.body
    issues_photos = validate_draft(tmpl_photos, d_input_photos, candidates)
    assert not issues_photos

    # Video Photos 3 mode template & validation
    d_input_video = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-20T14:30:00+09:00",
        location={"road_address": "서울특별시 중구 세종대로 110"},
        plate_number="12가3456",
        evidence=[
            EvidenceScene(file_name=f"증거{i}.jpg", time_sec=float(i))
            for i in range(1, 4)
        ],
        evidence_mode="video_photos3",
    )
    tmpl_video = build_template_draft(d_input_video, candidates)
    assert "첨부한 영상과 증거1.jpg, 증거2.jpg, 증거3.jpg" in tmpl_video.body
    assert "첨부한 영상 1개와 증거 사진 3장" in tmpl_video.body
    assert "영상" in tmpl_video.body
    issues_video = validate_draft(tmpl_video, d_input_video, candidates)
    assert not issues_video


def test_draft_v7_validation_failures():
    candidates = [{
        "chunk_id": "road_traffic_act:14:5",
        "citation": "도로교통법 제14조 제5항",
        "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        "is_required": True,
        "article_no": "14",
        "paragraph_no": 5,
    }]

    # 1. Missing evidence scene citation (only cited 증거1, 증거2 but selected 3)
    d_input = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-20T14:30:00+09:00",
        location={"road_address": "세종대로"},
        plate_number="12가3456",
        evidence=[
            EvidenceScene(file_name=f"증거{i}.jpg", time_sec=float(i))
            for i in range(1, 4)
        ],
        evidence_mode="video_photos3",
    )
    bad_llm = DraftLLMOutput(
        title="[신고] 차로변경 위반 의심",
        body=(
            "2026년 10월 20일 14:30경 세종대로 부근에서 차로변경 위반 의심 상황을 신고합니다.\n\n"
            "첨부한 영상과 증거1.jpg, 증거2.jpg에서 백색실선을 넘어 변경하는 것으로 보이는 장면이 있습니다.\n\n"
            "관련 조항은 도로교통법 제14조 제5항입니다. 안전표지가 표시하는 행위를 하여서는 아니 됩니다.\n\n"
            "위반 의심 차량의 번호는 12가3456입니다. 첨부한 영상과 증거 사진을 확인하시어 검토해 주시기를 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5"],
        basis_reasons={"road_traffic_act:14:5": "차로변경 규정"},
    )
    issues = validate_draft(bad_llm, d_input, candidates)
    assert any("일치하지 않습니다" in iss for iss in issues)

    # 2. Video mode lacking '영상' mention
    bad_llm_no_video = DraftLLMOutput(
        title="[신고] 차로변경 위반 의심",
        body=(
            "2026년 10월 20일 14:30경 세종대로 부근에서 차로변경 위반 의심 상황을 신고합니다.\n\n"
            "증거1.jpg, 증거2.jpg, 증거3.jpg 장면에서 백색실선을 넘어 변경하는 것으로 보이는 장면이 있습니다.\n\n"
            "관련 조항은 도로교통법 제14조 제5항입니다. 안전표지가 표시하는 행위를 하여서는 아니 됩니다.\n\n"
            "위반 의심 차량의 번호는 12가3456입니다. 첨부한 사진들을 확인하시어 검토해 주시기를 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5"],
        basis_reasons={"road_traffic_act:14:5": "차로변경 규정"},
    )
    issues_no_video = validate_draft(bad_llm_no_video, d_input, candidates)
    assert any("영상" in iss for iss in issues_no_video)

    # 3. Photos mode (photos4) containing '영상' mention -> rejected by Rule 8
    d_input_photos4 = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-20T14:30:00+09:00",
        location={"road_address": "세종대로"},
        plate_number="12가3456",
        evidence=[
            EvidenceScene(file_name=f"증거{i}.jpg", time_sec=float(i))
            for i in range(1, 5)
        ],
        evidence_mode="photos4",
    )
    bad_llm_photos_with_video = DraftLLMOutput(
        title="[신고] 차로변경 위반 의심",
        body=(
            "2026년 10월 20일 14시 30분경 세종대로 부근에서 있었던 교통법규 위반 의심 상황을 신고합니다.\n\n"
            "첨부한 영상의 증거1.jpg, 증거2.jpg, 증거3.jpg, 증거4.jpg 장면에서 진로변경이 제한된 구간에서 차로를 변경하는 것으로 보이는 장면이 있습니다.\n\n"
            "관련 조항은 도로교통법 제14조 제5항입니다. 이 조항은 안전표지로 진로변경이 금지된 곳에서 진로를 변경하지 않도록 정하고 있습니다.\n\n"
            "위반 의심 차량의 번호는 12가3456입니다. 첨부한 증거 사진 4장과 영상을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5"],
        basis_reasons={"road_traffic_act:14:5": "차로변경 규정"},
    )
    issues_photos_with_video = validate_draft(bad_llm_photos_with_video, d_input_photos4, candidates)
    assert any("사진 모드(photos4)" in iss and "영상" in iss for iss in issues_photos_with_video)


# ---------------------------------------------------------------------------
# 2. build_evidence & finalize & abort: Video Preservation vs Deletion
# ---------------------------------------------------------------------------
def test_build_evidence_photos_mode_deletes_video(tmp_path):
    analysis_id = "test-ana-photos"
    s_dir = get_session_dir(analysis_id)
    s_dir.mkdir(parents=True, exist_ok=True)
    video_file = s_dir / "sample.mp4"
    video_file.write_bytes(b"dummy video data")

    state = {
        "analysis_id": analysis_id,
        "video_path": str(video_file),
        "evidence_mode": "photos4",
        "violation_type": "lane_change",
        "evidence": [{"file_name": "증거1.jpg", "time_sec": 1.0, "source": "user"}],
        "intake": {},
    }

    res = build_evidence(state)
    assert res["video_path"] is None
    # Video file must be deleted immediately in photos4 mode
    assert not video_file.exists()


def test_build_evidence_video_mode_preserves_video(tmp_path):
    analysis_id = "test-ana-video"
    s_dir = get_session_dir(analysis_id)
    s_dir.mkdir(parents=True, exist_ok=True)
    video_file = s_dir / "sample.mp4"
    video_file.write_bytes(b"dummy video data")

    state = {
        "analysis_id": analysis_id,
        "video_path": str(video_file),
        "evidence_mode": "video_photos3",
        "violation_type": "lane_change",
        "evidence": [{"file_name": "증거1.jpg", "time_sec": 1.0, "source": "user"}],
        "intake": {},
    }

    res = build_evidence(state)
    ev_dir = s_dir / "evidence"
    preserved_video = ev_dir / "영상.mp4"

    # In video mode, video must be moved into evidence/ and preserved
    assert preserved_video.exists()
    assert res["evidence_video_path"] == str(preserved_video)

    # finalize preserves evidence/ directory
    fin_state = {
        "analysis_id": analysis_id,
        "review_action": "approve",
        "draft": {"title": "제목", "body": "본문"},
    }
    fin_res = finalize(fin_state)
    assert preserved_video.exists()

    # abort deletes whole session dir
    abort_state = {
        "analysis_id": analysis_id,
        "review_action": "abort",
    }
    finalize(abort_state)
    assert not s_dir.exists()


# ---------------------------------------------------------------------------
# 3. Cleanup 30-minute Expiration for Videos
# ---------------------------------------------------------------------------
def test_cleanup_deletes_completed_session_after_30_minutes(setup_test_env):
    repo = setup_test_env
    analysis_id = "ana-cleanup-30m"
    s_dir = get_session_dir(analysis_id)
    ev_dir = s_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "증거1.jpg").write_bytes(b"image")
    (ev_dir / "영상.mp4").write_bytes(b"video")

    created_time = datetime.now(timezone.utc) - timedelta(minutes=35)
    repo.create_analysis({
        "id": analysis_id,
        "user_id": "u1",
        "status": "completed",
        "created_at": created_time,
        "updated_at": created_time,
    })

    # Set file and folder mtime to 35 minutes ago
    ts = (created_time).timestamp()
    os.utime(s_dir, (ts, ts))

    run_cleanup()

    # Should be deleted because it is completed and 30 minutes expired
    assert not s_dir.exists()


# ---------------------------------------------------------------------------
# 4. Inputs Submission: evidence_mode & scene limits & 150MB check
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_submit_inputs_evidence_mode_and_limits(setup_test_env):
    repo = setup_test_env
    analysis_id = "ana-inputs-limits"
    dev_user = repo.find_or_create_user(provider="dev", provider_user_id="dev1")
    user_id = str(dev_user["id"])
    s_dir = get_session_dir(analysis_id)
    s_dir.mkdir(parents=True, exist_ok=True)
    (s_dir / "video.mp4").write_bytes(b"small video")

    repo.create_analysis({
        "id": analysis_id,
        "user_id": user_id,
        "status": "awaiting_inputs",
        "violation_type": "lane_change",
    })

    # Mock graph state to allow candidate times 1.0, 2.0, 3.0, 4.0
    mock_frames = [{"index": i, "t_sec": float(i)} for i in range(1, 5)]
    with patch("app.api.analyses.build_graph") as mock_bg:
        mock_graph = mock_bg.return_value
        mock_graph.get_state.return_value.values = {
            "candidate_frames": mock_frames,
            "recommended_times": [1.0, 2.0, 3.0, 4.0],
        }

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Invalid evidence_mode
            res_invalid_mode = await client.post(
                f"/analyses/{analysis_id}/inputs",
                headers={"X-Dev-User": "dev1"},
                json={
                    "action": "continue",
                    "times": [1.0, 2.0],
                    "evidence_mode": "invalid_mode",
                },
            )
            assert res_invalid_mode.status_code == 400
            assert res_invalid_mode.json()["error"]["code"] == "INVALID_EVIDENCE_MODE"

            # 2. photos4 mode: 5 frames -> TOO_MANY_FRAMES
            res_too_many_p = await client.post(
                f"/analyses/{analysis_id}/inputs",
                headers={"X-Dev-User": "dev1"},
                json={
                    "action": "continue",
                    "times": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "evidence_mode": "photos4",
                },
            )
            assert res_too_many_p.status_code == 400
            assert res_too_many_p.json()["error"]["code"] == "TOO_MANY_FRAMES"

            # 3. video_photos3 mode: 4 frames -> TOO_MANY_FRAMES
            res_too_many_v = await client.post(
                f"/analyses/{analysis_id}/inputs",
                headers={"X-Dev-User": "dev1"},
                json={
                    "action": "continue",
                    "times": [1.0, 2.0, 3.0, 4.0],
                    "evidence_mode": "video_photos3",
                },
            )
            assert res_too_many_v.status_code == 400
            assert res_too_many_v.json()["error"]["code"] == "TOO_MANY_FRAMES"

            # 4. video_photos3 mode: 150MB check
            with patch("os.path.getsize", return_value=155 * 1024 * 1024):
                res_large = await client.post(
                    f"/analyses/{analysis_id}/inputs",
                    headers={"X-Dev-User": "dev1"},
                    json={
                        "action": "continue",
                        "times": [1.0, 2.0, 3.0],
                        "evidence_mode": "video_photos3",
                    },
                )
                assert res_large.status_code == 400
                assert res_large.json()["error"]["code"] == "ATTACHMENT_TOO_LARGE"

            # 5. Valid video_photos3 mode (3 frames) -> 202 Accepted
            with patch("app.api.analyses.start_phase2_async") as mock_start2:
                res_ok = await client.post(
                    f"/analyses/{analysis_id}/inputs",
                    headers={"X-Dev-User": "dev1"},
                    json={
                        "action": "continue",
                        "times": [1.0, 2.0, 3.0],
                        "evidence_mode": "video_photos3",
                    },
                )
                assert res_ok.status_code == 202
                mock_start2.assert_called_once()
                assert mock_start2.call_args[0][4] == "video_photos3"


# ---------------------------------------------------------------------------
# 5. GET /analyses/{id}/evidence.zip & Detail (evidence_expires_at)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_evidence_zip_endpoint(setup_test_env):
    repo = setup_test_env
    analysis_id = "ana-zip-test"
    dev_user = repo.find_or_create_user(provider="dev", provider_user_id="dev1")
    user_id = str(dev_user["id"])

    # Setup session dir and files
    s_dir = get_session_dir(analysis_id)
    ev_dir = s_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "증거1.jpg").write_bytes(b"JPEG_DATA_1")
    (ev_dir / "증거2.jpg").write_bytes(b"JPEG_DATA_2")
    (ev_dir / "영상.mp4").write_bytes(b"MP4_VIDEO_DATA")

    created_at = datetime.now(timezone.utc)
    repo.create_analysis({
        "id": analysis_id,
        "user_id": user_id,
        "status": "completed",
        "violation_type": "lane_change",
        "created_at": created_at,
        "updated_at": created_at,
    })

    repo.create_report({
        "id": str(uuid.uuid4()),
        "analysis_id": analysis_id,
        "user_id": user_id,
        "final": {
            "title": "신고 제목입니다",
            "body": "신고 본문 내용입니다",
            "evidence_mode": "video_photos3",
        },
    })

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 401 Unauthorized
        res_unauth = await client.get(f"/analyses/{analysis_id}/evidence.zip")
        assert res_unauth.status_code == 401

        # 2. 404 for different user
        res_diff = await client.get(
            f"/analyses/{analysis_id}/evidence.zip",
            headers={"X-Dev-User": "dev2"},
        )
        assert res_diff.status_code == 404

        # 3. 200 Success in video_photos3 mode
        res_zip = await client.get(
            f"/analyses/{analysis_id}/evidence.zip",
            headers={"X-Dev-User": "dev1"},
        )
        assert res_zip.status_code == 200
        assert res_zip.headers["content-type"] == "application/zip"
        assert "Content-Disposition" in res_zip.headers
        assert "filename*=UTF-8''" in res_zip.headers["Content-Disposition"]

        # Inspect ZIP content in memory
        zip_bytes = io.BytesIO(res_zip.content)
        with zipfile.ZipFile(zip_bytes, "r") as zf:
            namelist = zf.namelist()
            assert "신고서.txt" in namelist
            assert "증거1.jpg" in namelist
            assert "증거2.jpg" in namelist
            assert "영상.mp4" in namelist

            # Verify 신고서.txt has BOM and CRLF
            txt_raw = zf.read("신고서.txt")
            assert txt_raw.startswith(b"\xef\xbb\xbf")
            txt_decoded = txt_raw.decode("utf-8")
            assert "신고 제목입니다\r\n\r\n신고 본문 내용입니다" in txt_decoded

            # Verify 영상.mp4 compression type is ZIP_STORED (0)
            vid_info = zf.getinfo("영상.mp4")
            assert vid_info.compress_type == zipfile.ZIP_STORED

        # 4. Detail endpoint includes evidence_mode and evidence_expires_at
        res_detail = await client.get(
            f"/analyses/{analysis_id}",
            headers={"X-Dev-User": "dev1"},
        )
        assert res_detail.status_code == 200
        data = res_detail.json()
        assert data["evidence_mode"] == "video_photos3"
        assert data["evidence_expires_at"] is not None
        # Should be roughly 30 minutes in the future
        exp_dt = datetime.fromisoformat(data["evidence_expires_at"])
        assert exp_dt > datetime.now(timezone.utc)

        # 5. 410 Gone when expired
        repo.update_analysis(
            analysis_id,
            {"updated_at": datetime.now(timezone.utc) - timedelta(minutes=31)},
        )
        res_expired = await client.get(
            f"/analyses/{analysis_id}/evidence.zip",
            headers={"X-Dev-User": "dev1"},
        )
        assert res_expired.status_code == 410
        assert res_expired.json()["error"]["code"] == "EVIDENCE_EXPIRED"


# ---------------------------------------------------------------------------
# 6. T19-4 보완 테스트: (a), (b), (c), (d)
# ---------------------------------------------------------------------------
def test_a_moved_video_mtime_is_near_current(tmp_path):
    """(a) 옮긴 영상의 mtime이 현재 시각 근처로 갱신되는지 검증."""
    analysis_id = "test-ana-mtime"
    s_dir = get_session_dir(analysis_id)
    s_dir.mkdir(parents=True, exist_ok=True)
    video_file = s_dir / "old_upload.mp4"
    video_file.write_bytes(b"dummy video")

    # Set initial mtime to 2 hours ago
    two_hours_ago = (datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()
    os.utime(video_file, (two_hours_ago, two_hours_ago))
    assert abs(video_file.stat().st_mtime - two_hours_ago) < 2.0

    state = {
        "analysis_id": analysis_id,
        "video_path": str(video_file),
        "evidence_mode": "video_photos3",
        "violation_type": "lane_change",
        "evidence": [{"file_name": "증거1.jpg", "time_sec": 1.0, "source": "user"}],
        "intake": {},
    }

    build_evidence(state)
    ev_dir = s_dir / "evidence"
    preserved_video = ev_dir / "영상.mp4"
    assert preserved_video.exists()

    # mtime should be refreshed near current time (within 5 seconds)
    current_ts = datetime.now(timezone.utc).timestamp()
    assert abs(preserved_video.stat().st_mtime - current_ts) < 5.0


def test_b_cleanup_in_progress_evidence_preserved_at_31m_deleted_at_181m(setup_test_env):
    """(b) 진행 중 분석에서 evidence 영상은 31분에 유지, 181분에 삭제. evidence 밖 영상은 31분에 삭제."""
    repo = setup_test_env
    analysis_id = "test-ana-inprogress-cleanup"
    s_dir = get_session_dir(analysis_id)
    ev_dir = s_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)

    video_outside = s_dir / "upload_outside.mp4"
    video_outside.write_bytes(b"outside")
    video_inside = ev_dir / "영상.mp4"
    video_inside.write_bytes(b"inside")

    now = datetime(2026, 10, 22, 12, 0, 0, tzinfo=timezone.utc)
    # Set video mtimes to 31 minutes before `now`
    mtime_31m = (now - timedelta(minutes=31)).timestamp()
    os.utime(video_outside, (mtime_31m, mtime_31m))
    os.utime(video_inside, (mtime_31m, mtime_31m))

    repo.create_analysis({
        "id": analysis_id,
        "user_id": "u1",
        "status": "running",
        "created_at": now - timedelta(minutes=31),
        "updated_at": now - timedelta(minutes=31),
    })

    # Run cleanup at `now` (31 minutes elapsed)
    run_cleanup(now=now)

    # Outside video must be deleted (30m exceeded)
    assert not video_outside.exists()
    # Inside evidence video must be PRESERVED (180m not exceeded)
    assert video_inside.exists()

    # Now simulate 181 minutes elapsed for inside video
    mtime_181m = (now - timedelta(minutes=181)).timestamp()
    os.utime(video_inside, (mtime_181m, mtime_181m))

    run_cleanup(now=now)
    # Inside evidence video must now be deleted (180m exceeded)
    assert not video_inside.exists()


def test_c_cleanup_completed_preserves_at_29m_and_deletes_at_31m(setup_test_env):
    """(c) completed 분석은 29분에 유지, 31분에 폴더 삭제."""
    repo = setup_test_env
    analysis_id = "test-ana-completed-cleanup"
    s_dir = get_session_dir(analysis_id)
    ev_dir = s_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "증거1.jpg").write_bytes(b"image")
    (ev_dir / "영상.mp4").write_bytes(b"video")

    completed_at = datetime(2026, 10, 22, 12, 0, 0, tzinfo=timezone.utc)
    repo.create_analysis({
        "id": analysis_id,
        "user_id": "u1",
        "status": "completed",
        "created_at": completed_at,
        "updated_at": completed_at,
    })

    # 1. At 29 minutes after completion -> preserved
    now_29m = completed_at + timedelta(minutes=29)
    run_cleanup(now=now_29m)
    assert s_dir.exists()
    assert (ev_dir / "영상.mp4").exists()

    # 2. At 31 minutes after completion -> folder deleted
    now_31m = completed_at + timedelta(minutes=31)
    run_cleanup(now=now_31m)
    assert not s_dir.exists()


@pytest.mark.asyncio
async def test_d_evidence_video_available_flag(setup_test_env, caplog):
    """(d) evidence_video_available가 영상 있음/없음에서 각각 true/false인지, 파일 경로 비노출 검증."""
    repo = setup_test_env
    analysis_id = "ana-video-avail-test"
    dev_user = repo.find_or_create_user(provider="dev", provider_user_id="dev1")
    user_id = str(dev_user["id"])

    s_dir = get_session_dir(analysis_id)
    ev_dir = s_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    video_path = ev_dir / "영상.mp4"
    video_path.write_bytes(b"VIDEO")

    created_at = datetime.now(timezone.utc)
    repo.create_analysis({
        "id": analysis_id,
        "user_id": user_id,
        "status": "completed",
        "violation_type": "lane_change",
        "created_at": created_at,
        "updated_at": created_at,
    })

    repo.create_report({
        "id": str(uuid.uuid4()),
        "analysis_id": analysis_id,
        "user_id": user_id,
        "final": {
            "title": "신고 제목",
            "body": "신고 본문",
            "evidence_mode": "video_photos3",
        },
    })

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Case 1: Video file exists in video_photos3 mode -> True
        res1 = await client.get(
            f"/analyses/{analysis_id}",
            headers={"X-Dev-User": "dev1"},
        )
        assert res1.status_code == 200
        data1 = res1.json()
        assert data1["evidence_video_available"] is True
        # Ensure no file path is leaked in response
        assert "video_path" not in data1
        assert str(video_path) not in res1.text

        # Case 2: Video file deleted -> False
        video_path.unlink()
        res2 = await client.get(
            f"/analyses/{analysis_id}",
            headers={"X-Dev-User": "dev1"},
        )
        assert res2.status_code == 200
        data2 = res2.json()
        assert data2["evidence_video_available"] is False

    # Case 3: Finalize warning when video missing in video_photos3 mode (no path/filename logged)
    import logging
    with caplog.at_level(logging.WARNING):
        fin_res = finalize({
            "analysis_id": analysis_id,
            "review_action": "approve",
            "evidence_mode": "video_photos3",
        })
        assert "영상 모드 확정 시점에 보관된 영상 파일이 존재하지 않습니다." in caplog.text
        # Assert no file path or file name leaked in log message
        for record in caplog.records:
            if "영상 모드 확정 시점" in record.message:
                assert str(video_path) not in record.message
                assert "영상.mp4" not in record.message
