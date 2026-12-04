import asyncio
import io
import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.db.repository import (
    InMemoryAnalysisRepository,
    set_current_now_fn,
    set_repository_instance,
)
from app.graph.checkpointer import reset_memory_checkpointer
from app.main import app
from app.rate_limit import reset_rate_limiter
from app.services.cleanup import reset_cleanup_timer
from app.services.draft import DraftLLMOutput
from app.services.event_manager import event_manager
from app.services.gemini import VideoAnalysis, VideoDetection


@pytest.fixture(autouse=True)
def setup_test_env(tmp_path, monkeypatch):
    """테스트 격리를 위해 인메모리 저장소, 메모리 체크포인터, 임시 세션 디렉토리 설정."""
    session_dir = tmp_path / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_dir))
    monkeypatch.setattr(settings, "APP_ENV", "local")
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")
    monkeypatch.setattr(settings, "MIN_VIDEO_SECONDS", 3)
    monkeypatch.setattr(settings, "MAX_VIDEO_SECONDS", 15)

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
    """cv2를 사용하여 인메모리 MP4 영상 바이트를 생성합니다."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        tmp_name = f.name

    out = cv2.VideoWriter(tmp_name, fourcc, fps, (320, 240))
    n_frames = int(duration_sec * fps)
    for _ in range(n_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        out.write(frame)
    out.release()

    video_bytes = Path(tmp_name).read_bytes()
    try:
        Path(tmp_name).unlink(missing_ok=True)
    except Exception:
        pass
    return video_bytes


@pytest.mark.asyncio
async def test_auth_local_and_production(monkeypatch):
    """인증 헤더 검증: local에서 X-Dev-User 허용, production에서는 X-Dev-User도 401."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        dev_name = "dev1"

        # 1. local: 유효한 개발용 이름(1~32자 영숫자) -> 200
        monkeypatch.setattr(settings, "APP_ENV", "local")
        resp = await client.get("/reports", headers={"X-Dev-User": dev_name})
        assert resp.status_code == 200
        assert resp.json()["items"] == []

        # 2. local: X-Dev-User 헤더 누락 -> 401
        resp = await client.get("/reports")
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

        # 3. local: 영숫자 형식이 아닌 값(하이픈 포함 등) -> 401
        resp = await client.get("/reports", headers={"X-Dev-User": "not-a-valid-dev-user"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

        # 4. production: X-Dev-User를 보내도 401
        monkeypatch.setattr(settings, "APP_ENV", "production")
        resp = await client.get("/reports", headers={"X-Dev-User": dev_name})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

        # 5. production: 쿠키 없이 Authorization 헤더만 보내도 401
        resp = await client.get("/reports", headers={"Authorization": "Bearer some-token"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"


@pytest.mark.asyncio
async def test_upload_validation():
    """업로드 유효성 검증: 16초 영상(400), 잘못된 위반 유형(400)."""
    transport = ASGITransport(app=app)
    headers = {"X-Dev-User": "dev1"}

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 잘못된 위반 유형
        video_bytes_4s = make_dummy_video_bytes(duration_sec=4.0)
        files = {"video": ("test.mp4", io.BytesIO(video_bytes_4s), "video/mp4")}
        data = {"violation_type": "invalid_type"}
        resp = await client.post("/analyses", files=files, data=data, headers=headers)
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_VIOLATION_TYPE"

        # 2. 16초 영상 -> 400
        video_bytes_16s = make_dummy_video_bytes(duration_sec=16.0)
        files = {"video": ("test_16s.mp4", io.BytesIO(video_bytes_16s), "video/mp4")}
        data = {"violation_type": "center_line"}
        resp = await client.post("/analyses", files=files, data=data, headers=headers)
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "VIDEO_INVALID_DURATION"


@pytest.mark.asyncio
async def test_upload_invalid_video_metadata_sanitized():
    """영상 메타데이터 파싱 예외 시 INVALID_VIDEO_FILE(400) 반환 및 예외 원문 노출 방지 검증."""
    transport = ASGITransport(app=app)
    headers = {"X-Dev-User": "dev1"}

    raw_sensitive_exc = "InternalCorruptCodecException: /secret/internal/path/corrupt_header.h264 failed at offset 0xdeadbeef"

    with patch("app.api.analyses.get_video_meta", side_effect=RuntimeError(raw_sensitive_exc)):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            files = {"video": ("corrupt.mp4", io.BytesIO(b"not-a-valid-video-stream"), "video/mp4")}
            data = {"violation_type": "center_line"}
            resp = await client.post("/analyses", files=files, data=data, headers=headers)

            assert resp.status_code == 400
            err = resp.json()["error"]
            assert err["code"] == "INVALID_VIDEO_FILE"
            # (b) message에 예외 원문이 들어 있지 않고 정제된 사용자 안내 문구 반환
            assert raw_sensitive_exc not in err["message"]
            assert err["message"] == "영상 파일을 읽을 수 없습니다. 손상되었거나 지원하지 않는 파일일 수 있습니다."


@pytest.mark.asyncio
async def test_full_lifecycle_upload_to_completed():
    """전 과정 비동기 테스트: 업로드 -> SSE awaiting_inputs -> inputs -> SSE awaiting_review -> review approve -> completed.

    - 다른 사용자 접근 404
    - 상태 불일치 409
    - 후보에 없는 시각 400
    - 다시 추천받기 2회차 제어
    - 완료 후 세션 폴더 삭제 및 reports 저장, 삭제 연쇄 검증
    """
    transport = ASGITransport(app=app)
    headers_a = {"X-Dev-User": "userA"}
    headers_b = {"X-Dev-User": "userB"}

    mock_analysis = VideoAnalysis(
        detections=[
            VideoDetection(
                violation_type="center_line",
                start_time="00:01.0",
                end_time="00:03.0",
                confidence=0.9,
                vehicle_box=[100, 200, 300, 400],
                plate_boxes=[],
                lane_marking="yellow_center",
                rationale="황색 중앙선을 침범하여 반대 차로로 주행함",
            )
        ],
        video_quality_note="정상",
    )

    mock_draft_llm = DraftLLMOutput(
        title="중앙선 침범 행위 신고",
        body=(
            "2026년 10월 12일 14시 30분경 서울시 강남구 테헤란로 부근에서 위반 차량의 중앙선 침범 행위를 목격하였습니다.\n\n"
            "해당 차량은 반대 차선으로 진입하여 주행하였으며, 이는 사고 위험을 초래할 수 있는 행위입니다.\n\n"
            "도로교통법 제13조제3항(중앙선 침범) 위반에 해당하며, 교통안전을 위해 확인 후 적절한 조치를 요청드립니다.\n\n"
            "해당 장면이 기록된 블랙박스 영상 캡처 사진을 증거로 첨부합니다."
        ),
        basis=[{"law_name": "도로교통법", "article_no": "13", "paragraph_no": 3, "content": "차마의 운전자는 중앙선을 침범하여서는 아니 된다."}],
        basis_chunk_ids=["road_traffic_act:13:3:0"],
    )

    root_dir = Path(__file__).resolve().parents[3]
    drafts_dir = root_dir / "data" / "drafts"
    initial_draft_dirs = set(drafts_dir.iterdir()) if drafts_dir.exists() else set()

    mock_bundle = {
        "candidates": [
            {
                "chunk_id": "road_traffic_act:14:5:0",
                "law_name": "도로교통법",
                "article_no": "14",
                "clause_no": "5",
                "is_required": True,
                "citation": "도로교통법 제14조 제5항",
                "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
            }
        ],
        "basis_chunk": {
            "chunk_id": "road_traffic_act:14:5:0",
            "law_name": "도로교통법",
            "article_no": "14",
            "clause_no": "5",
            "citation": "도로교통법 제14조 제5항",
            "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        },
        "kb_version": 1,
    }
    with patch("app.graph.nodes.service_analyze_video", return_value=(mock_analysis, None, 1, 1, {"200": 1})), \
         patch("app.graph.nodes.call_draft_model", return_value=mock_draft_llm), \
         patch("app.graph.nodes.build_legal_context", return_value=mock_bundle):

        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. POST /analyses (4초 영상 업로드)
            video_bytes = make_dummy_video_bytes(duration_sec=4.0)
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            data = {"violation_type": "center_line"}
            resp = await client.post("/analyses", files=files, data=data, headers=headers_a)
            assert resp.status_code == 202
            analysis_id = resp.json()["analysis_id"]
            assert analysis_id is not None

            # 2. Phase 1 완료 대기 (awaiting_inputs 상태가 될 때까지 폴링)
            for _ in range(150):
                await asyncio.sleep(0.1)
                r = await client.get(f"/analyses/{analysis_id}", headers=headers_a)
                if r.json()["status"] == "awaiting_inputs":
                    break
            detail = r.json()
            assert detail["status"] == "awaiting_inputs"
            assert detail["ai_candidate"] is not None
            assert len(detail["candidate_frames"]) > 0

            # 3. 다른 사용자가 조회 -> 404
            r_forbidden = await client.get(f"/analyses/{analysis_id}", headers=headers_b)
            assert r_forbidden.status_code == 404
            assert r_forbidden.json()["error"]["code"] == "ANALYSIS_NOT_FOUND"

            # 4. 후보 프레임 이미지 다운로드 확인
            frame_resp = await client.get(f"/analyses/{analysis_id}/frames/0", headers=headers_a)
            assert frame_resp.status_code == 200
            assert frame_resp.headers["content-type"] == "image/jpeg"

            # 5. 상태 불일치 review 요청 -> 409
            bad_review = await client.post(
                f"/analyses/{analysis_id}/review",
                json={"action": "approve"},
                headers=headers_a,
            )
            assert bad_review.status_code == 409
            assert bad_review.json()["error"]["code"] == "INVALID_STATUS"

            # 6. 후보에 없는 시각 전달 -> 400
            bad_inputs = await client.post(
                f"/analyses/{analysis_id}/inputs",
                json={
                    "action": "continue",
                    "intake": {
                        "occurred_at": "2026-10-12T14:30:00Z",
                        "location": {"road_address": "테헤란로 123", "place_name": "강남역"},
                    },
                    "times": [99.5],  # 4초 영상에 없는 시각
                },
                headers=headers_a,
            )
            assert bad_inputs.status_code == 400
            assert bad_inputs.json()["error"]["code"] == "INVALID_TIMES"

            # 7. 유효한 inputs 전달 -> Phase 2 진입
            cand_times = [f["time"] for f in detail["candidate_frames"]]
            selected_time = cand_times[1]  # 예: 0.5초 또는 1.0초
            ok_inputs = await client.post(
                f"/analyses/{analysis_id}/inputs",
                json={
                    "action": "continue",
                    "intake": {
                        "occurred_at": "2026-10-12T14:30:00Z",
                        "location": {"road_address": "테헤란로 123", "place_name": "강남역"},
                    },
                    "times": [selected_time],
                },
                headers=headers_a,
            )
            assert ok_inputs.status_code == 202

            # 8. Phase 2 완료 대기 (awaiting_review 상태가 될 때까지 대기)
            for _ in range(150):
                await asyncio.sleep(0.1)
                r = await client.get(f"/analyses/{analysis_id}", headers=headers_a)
                if r.json()["status"] == "awaiting_review":
                    break
            detail_p2 = r.json()
            assert detail_p2["status"] == "awaiting_review"
            assert detail_p2["draft"] is not None
            draft = detail_p2["draft"]
            assert "테헤란로 123" in draft["title"]
            assert "중앙선 침범 의심 신고" in draft["title"]
            assert any(c.get("chunk_id") == "road_traffic_act:13:3:0" or c.get("article_no") == "13" for c in draft.get("legal_basis", []))
            assert detail_p2["regenerate_left"] == 1

            # 9. 증거 사진 다운로드 확인
            ev_resp = await client.get(f"/analyses/{analysis_id}/evidence/1", headers=headers_a)
            assert ev_resp.status_code == 200
            assert ev_resp.headers["content-type"] == "image/jpeg"

            # 10. 상태 불일치 inputs 요청 -> 409
            conflict_inputs = await client.post(
                f"/analyses/{analysis_id}/inputs",
                json={"action": "continue", "times": [selected_time]},
                headers=headers_a,
            )
            assert conflict_inputs.status_code == 409

            # 11. 다시 추천받기 1회차 요청
            reg_resp = await client.post(
                f"/analyses/{analysis_id}/review",
                json={"action": "regenerate"},
                headers=headers_a,
            )
            assert reg_resp.status_code in (200, 202)

            for _ in range(150):
                await asyncio.sleep(0.1)
                r = await client.get(f"/analyses/{analysis_id}", headers=headers_a)
                if r.json()["status"] == "awaiting_review":
                    break
            detail_reg1 = r.json()
            assert detail_reg1["regenerate_left"] == 0

            # 12. 다시 추천받기 2회차 요청 -> 저장되지 않고 안내 메시지와 함께 멈춤 유지
            reg2_resp = await client.post(
                f"/analyses/{analysis_id}/review",
                json={"action": "regenerate"},
                headers=headers_a,
            )
            assert reg2_resp.status_code == 200
            assert reg2_resp.json()["regenerate_left"] == 0
            assert "1회 제공" in reg2_resp.json()["message"]
            # DB 상태 확인: 여전히 awaiting_review
            r_check = await client.get(f"/analyses/{analysis_id}", headers=headers_a)
            assert r_check.json()["status"] == "awaiting_review"

            # 13. review approve -> 워크플로우 확정 및 완료
            approve_resp = await client.post(
                f"/analyses/{analysis_id}/review",
                json={"action": "approve"},
                headers=headers_a,
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "completed"
            report_id = approve_resp.json()["report_id"]
            assert report_id is not None

            # 14. 완료 후 검증
            # a. analyses status completed
            r_done = await client.get(f"/analyses/{analysis_id}", headers=headers_a)
            assert r_done.json()["status"] == "completed"

            # b. reports 목록 1건 및 최상위 필드 검증 (SPEC 13)
            reports_resp = await client.get("/reports", headers=headers_a)
            assert reports_resp.status_code == 200
            rep_list = reports_resp.json()["items"]
            assert len(rep_list) == 1
            assert rep_list[0]["id"] == report_id
            assert "title" in rep_list[0] and rep_list[0]["title"]
            assert "body" in rep_list[0] and rep_list[0]["body"]
            assert "legal_basis" in rep_list[0]
            assert "draft" not in rep_list[0]
            assert "final" not in rep_list[0]

            # b-2. reports 단건 상세 조회 검증
            report_detail = await client.get(f"/reports/{report_id}", headers=headers_a)
            assert report_detail.status_code == 200
            assert report_detail.json()["id"] == report_id
            assert "title" in report_detail.json() and report_detail.json()["title"]
            assert "draft" not in report_detail.json()

            # c. 세션 임시 폴더의 evidence는 30분 보존, candidates 및 영상은 삭제 확인
            session_base = Path(settings.SESSION_TMP_DIR)
            session_dir = session_base / analysis_id
            assert session_dir.exists()
            assert (session_dir / "evidence").exists()
            assert not (session_dir / "candidates").exists()

            # 15. 다른 사용자가 삭제 시도 -> 404

            del_bad = await client.delete(f"/reports/{report_id}", headers=headers_b)
            assert del_bad.status_code == 404

            # 17. 본인 신고 이력 삭제 -> 200
            del_ok = await client.delete(f"/reports/{report_id}", headers=headers_a)
            assert del_ok.status_code == 200
            assert del_ok.json()["status"] == "deleted"

            # 18. 삭제 후 reports 목록 0건 확인
            reports_after = await client.get("/reports", headers=headers_a)
            assert reports_after.json()["total"] == 0
            assert reports_after.json()["items"] == []

    if drafts_dir.exists():
        after_draft_dirs = set(drafts_dir.iterdir())
        assert initial_draft_dirs == after_draft_dirs, f"새 draft 폴더가 생성되었습니다: {after_draft_dirs - initial_draft_dirs}"


@pytest.mark.asyncio
async def test_full_lifecycle_lane_change():
    """진로변경(lane_change) 전 과정 테스트:
    - 제목에 '차로 변경 위반 의심 신고' 및 장소 문구 포함 ('제한 구간' 미포함)
    - 근거 조항 제14조 제5항 포함
    - data/drafts/ 디렉토리 미생성 검증
    """
    transport = ASGITransport(app=app)
    headers = {"X-Dev-User": "dev1"}

    mock_analysis = VideoAnalysis(
        detections=[
            VideoDetection(
                violation_type="lane_change",
                start_time="00:01.0",
                end_time="00:03.0",
                confidence=0.9,
                vehicle_box=[100, 200, 300, 400],
                plate_boxes=[],
                lane_marking="white_solid",
                rationale="백색 실선 구간에서 차로 변경함",
            )
        ],
        video_quality_note="정상",
    )

    mock_draft_llm = DraftLLMOutput(
        title="진로변경 위반 신고",
        body=(
            "2026년 10월 12일 14시 30분경 서울시 성북구 북악산로 5 부근에서 위반 차량의 진로변경 행위를 목격하였습니다.\n\n"
            "해당 차량은 백색 실선 구간에서 차로를 변경하였으며, 이는 사고 위험을 초래할 수 있는 행위입니다.\n\n"
            "도로교통법 제14조제5항(차로의 설치 등) 위반에 해당하며, 교통안전을 위해 확인 후 적절한 조치를 요청드립니다.\n\n"
            "해당 장면이 기록된 블랙박스 영상 캡처 사진을 증거로 첨부합니다."
        ),
        basis=[{"law_name": "도로교통법", "article_no": "14", "paragraph_no": 5, "content": "차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 된다."}],
        basis_chunk_ids=["road_traffic_act:14:5:0"],
    )

    root_dir = Path(__file__).resolve().parents[3]
    drafts_dir = root_dir / "data" / "drafts"
    initial_draft_dirs = set(drafts_dir.iterdir()) if drafts_dir.exists() else set()

    mock_bundle = {
        "candidates": [
            {
                "chunk_id": "road_traffic_act:14:5:0",
                "law_name": "도로교통법",
                "article_no": "14",
                "clause_no": "5",
                "is_required": True,
                "citation": "도로교통법 제14조 제5항",
                "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
            }
        ],
        "basis_chunk": {
            "chunk_id": "road_traffic_act:14:5:0",
            "law_name": "도로교통법",
            "article_no": "14",
            "clause_no": "5",
            "citation": "도로교통법 제14조 제5항",
            "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        },
        "kb_version": 1,
    }
    with patch("app.graph.nodes.service_analyze_video", return_value=(mock_analysis, None, 1, 1, {"200": 1})), \
         patch("app.graph.nodes.call_draft_model", return_value=mock_draft_llm), \
         patch("app.graph.nodes.build_legal_context", return_value=mock_bundle):

        async with AsyncClient(transport=transport, base_url="http://test") as client:
            video_bytes = make_dummy_video_bytes(duration_sec=4.0)
            files = {"video": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")}
            data = {"violation_type": "lane_change"}
            resp = await client.post("/analyses", files=files, data=data, headers=headers)
            assert resp.status_code == 202
            analysis_id = resp.json()["analysis_id"]

            for _ in range(150):
                await asyncio.sleep(0.1)
                r = await client.get(f"/analyses/{analysis_id}", headers=headers)
                if r.json()["status"] == "awaiting_inputs":
                    break
            detail = r.json()
            assert detail["status"] == "awaiting_inputs"

            cand_times = [f["time"] for f in detail["candidate_frames"]]
            selected_time = cand_times[1]
            ok_inputs = await client.post(
                f"/analyses/{analysis_id}/inputs",
                json={
                    "action": "continue",
                    "intake": {
                        "occurred_at": "2026-10-12T14:30:00Z",
                        "location": {"road_address": "북악산로 5", "place_name": "북악터널"},
                    },
                    "times": [selected_time],
                },
                headers=headers,
            )
            assert ok_inputs.status_code == 202

            for _ in range(150):
                await asyncio.sleep(0.1)
                r = await client.get(f"/analyses/{analysis_id}", headers=headers)
                if r.json()["status"] == "awaiting_review":
                    break
            detail_p2 = r.json()
            assert detail_p2["status"] == "awaiting_review"
            draft = detail_p2["draft"]
            assert draft is not None
            assert "차로 변경 위반 의심 신고" in draft["title"]
            assert "제한 구간" not in draft["title"]
            assert "북악산로 5" in draft["title"]
            assert any(c.get("chunk_id") == "road_traffic_act:14:5:0" or c.get("article_no") == "14" for c in draft.get("legal_basis", []))

            approve_resp = await client.post(
                f"/analyses/{analysis_id}/review",
                json={"action": "approve"},
                headers=headers,
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "completed"

    if drafts_dir.exists():
        after_draft_dirs = set(drafts_dir.iterdir())
        assert initial_draft_dirs == after_draft_dirs, f"새 draft 폴더가 생성되었습니다: {after_draft_dirs - initial_draft_dirs}"


@pytest.mark.asyncio
async def test_occurred_at_validation_and_report_formatting():
    """발생 일시 검증(a~d) 및 이력 응답 최상위 필드 검증(e) 단위 테스트."""
    from fastapi import HTTPException
    from app.api.analyses import parse_and_validate_occurred_at
    from app.services.draft import format_occurred_at_str

    # (a) "+09:00" 값이 그대로 15:20(KST)로 파싱되고 format_occurred_at_str에 전달 시 15시 20분 유지
    dt_kst = parse_and_validate_occurred_at("2026-10-18T15:20:00+09:00")
    assert dt_kst.year == 2026 and dt_kst.month == 10 and dt_kst.day == 18
    assert dt_kst.hour == 15 and dt_kst.minute == 20
    assert format_occurred_at_str(dt_kst) == "2026년 10월 18일 15시 20분"
    assert format_occurred_at_str("2026-10-18T15:20:00+09:00") == "2026년 10월 18일 15시 20분"

    # (b) 시간대 없는 값은 KST로 간주
    dt_naive = parse_and_validate_occurred_at("2026-10-18T15:20")
    assert dt_naive.tzinfo is not None
    assert dt_naive.hour == 15 and dt_naive.minute == 20
    assert dt_naive.utcoffset().total_seconds() == 9 * 3600
    assert format_occurred_at_str(dt_naive) == "2026년 10월 18일 15시 20분"


    # (c) "10월 18일(일)" 같은 유효하지 않은 문자열은 400 INVALID_OCCURRED_AT 예외 발생 (500 아님)
    with pytest.raises(HTTPException) as exc_info:
        parse_and_validate_occurred_at("10월 18일(일)")
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["code"] == "INVALID_OCCURRED_AT"

    # (d) 미래 값은 400 FUTURE_OCCURRED_AT 예외 발생
    with pytest.raises(HTTPException) as exc_info_future:
        parse_and_validate_occurred_at("2099-01-01T12:00:00+09:00")
    assert exc_info_future.value.status_code == 400
    assert exc_info_future.value.detail["code"] == "FUTURE_OCCURRED_AT"

    # (e) 가짜 저장소로 GET /reports 조회 시 최상위에 title, body, legal_basis 존재 및 draft/final 제외 검증
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        repo = InMemoryAnalysisRepository()
        set_repository_instance(repo)

        user = repo.find_or_create_user(provider="dev", provider_user_id="devtestuser")
        user_id = user["id"]
        analysis_id = "test-analysis-uuid-1"
        repo.create_analysis({
            "id": analysis_id,
            "user_id": user_id,
            "violation_type": "center_line",
            "status": "completed",
            "occurred_at": dt_kst,
            "address_road": "세종대로 110",
        })
        report_id = "test-report-uuid-1"
        repo.create_report({
            "id": report_id,
            "analysis_id": analysis_id,
            "user_id": user_id,
            "draft": {
                "title": "초안 제목",
                "body": "초안 본문",
                "legal_basis": [{"citation": "제13조"}],
                "checklist": ["사진 첨부"],
            },
            "final": {
                "title": "확정 제목",
                "body": "확정 본문",
                "legal_basis": [{"citation": "제13조"}],
                "checklist": ["사진 첨부"],
            },
        })

        resp = await client.get("/reports", headers={"X-Dev-User": "devtestuser"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["items"][0]
        assert item["id"] == report_id
        assert item["title"] == "확정 제목"
        assert item["body"] == "확정 본문"
        assert len(item["legal_basis"]) == 1
        assert "draft" not in item
        assert "final" not in item
        assert isinstance(item["occurred_at"], str)

        # (f) 별점 피드백 라우트가 제거되어 POST 시 404/405 반환
        fb_resp = await client.post(
            f"/reports/{report_id}/feedback",
            json={"rating": 5},
            headers={"X-Dev-User": "devtestuser"},
        )
        assert fb_resp.status_code in (404, 405)


@pytest.mark.asyncio
async def test_evidence_download_and_retention(tmp_path, monkeypatch):
    """
    (a) approve 후 evidence 폴더 남아있고 evidence/1 요청 200
    (b) 영상·candidates는 지워짐
    (c) abort 시 전부 삭제
    (d) 30분 지난 폴더는 cleanup으로 삭제됨
    (e) GET /analyses/{id}의 evidence_times 반환 검증
    """
    from datetime import datetime, timedelta, timezone
    from app.graph.nodes import finalize
    from app.services.cleanup import run_cleanup

    session_tmp = tmp_path / "sessions"
    session_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_tmp))

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        repo = InMemoryAnalysisRepository()
        set_repository_instance(repo)
        user = repo.find_or_create_user(provider="dev", provider_user_id="devtestuser")
        user_id = user["id"]

        # Case 1: approve 후 evidence 보존 및 영상/candidates 삭제
        analysis_id = "test-ev-1"
        repo.create_analysis({
            "id": analysis_id,
            "user_id": user_id,
            "violation_type": "center_line",
            "status": "awaiting_review",
        })

        s_dir = session_tmp / analysis_id
        s_dir.mkdir(parents=True, exist_ok=True)
        video_f = s_dir / "video.mp4"
        video_f.write_bytes(b"fake_video")
        cand_dir = s_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        (cand_dir / "cand_001.jpg").write_bytes(b"fake_cand")
        ev_dir = s_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        (ev_dir / "증거1.jpg").write_bytes(b"fake_evidence_image_1")

        state = {
            "analysis_id": analysis_id,
            "review_action": "approve",
            "video_path": str(video_f),
            "evidence": [{"t_sec": 5.0, "image_path": str(ev_dir / "증거1.jpg")}],
            "final_draft": {"title": "제목", "body": "본문"},
        }
        finalize(state)

        # (a) evidence 폴더와 증거1.jpg 남아있음
        assert ev_dir.exists()
        assert (ev_dir / "증거1.jpg").exists()
        # GET /analyses/{id}/evidence/1 요청 시 200 반환
        resp_ev = await client.get(f"/analyses/{analysis_id}/evidence/1", headers={"X-Dev-User": "devtestuser"})
        assert resp_ev.status_code == 200
        assert resp_ev.content == b"fake_evidence_image_1"

        # (b) 영상과 candidates는 지워짐
        assert not video_f.exists()
        assert not cand_dir.exists()

        # (e) GET /analyses/{id}의 evidence_times, evidence_count 검증
        repo.update_analysis(analysis_id, {"status": "completed"})
        repo.create_report({
            "id": "rep-1",
            "analysis_id": analysis_id,
            "user_id": user_id,
            "draft": {},
            "final": {"evidence_refs": [{"t_sec": 5.0, "path": "evidence/증거1.jpg"}]},
        })
        resp_get = await client.get(f"/analyses/{analysis_id}", headers={"X-Dev-User": "devtestuser"})
        assert resp_get.status_code == 200
        get_data = resp_get.json()
        assert get_data["evidence_times"] == [5.0]
        assert get_data["evidence_count"] == 1

        # Case 2: abort 시 세션 폴더 전체 삭제 (c)
        analysis_id_abort = "test-ev-abort"
        s_dir_abort = session_tmp / analysis_id_abort
        s_dir_abort.mkdir(parents=True, exist_ok=True)
        (s_dir_abort / "test.txt").write_bytes(b"abort_data")
        state_abort = {
            "analysis_id": analysis_id_abort,
            "review_action": "abort",
            "video_path": None,
        }
        finalize(state_abort)
        assert not s_dir_abort.exists()

        # Case 3: 30분 지난 completed 세션 폴더는 cleanup으로 삭제됨 (d)
        old_completed_id = "test-old-completed"
        old_dir = session_tmp / old_completed_id
        old_dir.mkdir(parents=True, exist_ok=True)
        old_ev = old_dir / "evidence"
        old_ev.mkdir(parents=True, exist_ok=True)
        (old_ev / "증거1.jpg").write_bytes(b"old")

        old_time = datetime.now(timezone.utc) - timedelta(minutes=31)
        repo.create_analysis({
            "id": old_completed_id,
            "user_id": user_id,
            "status": "completed",
            "updated_at": old_time,
        })
        run_cleanup()
        assert not old_dir.exists()




