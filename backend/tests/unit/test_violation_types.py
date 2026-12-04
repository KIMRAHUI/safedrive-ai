import io
import re
from pathlib import Path
from unittest.mock import patch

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
from app.domain.violation_types import (
    VIOLATION_BASIS_MAP,
    get_all_violation_codes,
    get_basis_chunk_ids,
    get_violation_type,
    is_ai_supported,
    is_valid_violation_type,
)
from app.graph.build import build_graph, route_after_preprocess
from app.graph.checkpointer import reset_memory_checkpointer
from app.graph.nodes import prepare_candidates
from app.graph.state import AnalysisState
from app.main import app
from app.rag.retrieve import build_legal_context
from app.rate_limit import reset_rate_limiter
from app.services.cleanup import reset_cleanup_timer
from app.services.draft import (
    CHIP_MAP,
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    build_draft_prompt,
    build_draft_title,
    build_template_draft,
    validate_draft,
)
from app.services.event_manager import event_manager
from app.services.evidence import render_evidence_image


@pytest.fixture(autouse=True)
def setup_test_env(tmp_path, monkeypatch):
    """테스트 격리를 위해 인메모리 저장소, 메모리 체크포인터, 임시 세션 디렉토리 설정."""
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

    with patch("app.api.analyses.start_phase1_async"), patch("app.api.analyses.start_phase2_async"):
        yield repo

    set_current_now_fn(None)
    set_repository_instance(None)
    reset_memory_checkpointer()
    reset_rate_limiter()
    reset_cleanup_timer()
    event_manager.clear()


def make_dummy_video_bytes(duration_sec: float = 4.0, fps: float = 5.0) -> bytes:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        temp_name = f.name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(temp_name, fourcc, fps, (320, 240))
    n_frames = int(duration_sec * fps)
    for _ in range(n_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        vw.write(frame)
    vw.release()

    data = Path(temp_name).read_bytes()
    Path(temp_name).unlink(missing_ok=True)
    return data


# ==============================================================================
# 1. 도메인 정의 검증
# ==============================================================================

def test_violation_type_definitions():
    codes = get_all_violation_codes()
    assert set(codes) == {
        "lane_change",
        "center_line",
        "turn_signal",
        "night_lights",
        "highway_lane",
        "other",
    }

    # AI 지원 여부
    assert is_ai_supported("lane_change") is True
    assert is_ai_supported("center_line") is True
    assert is_ai_supported("turn_signal") is False
    assert is_ai_supported("night_lights") is False
    assert is_ai_supported("highway_lane") is False
    assert is_ai_supported("other") is False
    assert is_ai_supported("unknown") is False
    assert is_ai_supported(None) is False

    # 인용 조문
    assert get_basis_chunk_ids("lane_change") == ["road_traffic_act:14:5:0"]
    assert get_basis_chunk_ids("center_line") == ["road_traffic_act:13:3:0"]
    assert get_basis_chunk_ids("turn_signal") == ["road_traffic_act:38:1:0"]
    assert get_basis_chunk_ids("night_lights") == ["road_traffic_act:37:1:0"]
    assert get_basis_chunk_ids("highway_lane") == [
        "road_traffic_act:60:1:0",
        "enforcement_rule:39:1:0",
    ]
    assert get_basis_chunk_ids("other") == []
    assert get_basis_chunk_ids("unknown") == []

    # prompt_desc 검증 (E5·E6 실험 조건 유지)
    assert get_violation_type("lane_change").prompt_desc == "진로변경 위반(실선 차로변경)"
    assert get_violation_type("center_line").prompt_desc == "중앙선 침범"
    assert get_violation_type("turn_signal").prompt_desc == "방향지시등 미점등"
    assert get_violation_type("night_lights").prompt_desc == "야간 등화 미점등"
    assert get_violation_type("highway_lane").prompt_desc == "고속도로 지정차로 위반"
    assert get_violation_type("other").prompt_desc == "그 밖의 위반"

    # VIOLATION_BASIS_MAP 검증 (domain 단일 소스)
    assert VIOLATION_BASIS_MAP == {
        "lane_change": "road_traffic_act:14:5:0",
        "center_line": "road_traffic_act:13:3:0",
        "turn_signal": "road_traffic_act:38:1:0",
        "night_lights": "road_traffic_act:37:1:0",
        "highway_lane": "road_traffic_act:60:1:0",
    }

    # 유효성 검사
    assert is_valid_violation_type("lane_change") is True
    assert is_valid_violation_type("other") is True
    assert is_valid_violation_type("speeding") is False
    assert is_valid_violation_type("") is False
    assert is_valid_violation_type(None) is False

    # get_violation_type 예외
    with pytest.raises(ValueError):
        get_violation_type("invalid_code")


# ==============================================================================
# 2. API 엔드포인트 검증
# ==============================================================================

@pytest.mark.asyncio
async def test_api_get_violation_types_endpoint():
    """GET /violation-types: 로그인 없이 200, 표 순서대로 6개 항목 반환 및 chips 검증."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/violation-types")
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 6

        # 표 순서 검증 (SPEC 14-6-1)
        expected_order = [
            "lane_change",
            "center_line",
            "turn_signal",
            "night_lights",
            "highway_lane",
            "other",
        ]
        assert [it["code"] for it in items] == expected_order

        # 각 필드 구성 확인
        for it in items:
            assert "code" in it
            assert "display_name" in it
            assert "ai_supported" in it
            assert "chips" in it
            assert isinstance(it["chips"], list)

        # lane_change 검증
        lc = items[0]
        assert lc["display_name"] == "진로변경 위반"
        assert lc["ai_supported"] is True
        assert "방향지시등을 켜지 않았어요" in lc["chips"]
        assert len(lc["chips"]) == 4

        # other 검증: chips는 빈 배열
        other = items[5]
        assert other["display_name"] == "그 밖의 위반"
        assert other["ai_supported"] is False
        assert other["chips"] == []


def test_draft_prompt_uses_original_prompt_desc():
    """기존 두 유형의 프롬프트 문구가 prompt_desc(진로변경 위반(실선 차로변경), 중앙선 침범)로 유지되는지 확인."""
    # 1. lane_change
    d_lc = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-15T10:00:00",
        location={"road_address": "서울시 서초구 반포대로"},
        evidence=[],
    )
    prompt_lc = build_draft_prompt(d_lc, candidates=[])
    assert "- 위반 유형: 진로변경 위반(실선 차로변경)" in prompt_lc

    # 2. center_line
    d_cl = DraftInput(
        violation_type="center_line",
        occurred_at="2026-10-15T10:00:00",
        location={"road_address": "서울시 서초구 반포대로"},
        evidence=[],
    )
    prompt_cl = build_draft_prompt(d_cl, candidates=[])
    assert "- 위반 유형: 중앙선 침범" in prompt_cl

@pytest.mark.asyncio
async def test_api_create_analysis_all_violation_types(setup_test_env):
    vid_bytes = make_dummy_video_bytes(duration_sec=4.0)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 6개 지원 유형은 모두 202 허용
        for i, code in enumerate(get_all_violation_codes()):
            reset_rate_limiter()
            resp = await client.post(
                "/analyses",
                files={"video": ("test.mp4", io.BytesIO(vid_bytes), "video/mp4")},
                data={"violation_type": code},
                headers={"X-Dev-User": f"dev{i}"},
            )
            assert resp.status_code == 202, f"Failed for code: {code}"
            data = resp.json()
            assert "analysis_id" in data

            # 진행 중 분석 충돌 방지를 위해 상태를 completed로 변경
            setup_test_env.update_analysis(data["analysis_id"], {"status": "completed"})

        # 허용되지 않은 유형은 400 반환
        reset_rate_limiter()
        resp_invalid = await client.post(
            "/analyses",
            files={"video": ("test.mp4", io.BytesIO(vid_bytes), "video/mp4")},
            data={"violation_type": "speeding"},
            headers={"X-Dev-User": "dev99"},
        )
        assert resp_invalid.status_code == 400
        assert resp_invalid.json()["error"]["code"] == "INVALID_VIOLATION_TYPE"


@pytest.mark.asyncio
async def test_api_get_analysis_ai_supported_field(setup_test_env):
    vid_bytes = make_dummy_video_bytes(duration_sec=4.0)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. lane_change (ai_supported: True)
        reset_rate_limiter()
        resp1 = await client.post(
            "/analyses",
            files={"video": ("test.mp4", io.BytesIO(vid_bytes), "video/mp4")},
            data={"violation_type": "lane_change"},
            headers={"X-Dev-User": "deva"},
        )
        id1 = resp1.json()["analysis_id"]
        detail1 = await client.get(f"/analyses/{id1}", headers={"X-Dev-User": "deva"})
        assert detail1.status_code == 200
        assert detail1.json()["ai_supported"] is True
        setup_test_env.update_analysis(id1, {"status": "completed"})

        # 2. turn_signal (ai_supported: False)
        reset_rate_limiter()
        resp2 = await client.post(
            "/analyses",
            files={"video": ("test.mp4", io.BytesIO(vid_bytes), "video/mp4")},
            data={"violation_type": "turn_signal"},
            headers={"X-Dev-User": "deva"},
        )
        id2 = resp2.json()["analysis_id"]
        detail2 = await client.get(f"/analyses/{id2}", headers={"X-Dev-User": "deva"})
        assert detail2.status_code == 200
        assert detail2.json()["ai_supported"] is False
        setup_test_env.update_analysis(id2, {"status": "completed"})

        # 3. other (ai_supported: False)
        reset_rate_limiter()
        resp3 = await client.post(
            "/analyses",
            files={"video": ("test.mp4", io.BytesIO(vid_bytes), "video/mp4")},
            data={"violation_type": "other"},
            headers={"X-Dev-User": "deva"},
        )
        id3 = resp3.json()["analysis_id"]
        detail3 = await client.get(f"/analyses/{id3}", headers={"X-Dev-User": "deva"})
        assert detail3.status_code == 200
        assert detail3.json()["ai_supported"] is False


@pytest.mark.asyncio
async def test_api_submit_inputs_other_extra_note_required(setup_test_env):
    from app.auth.users import find_or_create

    dev_user = find_or_create("dev", "dev1", repo=setup_test_env)
    user_id = str(dev_user["id"])

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        analysis_id = "test_other_001"
        setup_test_env.create_analysis({
            "id": analysis_id,
            "user_id": user_id,
            "violation_type": "other",
            "status": "awaiting_inputs",
        })

        # 1. extra_note 누락 시 400 EXTRA_NOTE_REQUIRED
        payload_no_extra = {
            "action": "continue",
            "times": [1.0],
            "intake": {
                "occurred_at": "2026-10-15T10:00:00",
                "location": {"road_address": "서울시 강남구 테헤란로"},
                "extra_note": None,
            },
        }
        resp1 = await client.post(
            f"/analyses/{analysis_id}/inputs",
            json=payload_no_extra,
            headers={"X-Dev-User": "dev1"},
        )
        assert resp1.status_code == 400
        assert resp1.json()["error"]["code"] == "EXTRA_NOTE_REQUIRED"

        # 2. extra_note 공백 시 400 EXTRA_NOTE_REQUIRED
        payload_whitespace = {
            "action": "continue",
            "times": [1.0],
            "intake": {
                "occurred_at": "2026-10-15T10:00:00",
                "location": {"road_address": "서울시 강남구 테헤란로"},
                "extra_note": "   \n\t  ",
            },
        }
        resp2 = await client.post(
            f"/analyses/{analysis_id}/inputs",
            json=payload_whitespace,
            headers={"X-Dev-User": "dev1"},
        )
        assert resp2.status_code == 400
        assert resp2.json()["error"]["code"] == "EXTRA_NOTE_REQUIRED"

        # 3. action="abort"일 때는 extra_note 없이도 정상 중단 허용
        with patch("app.api.analyses.abort_workflow") as mock_abort:
            mock_abort.return_value = {"status": "aborted"}
            resp_abort = await client.post(
                f"/analyses/{analysis_id}/inputs",
                json={"action": "abort"},
                headers={"X-Dev-User": "dev1"},
            )
            assert resp_abort.status_code == 202

        # 4. lane_change 유형은 extra_note가 없어도 400 발생하지 않음 (times 검증 에러 등으로 진행)
        lc_id = "test_lc_001"
        setup_test_env.create_analysis({
            "id": lc_id,
            "user_id": user_id,
            "violation_type": "lane_change",
            "status": "awaiting_inputs",
        })
        resp_lc = await client.post(
            f"/analyses/{lc_id}/inputs",
            json={
                "action": "continue",
                "times": [],  # times 에러 발생
                "intake": {"extra_note": None},
            },
            headers={"X-Dev-User": "dev1"},
        )
        # EXTRA_NOTE_REQUIRED가 아닌 INVALID_TIMES 에러여야 함
        assert resp_lc.status_code == 400
        assert resp_lc.json()["error"]["code"] == "INVALID_TIMES"


# ==============================================================================
# 3. LangGraph 흐름 및 분기 검증
# ==============================================================================

def test_route_after_preprocess():
    # 1. AI 지원 유형 -> "ok"
    state_lc: AnalysisState = {"error": None, "violation_type": "lane_change"}  # type: ignore
    assert route_after_preprocess(state_lc) == "ok"

    state_cl: AnalysisState = {"error": None, "violation_type": "center_line"}  # type: ignore
    assert route_after_preprocess(state_cl) == "ok"

    # 2. AI 미지원 유형 -> "skip_ai"
    for code in ["turn_signal", "night_lights", "highway_lane", "other"]:
        s: AnalysisState = {"error": None, "violation_type": code}  # type: ignore
        assert route_after_preprocess(s) == "skip_ai", f"Failed for {code}"

    # 3. 에러 발생 -> "end"
    state_err: AnalysisState = {"error": "Video too long", "violation_type": "lane_change"}  # type: ignore
    assert route_after_preprocess(state_err) == "end"


def test_prepare_candidates_unsupported_ai_type():
    state: AnalysisState = {
        "analysis_id": "test_prepare_001",
        "violation_type": "turn_signal",
        "candidate_frames": [{"index": 0, "t_sec": 0.0, "path": "cand_000.jpg"}],
        "video_meta": {"duration_sec": 5.0, "fps": 5.0},
        "video_path": None,
        "ai_candidate": {"start_time": "00:01.0", "end_time": "00:03.0"},  # type: ignore
    }  # type: ignore

    res = prepare_candidates(state)

    # 비지원 유형이므로 AI 추천은 비워지고 ai_skipped 이벤트 등록
    assert res["detections"] == []
    assert res["ai_candidate"] is None
    assert res["video_model_used"] is None
    assert res["recommended_times"] == []
    assert any(
        e.get("step") == "ai_skipped" and e.get("code") == "ai_skipped_unsupported_type"
        for e in res["events"]
    )


def test_graph_execution_skips_gemini_video_call(tmp_path, monkeypatch):
    """미지원 유형 LangGraph 실행 시 analyze_video(Gemini 영상 모델) 호출 횟수가 0회인지 검증."""
    graph = build_graph()

    # 가짜 영상 파일 생성
    v_file = tmp_path / "dummy.mp4"
    v_file.write_bytes(make_dummy_video_bytes(duration_sec=3.5))

    initial_state: AnalysisState = {
        "analysis_id": "test_graph_unsupported_001",
        "user_id": "user_test",
        "video_path": str(v_file),
        "video_meta": {
            "duration_sec": 3.5,
            "fps": 5.0,
            "width": 320,
            "height": 240,
            "file_size_mb": 0.1,
        },
        "violation_type": "night_lights",
        "detections": [],
        "ai_candidate": None,
        "video_model_used": None,
        "candidate_frames": [],
        "recommended_times": [],
        "intake": None,
        "evidence": [],
        "observation": None,
        "legal_bundle": None,
        "kb_version": 2,
        "draft": None,
        "generation_attempts": 0,
        "regenerate_count": 0,
        "review_action": None,
        "final_draft": None,
        "events": [],
        "error": None,
        "analysis_cache": None,
        "out_dir": str(tmp_path / "out"),
    }

    config = {"configurable": {"thread_id": "thread_unsupported_001"}}

    with patch("app.graph.nodes.service_analyze_video") as mock_analyze:
        # Phase 1: preprocess -> prepare_candidates -> await_user_inputs (interrupt)
        graph.invoke(initial_state, config)

        # analyze_video는 전혀 호출되지 않아야 함! (0회)
        assert mock_analyze.call_count == 0

        # 상태 확인
        snap = graph.get_state(config)
        vals = snap.values
        assert vals.get("detections") == []
        assert vals.get("ai_candidate") is None
        assert vals.get("video_model_used") is None
        assert vals.get("recommended_times") == []
        assert any(
            e.get("code") == "ai_skipped_unsupported_type"
            for e in vals.get("events", [])
        )


# ==============================================================================
# 4. RAG / 법령 검색 검증
# ==============================================================================

def test_rag_build_legal_context():
    # 1. other 유형은 검색 없이 완전 빈 묶음 반환
    with patch("app.rag.retrieve.hybrid_search") as mock_hybrid:
        bundle_other = build_legal_context("기타 위반 사항", violation_type="other")
        assert mock_hybrid.call_count == 0
        assert bundle_other["basis"] == []
        assert bundle_other["penalties"] == []
        assert bundle_other["related"] == []
        assert bundle_other["chunk_ids"] == []
        assert bundle_other["total_chunks"] == 0

    # 2. turn_signal (미지원) -> 지정 chunk_id 직접 조회
    fake_chunk = {
        "chunk_id": "road_traffic_act:38:1:0",
        "content": "제38조(차의 신호) ① 좌회전·우회전·횡단·유턴·서행·정지 또는 후진을 하거나 같은 방향으로 진행하면서 진로를 바꾸려고 하는 때에는 손이나 방향지시기 또는 등화로써 그 행위가 끝날 때까지 신호를 하여야 한다.",
    }
    with patch("app.rag.retrieve.hybrid_search") as mock_hybrid, \
         patch("app.rag.retrieve.get_chunk_by_id", return_value=fake_chunk):
        bundle_ts = build_legal_context("방향지시등 미점등", violation_type="turn_signal")
        assert mock_hybrid.call_count == 0
        assert len(bundle_ts["basis"]) == 1
        assert bundle_ts["basis"][0]["chunk_id"] == "road_traffic_act:38:1:0"
        assert bundle_ts["penalties"] == []
        assert bundle_ts["related"] == []
        assert bundle_ts["chunk_ids"] == ["road_traffic_act:38:1:0"]


# ==============================================================================
# 5. 초안 제목 및 정해진 틀(대체 초안) 검증
# ==============================================================================

def test_build_draft_title():
    # 1. other 유형
    # 도로명 있을 때: "{road} 부근 교통법규 위반 차량 신고"
    loc_with_road = {"road_address": "서울시 서초구 반포대로"}
    t1 = build_draft_title(loc_with_road, "other")
    assert t1 == "서울시 서초구 반포대로 부근 교통법규 위반 차량 신고"

    # 도로명 없을 때: "교통법규 위반 차량 신고"
    t2 = build_draft_title({}, "other")
    assert t2 == "교통법규 위반 차량 신고"
    t3 = build_draft_title(None, "other")
    assert t3 == "교통법규 위반 차량 신고"

    # 2. 5종 지원 유형
    t_lc = build_draft_title(loc_with_road, "lane_change")
    assert t_lc == "서울시 서초구 반포대로 부근 차로 변경 위반 의심 신고"
    assert "제한 구간" not in t_lc
    assert len(t_lc) <= 60

    # lane_change 장소가 없을 때
    t_lc_empty = build_draft_title({}, "lane_change")
    assert t_lc_empty == "현장 도로 부근 차로 변경 위반 의심 신고"
    assert "제한 구간" not in t_lc_empty
    assert len(t_lc_empty) <= 60
    t_lc_none = build_draft_title(None, "lane_change")
    assert t_lc_none == "현장 도로 부근 차로 변경 위반 의심 신고"
    assert "제한 구간" not in t_lc_none
    assert len(t_lc_none) <= 60

    t_cl = build_draft_title(loc_with_road, "center_line")
    assert t_cl == "서울시 서초구 반포대로 부근 중앙선 침범 의심 신고"

    t_ts = build_draft_title(loc_with_road, "turn_signal")
    assert t_ts == "서울시 서초구 반포대로 부근 방향지시등 미점등 진로변경 의심 신고"

    t_nl = build_draft_title(loc_with_road, "night_lights")
    assert t_nl == "서울시 서초구 반포대로 부근 야간 등화 미점등 운행 의심 신고"

    t_hl = build_draft_title(loc_with_road, "highway_lane")
    assert t_hl == "서울시 서초구 반포대로 부근 고속도로 지정차로 위반 의심 신고"

    # 60자 초과 방지 확인
    long_loc = {"road_address": "가" * 100}
    t_long = build_draft_title(long_loc, "highway_lane")
    assert len(t_long) <= 60
    t_long_lc = build_draft_title(long_loc, "lane_change")
    assert len(t_long_lc) <= 60
    assert "제한 구간" not in t_long_lc


def test_build_template_draft_all_types():
    evidence = [EvidenceScene(file_name="증거1.jpg", time_sec=2.4)]

    # 1. other 유형 검증
    d_input_other = DraftInput(
        violation_type="other",
        occurred_at="2026-10-15T14:30:00",
        location={"road_address": "서울시 강남구 테헤란로"},
        plate_number="12가3456",
        extra_note="화물차가 1차로로 계속 달렸어요",
        evidence=evidence,
    )
    tmpl_other = build_template_draft(d_input_other, candidates=[])
    paragraphs_other = tmpl_other.body.split("\n\n")
    assert len(paragraphs_other) == 4
    assert tmpl_other.basis_chunk_ids == []
    # 3문단에 법령 조항("제N조")이 전혀 없어야 함!
    assert "제" not in paragraphs_other[2] or not re.search(r"제\s*\d+조", paragraphs_other[2])
    # 1문단 예시 칩 치환 확인
    assert CHIP_MAP["화물차가 1차로로 계속 달렸어요"] in paragraphs_other[0]
    # 2문단 유형 문구 확인
    assert "교통법규에 부합하지 않는 방식으로 운행하는" in paragraphs_other[1]

    # 2. turn_signal (방향지시등 미점등)
    d_input_ts = DraftInput(
        violation_type="turn_signal",
        occurred_at="2026-10-15T14:30:00",
        location={"road_address": "서울시 강남구 테헤란로"},
        plate_number="12가3456",
        extra_note="방향지시등을 켜지 않고 차로를 바꿨어요",
        evidence=evidence,
    )
    tmpl_ts = build_template_draft(d_input_ts, candidates=[])
    paragraphs_ts = tmpl_ts.body.split("\n\n")
    assert len(paragraphs_ts) == 4
    assert tmpl_ts.basis_chunk_ids == ["road_traffic_act:38:1:0"]
    assert "도로교통법 제38조 제1항" in paragraphs_ts[2]
    assert CHIP_MAP["방향지시등을 켜지 않고 차로를 바꿨어요"] in paragraphs_ts[0]
    assert "방향지시등을 켜지 않고 진로를 변경하는" in paragraphs_ts[1]

    # 3. night_lights (야간 등화 미점등)
    d_input_nl = DraftInput(
        violation_type="night_lights",
        occurred_at="2026-10-15T21:30:00",
        location={"road_address": "서울시 강남구 테헤란로"},
        plate_number=None,
        extra_note="밤인데 등을 모두 끈 채 달렸어요",
        evidence=evidence,
    )
    tmpl_nl = build_template_draft(d_input_nl, candidates=[])
    paragraphs_nl = tmpl_nl.body.split("\n\n")
    assert tmpl_nl.basis_chunk_ids == ["road_traffic_act:37:1:0"]
    assert "도로교통법 제37조 제1항" in paragraphs_nl[2]
    assert CHIP_MAP["밤인데 등을 모두 끈 채 달렸어요"] in paragraphs_nl[0]
    assert "야간에 전조등이나 미등 등 등화를 켜지 않고 운행하는" in paragraphs_nl[1]
    assert "[차량번호 입력]" in paragraphs_nl[3]

    # 4. highway_lane (고속도로 지정차로 위반)
    d_input_hl = DraftInput(
        violation_type="highway_lane",
        occurred_at="2026-10-15T14:30:00",
        location={"road_address": "경부고속도로 하행선"},
        plate_number="12가3456",
        extra_note="1차로에서 비켜 주지 않고 계속 달렸어요",
        evidence=evidence,
    )
    tmpl_hl = build_template_draft(d_input_hl, candidates=[])
    paragraphs_hl = tmpl_hl.body.split("\n\n")
    assert set(tmpl_hl.basis_chunk_ids) == {
        "road_traffic_act:60:1:0",
        "enforcement_rule:39:1:0",
    }
    assert "도로교통법 제60조 제1항" in paragraphs_hl[2]
    assert "고속도로에서 지정된 차로를 준수하지 않고 통행하는" in paragraphs_hl[1]


# ==============================================================================
# 6. 인용 검증(validate_draft) 규칙 검증
# ==============================================================================

def test_validate_draft_other_rules():
    d_input = DraftInput(
        violation_type="other",
        occurred_at="2026-10-15T14:30:00",
        location={"road_address": "서울시 서초구 반포대로"},
        plate_number="12가3456",
        extra_note="비정상 주행",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=1.5)],
    )

    # 1. 정해진 틀(조문 없음, basis_chunk_ids=[]) -> 통과
    tmpl_out = build_template_draft(d_input, candidates=[])
    issues = validate_draft(tmpl_out, d_input, candidates=[])
    assert issues == []

    # 2. other인데 basis_chunk_ids에 조문이 있으면 실패
    bad_out1 = DraftLLMOutput(
        title="교통법규 위반 차량 신고",
        body=tmpl_out.body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={},
    )
    issues1 = validate_draft(bad_out1, d_input, candidates=[])
    assert any("법령 근거를 가질 수 없습니다" in i for i in issues1)

    # 3. other인데 본문에 "제N조"가 언급되면 실패
    body_with_article = tmpl_out.body.replace(
        "해당 도로는",
        "도로교통법 제14조에 따라 해당 도로는"
    )
    bad_out2 = DraftLLMOutput(
        title="교통법규 위반 차량 신고",
        body=body_with_article,
        basis_chunk_ids=[],
        basis_reasons={},
    )
    issues2 = validate_draft(bad_out2, d_input, candidates=[])
    assert any("법령 조항을 인용할 수 없습니다" in i for i in issues2)


def test_validate_draft_unsupported_citation_whitelist():
    d_input = DraftInput(
        violation_type="turn_signal",
        occurred_at="2026-10-15T14:30:00",
        location={"road_address": "서울시 서초구 반포대로"},
        plate_number="12가3456",
        extra_note="방향지시등 미점등",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=1.5)],
    )

    # 1. 올바른 조문(도로교통법 제38조 제1항) -> 통과
    tmpl_out = build_template_draft(d_input, candidates=[])
    issues = validate_draft(tmpl_out, d_input, candidates=[])
    assert issues == []

    # 2. 대응표 밖 조문(예: 제14조 5항) 인용 시 실패
    bad_body = tmpl_out.body.replace("제38조 제1항", "제14조 제5항")
    bad_out = DraftLLMOutput(
        title=tmpl_out.title,
        body=bad_body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={},
    )
    issues_bad = validate_draft(bad_out, d_input, candidates=[])
    assert any("허용되지 않은 근거 조항" in i for i in issues_bad)


# ==============================================================================
# 7. 증거 이미지 렌더링 검증
# ==============================================================================

def test_render_evidence_image_all_types():
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    for code in get_all_violation_codes():
        img_bytes = render_evidence_image(
            frame=dummy_frame,
            violation_type=code,
            t_sec=3.2,
            vehicle_box=None,
            occurred_at="2026-10-15 14:30",
            location="서울시 강남구 테헤란로",
        )
        assert isinstance(img_bytes, bytes)
        assert len(img_bytes) > 0
        assert img_bytes[:2] == b"\xff\xd8"  # JPEG magic bytes
