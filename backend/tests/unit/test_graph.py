from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langgraph.types import Command

from app.config import settings
from app.graph.build import build_graph
from app.graph.nodes import safe_delete
from app.graph.state import AnalysisState
from app.services.draft import DraftLLMOutput
from app.services.gemini import VideoAnalysis, VideoDetection


@pytest.fixture(autouse=True)
def setup_tmp_dirs(tmp_path, monkeypatch):
    session_tmp = tmp_path / "sessions"
    session_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "SESSION_TMP_DIR", str(session_tmp))


def get_base_initial_state() -> AnalysisState:
    session_base = Path(settings.SESSION_TMP_DIR)
    out_dir = str(session_base.parent / "test_out" / "test_analysis_001")
    return {
        "analysis_id": "test_analysis_001",
        "user_id": "user_123",
        "video_path": "dummy_clip.mp4",
        "video_meta": {
            "duration_sec": 12.0,
            "fps": 5.0,
            "width": 800,
            "height": 600,
            "file_size_mb": 5.0,
        },
        "violation_type": "center_line",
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
        "out_dir": out_dir,
    }


def make_valid_llm_output(*args, evidence_count: int | None = None, **kwargs) -> DraftLLMOutput:
    prompt = kwargs.get("prompt_text", "")
    if evidence_count is None:
        if prompt:
            import re
            ev_section = prompt.split("[증거 장면]")[-1] if "[증거 장면]" in prompt else prompt
            if "[" in ev_section:
                ev_section = ev_section.split("[")[0]
            evs = re.findall(r"증거(\d+)\.jpg", ev_section)
            evidence_count = max([int(x) for x in evs]) if evs else 1
        else:
            evidence_count = 1

    p1 = "2026년 10월 10일 17시 42분경 경기도 수원시 팔달구 효원로 299 부근 도로에서 교통법규 위반 의심 행위를 목격하여 신고합니다."
    cites = ", ".join([f"증거{i}.jpg" for i in range(1, evidence_count + 1)])
    p2 = f"첨부한 {cites} 장면에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다."
    p3 = "관련 조항은 도로교통법 제13조 제3항입니다. 차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 합니다."
    p4 = f"위반 의심 차량의 번호는 12가3456입니다. 첨부한 증거 사진 {evidence_count}장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    body = f"{p1}\n\n{p2}\n\n{p3}\n\n{p4}"

    return DraftLLMOutput(
        title="경기도 수원시 팔달구 효원로 299 부근 중앙선 침범 의심 신고",
        body=body,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 합니다."},
        checklist=["증거 사진 번호판 식별 확인"],
    )


def make_invalid_llm_output() -> DraftLLMOutput:
    # 1문단만 있고 단정 표현 포함
    return DraftLLMOutput(
        title="중앙선 침범 신고",
        body="해당 차량이 명백하게 중앙선을 침범하여 위반했으므로 벌금을 부과해 주세요.",
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={},
        checklist=[],
    )


# ---------------------------------------------------------------------------
# ① 정상 흐름: 멈춤 1 -> 재개 -> 멈춤 2 -> 확정 -> finalize 도달
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.render_evidence_image", return_value=b"fake_jpeg")
@patch("app.graph.nodes.call_draft_model")
@patch("app.graph.nodes.build_legal_context")
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_1_normal_flow(
    mock_analyze_video,
    mock_build_legal,
    mock_call_draft,
    mock_render_evidence,
):
    # Mock video analysis
    det = VideoDetection(
        violation_type="center_line",
        start_time="00:09.0",
        end_time="00:10.8",
        confidence=0.95,
        vehicle_box=[400, 200, 600, 400],
        plate_boxes=[],
        lane_marking="yellow_center",
        rationale="황색 실선 중앙선을 넘어 좌회전",
    )
    mock_analyze_video.return_value = (
        VideoAnalysis(detections=[det], video_quality_note="양호"),
        {}, 1, 1, {},
    )

    # Mock legal bundle
    mock_build_legal.return_value = {
        "chunks": [{"chunk_id": "road_traffic_act:13:3:0", "content": "중앙 우측 통행", "law_id": "road_traffic_act", "article_no": "13", "paragraph_no": 3}],
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
    }

    # Mock draft model
    mock_call_draft.side_effect = make_valid_llm_output

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s1"}}
    state = get_base_initial_state()

    # 1단계 실행: await_user_inputs에서 멈춤 (Pause 1)
    res1 = graph.invoke(state, config=config)
    assert "__interrupt__" in res1
    interrupt_info = res1["__interrupt__"][0].value
    assert interrupt_info["video_model_used"] is not None
    assert len(interrupt_info["recommended_times"]) > 0

    # 2단계 실행: 문진 답과 선택 장면 시각을 넣어 재개 -> human_review에서 멈춤 (Pause 2)
    resume_payload_1 = {
        "action": "continue",
        "intake": {
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            "plate_number": "12가3456",
            "extra_note": "중앙선을 넘어 좌회전했어요",
        },
        "times": [9.0, 9.9, 10.8],
    }
    res2 = graph.invoke(Command(resume=resume_payload_1), config=config)
    assert "__interrupt__" in res2
    interrupt_info_2 = res2["__interrupt__"][0].value
    assert "draft" in interrupt_info_2
    assert interrupt_info_2["regenerate_left"] == 1
    assert interrupt_info_2["draft"]["citation_check"]["passed"] is True

    # 3단계 실행: approve로 확정 -> finalize를 거쳐 종료
    resume_payload_2 = {"action": "approve"}
    res3 = graph.invoke(Command(resume=resume_payload_2), config=config)

    assert "__interrupt__" not in res3
    assert res3["review_action"] == "approve"
    assert res3["final_draft"] is not None
    assert res3["video_path"] is None  # build_evidence 후 정리 확인

    # 이벤트 기록 확인
    event_steps = [e["step"] for e in res3["events"]]
    expected_order = [
        "preprocess",
        "extract_frames",
        "analyze_video",
        "prepare_candidates",
        "await_user_inputs",
        "build_evidence",
        "retrieve_law",
        "generate_draft",
        "verify_draft",
        "human_review",
        "finalize",
    ]
    for step in expected_order:
        assert step in event_steps


# ---------------------------------------------------------------------------
# ② 멈춤 1에서 중단(abort): finalize로 직행해 끝남
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_2_abort_at_pause_1(mock_analyze_video):
    mock_analyze_video.return_value = (
        VideoAnalysis(detections=[], video_quality_note="양호"),
        {}, 1, 1, {},
    )

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s2"}}
    state = get_base_initial_state()

    # Pause 1 도달
    res1 = graph.invoke(state, config=config)
    assert "__interrupt__" in res1

    # abort로 재개
    res2 = graph.invoke(Command(resume={"action": "abort"}), config=config)
    assert "__interrupt__" not in res2
    assert res2["review_action"] == "abort"

    event_steps = [e["step"] for e in res2["events"]]
    assert "await_user_inputs" in event_steps
    assert "finalize" in event_steps
    # draft 생성 노드들은 건너뜀
    assert "generate_draft" not in event_steps
    assert "verify_draft" not in event_steps
    assert "human_review" not in event_steps


# ---------------------------------------------------------------------------
# ③ 검증 실패 1회 -> 재생성 성공 -> 멈춤 2
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.render_evidence_image", return_value=b"fake_jpeg")
@patch("app.graph.nodes.call_draft_model")
@patch("app.graph.nodes.build_legal_context")
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_3_retry_on_first_validation_failure(
    mock_analyze_video,
    mock_build_legal,
    mock_call_draft,
    mock_render_evidence,
):
    mock_analyze_video.return_value = (
        VideoAnalysis(detections=[], video_quality_note="양호"),
        {}, 1, 1, {},
    )
    mock_build_legal.return_value = {
        "chunks": [{"chunk_id": "road_traffic_act:13:3:0", "content": "중앙 우측 통행", "law_id": "road_traffic_act", "article_no": "13", "paragraph_no": 3}],
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
    }

    # 1회차 실패, 2회차 성공
    mock_call_draft.side_effect = [
        make_invalid_llm_output(),
        make_valid_llm_output(evidence_count=1),
    ]

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s3"}}
    state = get_base_initial_state()

    graph.invoke(state, config=config)
    res2 = graph.invoke(
        Command(resume={
            "action": "continue",
            "intake": {
                "violation_type": "center_line",
                "occurred_at": "2026-10-10T17:42:00+09:00",
                "location": {"road_address": "수원시 효원로 299"},
                "plate_number": "12가3456",
            },
            "times": [9.0],
        }),
        config=config,
    )

    # Pause 2에 도달
    assert "__interrupt__" in res2
    draft = res2["__interrupt__"][0].value["draft"]
    assert draft["citation_check"]["passed"] is True
    assert draft["citation_check"]["attempts"] == 2
    assert len(draft["citation_check"]["first_attempt_issues"]) > 0


# ---------------------------------------------------------------------------
# ④ 검증 실패 2회 -> 정해진 틀 적용 -> 멈춤 2
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.render_evidence_image", return_value=b"fake_jpeg")
@patch("app.graph.nodes.call_draft_model")
@patch("app.graph.nodes.build_legal_context")
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_4_fallback_template_after_two_failures(
    mock_analyze_video,
    mock_build_legal,
    mock_call_draft,
    mock_render_evidence,
):
    mock_analyze_video.return_value = (
        VideoAnalysis(detections=[], video_quality_note="양호"),
        {}, 1, 1, {},
    )
    mock_build_legal.return_value = {
        "chunks": [{"chunk_id": "road_traffic_act:13:3:0", "content": "중앙 우측 통행", "law_id": "road_traffic_act", "article_no": "13", "paragraph_no": 3}],
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
    }

    # 2번 모두 검증 실패
    mock_call_draft.side_effect = [
        make_invalid_llm_output(),
        make_invalid_llm_output(),
    ]

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s4"}}
    state = get_base_initial_state()

    graph.invoke(state, config=config)
    res2 = graph.invoke(
        Command(resume={
            "action": "continue",
            "intake": {
                "violation_type": "center_line",
                "occurred_at": "2026-10-10T17:42:00+09:00",
                "location": {"road_address": "수원시 효원로 299"},
            },
            "times": [9.0],
        }),
        config=config,
    )

    # Pause 2에 도달
    assert "__interrupt__" in res2
    draft = res2["__interrupt__"][0].value["draft"]
    assert draft["citation_check"]["fallback_used"] is True
    assert draft["model"] == "template"


# ---------------------------------------------------------------------------
# ⑤ 멈춤 2에서 다시 추천받기 1회 -> regenerate_count=1, 재생성 성공 ->
#    두 번째 다시 추천받기 요청은 human_review에서 다시 멈춤 (1회 무료 규칙) -> approve로 finalize
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.render_evidence_image", return_value=b"fake_jpeg")
@patch("app.graph.nodes.call_draft_model")
@patch("app.graph.nodes.build_legal_context")
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_5_regenerate_limit_one_time(
    mock_analyze_video,
    mock_build_legal,
    mock_call_draft,
    mock_render_evidence,
):
    mock_analyze_video.return_value = (
        VideoAnalysis(detections=[], video_quality_note="양호"),
        {}, 1, 1, {},
    )
    mock_build_legal.return_value = {
        "chunks": [{"chunk_id": "road_traffic_act:13:3:0", "content": "중앙 우측 통행", "law_id": "road_traffic_act", "article_no": "13", "paragraph_no": 3}],
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
    }
    mock_call_draft.side_effect = make_valid_llm_output

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s5"}}
    state = get_base_initial_state()

    # Pause 1
    graph.invoke(state, config=config)
    # Pause 2
    res2 = graph.invoke(
        Command(resume={
            "action": "continue",
            "intake": {
                "violation_type": "center_line",
                "occurred_at": "2026-10-10T17:42:00+09:00",
                "location": {"road_address": "수원시 효원로 299"},
                "plate_number": "12가3456",
            },
            "times": [9.0],
        }),
        config=config,
    )
    assert "__interrupt__" in res2
    assert mock_call_draft.call_count == 1

    # 첫 번째 다시 추천받기 요청 -> regenerate_count = 1, 재생성되어 Pause 2로 복귀
    res3 = graph.invoke(Command(resume={"action": "regenerate"}), config=config)
    assert "__interrupt__" in res3
    interrupt_info_3 = res3["__interrupt__"][0].value
    assert interrupt_info_3["regenerate_left"] == 0
    assert mock_call_draft.call_count == 2

    # 두 번째 다시 추천받기 요청 -> 1회 무료 한도 초과이므로 확정하지 않고 human_review에서 다시 멈춤
    res4 = graph.invoke(Command(resume={"action": "regenerate"}), config=config)
    assert "__interrupt__" in res4
    interrupt_info_4 = res4["__interrupt__"][0].value
    assert interrupt_info_4["regenerate_left"] == 0
    assert interrupt_info_4.get("message") == "다시 추천받기는 1회 제공됩니다"
    assert res4.get("review_action") != "approve"
    assert res4.get("final_draft") is None
    # 초안 모델 호출 횟수가 늘지 않음
    assert mock_call_draft.call_count == 2

    # 그다음 approve를 보내야 finalize
    res5 = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in res5
    assert res5["review_action"] == "approve"
    assert res5["final_draft"] is not None
    assert res5["regenerate_count"] == 1
    assert mock_call_draft.call_count == 2


# ---------------------------------------------------------------------------
# ⑥ 영상 모델 둘 다 실패(mock) -> detections=[]로 멈춤 1에 도달
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_6_both_video_models_fail(mock_analyze_video):
    # 기본 모델과 폴백 모델 모두 에러 발생
    mock_analyze_video.side_effect = RuntimeError("Service Unavailable 503")

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s6"}}
    state = get_base_initial_state()

    res1 = graph.invoke(state, config=config)
    assert "__interrupt__" in res1
    interrupt_info = res1["__interrupt__"][0].value

    assert interrupt_info["video_model_used"] is None
    assert interrupt_info["recommended_times"] == []
    assert res1["detections"] == []
    assert res1["ai_candidate"] is None


# ---------------------------------------------------------------------------
# ⑦ 영상 기본 모델 503(mock) -> 폴백 모델이 호출되고 video_model_used="gemini-3.5-flash-lite" 기록
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.service_analyze_video")
def test_scenario_7_primary_model_fallback(mock_analyze_video):
    fallback_det = VideoDetection(
        violation_type="center_line",
        start_time="00:09.0",
        end_time="00:10.8",
        confidence=0.88,
        vehicle_box=[400, 200, 600, 400],
        plate_boxes=[],
        lane_marking="yellow_center",
        rationale="황색 실선 중앙선 침범",
    )

    # 1회차(기본 모델) 503 에러 -> 2회차(폴백 모델) 성공
    mock_analyze_video.side_effect = [
        RuntimeError("503 Server Error"),
        (VideoAnalysis(detections=[fallback_det], video_quality_note="폴백 성공"), {}, 1, 1, {}),
    ]

    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_s7"}}
    state = get_base_initial_state()

    res1 = graph.invoke(state, config=config)
    assert "__interrupt__" in res1
    interrupt_info = res1["__interrupt__"][0].value

    assert interrupt_info["video_model_used"] == "gemini-3.5-flash-lite"
    assert res1["video_model_used"] == "gemini-3.5-flash-lite"
    assert res1["ai_candidate"] is not None
    assert len(res1["detections"]) == 1

    # 두 번째 호출의 model 인자가 GEMINI_VIDEO_FALLBACK_MODEL인지 call_args로 확인
    assert mock_analyze_video.call_count == 2
    second_call = mock_analyze_video.call_args_list[1]
    assert second_call.kwargs.get("model") == settings.GEMINI_VIDEO_FALLBACK_MODEL


# ---------------------------------------------------------------------------
# ⑧ safe_delete 안전장치 테스트 (tmp_path 사용)
# ---------------------------------------------------------------------------
def test_safe_delete_guards(tmp_path):
    session_dir = tmp_path / "sessions" / "test_sess"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inside file: 정상 삭제
    inside_file = session_dir / "temp_video.mp4"
    inside_file.write_text("dummy", encoding="utf-8")
    assert inside_file.exists()
    ok, warn = safe_delete(inside_file, session_dir=session_dir)
    assert ok is True
    assert warn is None
    assert not inside_file.exists()

    # 2. Outside file: 삭제 거절 및 경고 반환, 파일 보존
    outside_file = tmp_path / "outside.mp4"
    outside_file.write_text("keep", encoding="utf-8")
    assert outside_file.exists()
    ok, warn = safe_delete(outside_file, session_dir=session_dir)
    assert ok is False
    assert warn is not None
    assert warn["step"] == "safe_delete"
    assert "삭제 거절" in warn["message"]
    assert outside_file.exists()

    # 3. ".." 상대 경로 탈출: 삭제 거절 및 파일 보존
    traversal_path = session_dir / ".." / "outside.mp4"
    ok, warn = safe_delete(traversal_path, session_dir=session_dir)
    assert ok is False
    assert warn is not None
    assert "삭제 거절" in warn["message"]
    assert outside_file.exists()

    # 4. 세션 디렉토리 전체 삭제 (is_dir=True)
    sub_dir = session_dir / "evidence"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_file = sub_dir / "ev1.jpg"
    sub_file.write_text("photo", encoding="utf-8")

    ok, warn = safe_delete(session_dir, session_dir=session_dir, is_dir=True)
    assert ok is True
    assert warn is None
    assert not session_dir.exists()

    # 5. 세션 베이스(루트) 디렉토리 삭제 거절
    session_base = tmp_path / "sessions"
    ok, warn = safe_delete(session_base, session_dir=session_base, is_dir=True)
    assert ok is False
    assert warn is not None
    assert "세션 루트 디렉토리" in warn["message"]

    # 6. session_dir에 세션 루트 밖 경로(tmp_path/other)를 넘기면 거절
    other_dir = tmp_path / "other"
    other_dir.mkdir(parents=True, exist_ok=True)
    other_file = other_dir / "file.txt"
    other_file.write_text("hello", encoding="utf-8")
    ok, warn = safe_delete(other_file, session_dir=other_dir)
    assert ok is False
    assert warn is not None
    assert "삭제 거절" in warn["message"]
    assert other_file.exists()


# ---------------------------------------------------------------------------
# ⑨ 체크포인터 선택 테스트 (기본 memory)
# ---------------------------------------------------------------------------
def test_checkpointer_selection():
    from langgraph.checkpoint.memory import MemorySaver
    from app.graph.checkpointer import get_checkpointer

    cp = get_checkpointer("memory")
    assert isinstance(cp, MemorySaver)

    cp_default = get_checkpointer()
    assert isinstance(cp_default, MemorySaver)


# ---------------------------------------------------------------------------
# ⑩ AI 미지원 유형도 프레임이 추출되고 analyze_video는 건너뜀
# ---------------------------------------------------------------------------
@patch("app.graph.nodes.extract_candidate_frames")
def test_unsupported_violation_type_extracts_frames(mock_extract_frames, tmp_path):
    video_file = tmp_path / "test_clip.mp4"
    video_file.write_bytes(b"dummy_video_bytes")

    mock_extract_frames.return_value = [
        {"index": 1, "t_sec": 1.0},
        {"index": 2, "t_sec": 2.0},
    ]
    graph = build_graph()
    config = {"configurable": {"thread_id": "thread_unsupported"}}
    state = get_base_initial_state()
    state["video_path"] = str(video_file)
    state["violation_type"] = "other"

    res1 = graph.invoke(state, config=config)
    assert "__interrupt__" in res1
    interrupt_info = res1["__interrupt__"][0].value

    assert interrupt_info["video_model_used"] is None
    assert interrupt_info["recommended_times"] == []
    assert len(interrupt_info["candidate_frames"]) == 2

    event_steps = [e["step"] for e in res1["events"]]
    assert "extract_frames" in event_steps
    assert "analyze_video" not in event_steps


