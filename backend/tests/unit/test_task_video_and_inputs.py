import ast
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app.api.analyses import (
    IntakeModel,
    LocationModel,
    parse_and_validate_occurred_at,
    validate_intake_inputs,
    _build_snapshot_data,
)
from app.db.repository import ANALYSES_COLUMNS, InMemoryAnalysisRepository
from app.graph.nodes import analyze_video as node_analyze_video
from app.services.event_manager import event_manager
from app.services.evidence import format_candidate_frames
from app.services.gemini import analyze_video as service_analyze_video
import app.services.workflow as workflow_module
import app.graph.nodes as nodes_module
import app.api.analyses as analyses_module


def test_deadline_exceeded_raises_immediately_without_waiting(tmp_path):
    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy video content")

    # Deadline already in the past
    past_deadline = time.time() - 1.0

    t0 = time.time()
    with pytest.raises(TimeoutError, match="Deadline exceeded"):
        service_analyze_video(
            video_path=str(fake_video),
            client=MagicMock(),
            deadline=past_deadline,
        )
    elapsed = time.time() - t0
    # Must fail immediately without waiting
    assert elapsed < 0.2


def test_deadline_aborts_retry_when_delay_exceeds_deadline(tmp_path):
    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy video content")

    mock_client = MagicMock()
    # Mock upload
    mock_file = MagicMock()
    mock_file.name = "files/test"
    mock_file.uri = "https://example.com/test"
    mock_file.state = "ACTIVE"
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value = mock_file

    # Mock 429 error on create
    err_429 = Exception("429 resource exhausted rate limit")
    setattr(err_429, "status_code", 429)
    mock_client.interactions.create.side_effect = err_429

    # Set deadline 2 seconds in future (far less than 65s retry delay)
    deadline = time.time() + 2.0
    t0 = time.time()
    with pytest.raises(Exception):
        service_analyze_video(
            video_path=str(fake_video),
            client=mock_client,
            deadline=deadline,
        )
    elapsed = time.time() - t0
    # Must abort retry immediately instead of sleeping 65s!
    assert elapsed < 3.0


def test_analyze_video_primary_and_fallback_fail_returns_unavailable():
    state = {
        "analysis_id": "test-ana-unavailable",
        "video_path": "non_existent.mp4",
        "violation_type": "center_line",
        "video_meta": {"fps": 5.0},
    }

    published_events = []

    def fake_publish(aid, ev_name, data):
        published_events.append({"aid": aid, "event": ev_name, "data": data})

    with patch.object(event_manager, "publish", side_effect=fake_publish), \
         patch("app.graph.nodes.service_analyze_video", side_effect=RuntimeError("API error")):
        res = node_analyze_video(state)

    assert res["detections"] == []
    assert res["ai_candidate"] is None
    assert res["ai_status"] == "unavailable"

    # Verify ai_result event was published
    ai_events = [e for e in published_events if e["event"] == "ai_result"]
    assert len(ai_events) == 1
    assert ai_events[0]["data"]["ai_status"] == "unavailable"
    assert ai_events[0]["data"]["ai_candidate"] is None


def test_analyze_video_success_sets_ai_status_ok():
    mock_detection = MagicMock()
    mock_detection.model_dump.return_value = {
        "violation_type": "center_line",
        "start_time": "00:03.0",
        "end_time": "00:05.0",
        "confidence": 0.9,
        "vehicle_box": [100, 200, 300, 400],
        "lane_marking": "yellow_center",
        "rationale": "중앙선 침범",
    }
    mock_result = MagicMock()
    mock_result.detections = [mock_detection]

    state = {
        "analysis_id": "test-ana-ok",
        "video_path": "non_existent.mp4",
        "violation_type": "center_line",
        "video_meta": {"fps": 5.0},
    }

    with patch("app.graph.nodes.service_analyze_video", return_value=(mock_result, {}, 1, 1, {})):
        res = node_analyze_video(state)

    assert res["ai_status"] == "ok"
    assert res["ai_candidate"] is not None
    assert res["ai_candidate"]["violation_type"] == "center_line"


def test_occurred_at_future_and_past_rejection():
    kst = timezone(timedelta(hours=9))
    now = datetime.now(kst)

    # 1. Normal valid time (1 hour ago)
    valid_time = (now - timedelta(hours=1)).isoformat()
    dt = parse_and_validate_occurred_at(valid_time)
    assert dt is not None

    # 2. Future time (+10 minutes)
    future_time = (now + timedelta(minutes=10)).isoformat()
    with pytest.raises(HTTPException) as exc_info:
        parse_and_validate_occurred_at(future_time)
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["code"] == "FUTURE_OCCURRED_AT"

    # 3. Past time (> 1 year ago, e.g. 400 days ago)
    past_time = (now - timedelta(days=400)).isoformat()
    with pytest.raises(HTTPException) as exc_info2:
        parse_and_validate_occurred_at(past_time)
    assert exc_info2.value.status_code == 400
    assert exc_info2.value.detail["code"] == "PAST_OCCURRED_AT"
    assert exc_info2.value.detail["message"] == "올바른 일시를 입력해 주세요."


def test_validate_intake_inputs_violations():
    # 1. Road address > 100 chars
    long_loc = IntakeModel(location=LocationModel(road_address="A" * 101))
    with pytest.raises(HTTPException) as exc1:
        validate_intake_inputs(long_loc)
    assert exc1.value.status_code == 400
    assert exc1.value.detail["code"] == "LOCATION_TOO_LONG"
    assert exc1.value.detail["message"] == "발생 장소는 100자 이하로 입력해 주세요."

    # 2. Plate number invalid format
    bad_plate = IntakeModel(plate_number="123가456")
    with pytest.raises(HTTPException) as exc2:
        validate_intake_inputs(bad_plate)
    assert exc2.value.status_code == 400
    assert exc2.value.detail["code"] == "INVALID_PLATE_NUMBER"
    assert "차량번호 형식이 올바르지 않습니다" in exc2.value.detail["message"]

    # 3. Extra note > 500 chars
    long_note = IntakeModel(extra_note="가" * 501)
    with pytest.raises(HTTPException) as exc3:
        validate_intake_inputs(long_note)
    assert exc3.value.status_code == 400
    assert exc3.value.detail["code"] == "NOTE_TOO_LONG"
    assert exc3.value.detail["message"] == "추가 설명은 500자 이하로 입력해 주세요."


def test_validate_intake_inputs_success():
    # Normal inputs with spaces in plate
    valid_intake1 = IntakeModel(
        location=LocationModel(road_address="서울특별시 강남구 테헤란로 123"),
        plate_number=" 12가 3456 ",
        extra_note="정상적인 추가 설명입니다.",
    )
    validate_intake_inputs(valid_intake1)  # should not raise

    # Region plate with spaces
    valid_intake2 = IntakeModel(
        location=LocationModel(road_address="경기도 성남시 분당구 판교역로 100"),
        plate_number=" 서울 12 가 3456 ",
    )
    validate_intake_inputs(valid_intake2)  # should not raise

    # Empty / None plate and notes (e.g. unknown plate)
    valid_intake3 = IntakeModel(
        location=LocationModel(road_address="부산광역시 해운대구"),
        plate_number="",
        extra_note=None,
    )
    validate_intake_inputs(valid_intake3)  # should not raise


def test_db_migration_columns_match_whitelist():
    """supabase/migrations 의 safedrive.analyses 정의에서 컬럼을 추출하여 ANALYSES_COLUMNS 와 일치하는지 검증."""
    root_dir = Path(__file__).resolve().parents[3]
    migration_dir = root_dir / "supabase" / "migrations"
    migration_files = sorted(migration_dir.glob("*.sql"))

    parsed_cols = set()
    create_table_regex = re.compile(
        r"create\s+table\s+(?:if\s+not\s+exists\s+)?safedrive\.analyses\s*\((.*?)\);",
        re.IGNORECASE | re.DOTALL,
    )
    col_def_regex = re.compile(
        r"^\s*([a-zA-Z0-9_]+)\s+(?:uuid|text|timestamptz|numeric|jsonb|int|smallint|boolean|bigint|varchar)\b",
        re.IGNORECASE,
    )
    alter_add_col_regex = re.compile(
        r"alter\s+table\s+safedrive\.analyses\s+add\s+column\s+([a-zA-Z0-9_]+)",
        re.IGNORECASE,
    )

    for mf in migration_files:
        content = mf.read_text(encoding="utf-8")
        # Check CREATE TABLE
        match = create_table_regex.search(content)
        if match:
            for line in match.group(1).splitlines():
                col_match = col_def_regex.match(line)
                if col_match:
                    parsed_cols.add(col_match.group(1).lower())

        # Check ALTER TABLE ADD COLUMN
        for col_match in alter_add_col_regex.findall(content):
            parsed_cols.add(col_match.strip().lower())

    assert parsed_cols == set(ANALYSES_COLUMNS)
    assert "ai_status" not in parsed_cols


def test_backend_update_analysis_calls_use_only_whitelisted_columns():
    """백엔드 코드(app/)에서 repo.update_analysis 에 넘기는 모든 dict 키가 스키마 컬럼의 부분집합인지 정적 검사."""
    backend_app_dir = Path(__file__).resolve().parents[2] / "app"
    py_files = list(backend_app_dir.rglob("*.py"))

    detected_keys = set()

    for pf in py_files:
        code = pf.read_text(encoding="utf-8")
        tree = ast.parse(code, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                func_name = None
                if isinstance(func, ast.Attribute):
                    func_name = func.attr
                elif isinstance(func, ast.Name):
                    func_name = func.id

                if func_name in ("update_analysis", "create_analysis"):
                    # Find dict arguments
                    for arg in node.args:
                        if isinstance(arg, ast.Dict):
                            for k in arg.keys:
                                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                    detected_keys.add(k.value)

    invalid_keys = detected_keys - ANALYSES_COLUMNS
    assert not invalid_keys, f"Found non-whitelisted columns passed to repository: {invalid_keys}"
    assert "ai_status" not in detected_keys


def test_in_memory_repository_enforces_column_whitelist():
    repo = InMemoryAnalysisRepository()
    uid = "00000000-0000-0000-0000-000000000001"
    aid = "11111111-1111-1111-1111-111111111111"

    # create_analysis with invalid column fails
    with pytest.raises(KeyError, match="Invalid columns"):
        repo.create_analysis({
            "id": aid,
            "user_id": uid,
            "violation_type": "lane_change",
            "ai_status": "ok",  # Non-existent column!
        })

    # create_analysis with valid columns succeeds
    created = repo.create_analysis({
        "id": aid,
        "user_id": uid,
        "violation_type": "lane_change",
        "status": "queued",
    })
    assert created["id"] == aid

    # update_analysis with invalid column fails
    with pytest.raises(KeyError, match="Invalid columns"):
        repo.update_analysis(aid, {"ai_status": "unavailable"})

    # update_analysis with valid columns succeeds
    updated = repo.update_analysis(aid, {"status": "awaiting_inputs", "video_model_used": "gemini-1.5-flash"})
    assert updated["status"] == "awaiting_inputs"
    assert updated["video_model_used"] == "gemini-1.5-flash"


def test_ai_status_in_snapshot_and_no_db_column_dependency():
    analysis = {
        "id": "test-123",
        "user_id": "user-123",
        "violation_type": "center_line",
        "status": "awaiting_inputs",
        "ai_candidate": {"violation_type": "center_line"},
        "regenerate_count": 0,
        "created_at": "2026-10-20T10:00:00Z",
        "updated_at": "2026-10-20T10:00:00Z",
    }
    # No "ai_status" in analysis dict!
    assert "ai_status" not in analysis

    snap = _build_snapshot_data(analysis)
    assert snap["ai_status"] == "ok"

    # Queued / running analysis always returns "running"
    analysis_running = dict(analysis, status="running")
    snap_running = _build_snapshot_data(analysis_running)
    assert snap_running["ai_status"] == "running"


def test_format_candidate_frames_strips_internal_path_and_converts_keys():
    """후보 프레임 변환 시 path 등 내부 경로가 완전히 제거되고 frame_no/time으로 표준화되는지 확인 (a)."""
    raw_frames = [
        {"index": 1, "t_sec": 1.234, "path": "D:\\secret\\user_evidence_01.jpg"},
        {"index": 2, "t_sec": 4.567, "path": "D:\\secret\\user_evidence_02.jpg"},
        {"frame_no": 3, "time": 7.891, "path": "/var/data/cand_03.jpg"},
    ]
    formatted = format_candidate_frames(raw_frames)

    assert len(formatted) == 3
    assert formatted == [
        {"frame_no": 1, "time": 1.23},
        {"frame_no": 2, "time": 4.57},
        {"frame_no": 3, "time": 7.89},
    ]

    for item in formatted:
        assert set(item.keys()) == {"frame_no", "time"}
        assert "path" not in item
        assert "index" not in item
        assert "t_sec" not in item
        assert isinstance(item["frame_no"], int)
        assert isinstance(item["time"], float)


def test_awaiting_inputs_event_payload_candidate_frames_has_no_path():
    """awaiting_inputs 이벤트 발행 시 candidate_frames 페이로드에 path가 없고 frame_no/time만 포함되는지 확인 (a)."""
    published = []

    def fake_publish(aid, ev_name, data):
        published.append({"aid": aid, "event": ev_name, "data": data})

    mock_graph = MagicMock()
    mock_graph.stream.return_value = [{"__interrupt__": ()}]
    mock_state = MagicMock()
    mock_state.values = {
        "candidate_frames": [
            {"index": 1, "t_sec": 2.5, "path": "/internal/server/path/frame_1.jpg"},
            {"index": 2, "t_sec": 5.0, "path": "/internal/server/path/frame_2.jpg"},
        ],
        "recommended_times": [2.5],
        "video_model_used": "gemini-1.5-flash",
        "ai_candidate": {"violation_type": "lane_change"},
        "ai_status": "ok",
    }
    mock_graph.get_state.return_value = mock_state

    mock_repo = MagicMock()
    with patch.object(event_manager, "publish", side_effect=fake_publish), \
         patch("app.services.workflow.build_graph", return_value=mock_graph), \
         patch("app.services.workflow.get_repository_instance", return_value=mock_repo):
        workflow_module.run_graph_phase1("test-aid-awaiting", "test-uid", "fake.mp4", "lane_change")

    awaiting_events = [e for e in published if e["event"] == "awaiting_inputs"]
    assert len(awaiting_events) == 1
    cand_frames = awaiting_events[0]["data"]["candidate_frames"]
    assert len(cand_frames) == 2
    for item in cand_frames:
        assert set(item.keys()) == {"frame_no", "time"}
        assert "path" not in item
        assert isinstance(item["frame_no"], int)
        assert isinstance(item["time"], float)


def test_consistent_frame_formatting_across_get_frames_ready_awaiting_inputs():
    """GET /analyses/{id}, frames_ready, awaiting_inputs 세 곳 모두 동일한 format_candidate_frames 함수를 공유하는지 확인 (b)."""
    # 1. analyses.py, nodes.py, workflow.py 세 모듈이 동일한 함수 객체를 참조하는지 확인
    assert analyses_module.format_candidate_frames is format_candidate_frames
    assert nodes_module.format_candidate_frames is format_candidate_frames
    assert workflow_module.format_candidate_frames is format_candidate_frames

    # 2. 동일한 raw_frames 입력에 대해 세 곳에서 사용하는 변환 로직 결과가 완전히 일치하는지 확인
    raw_frames = [
        {"index": 1, "t_sec": 3.1415, "path": "/tmp/frame1.jpg"},
        {"index": 2, "t_sec": 6.2830, "path": "/tmp/frame2.jpg"},
    ]
    expected_output = [
        {"frame_no": 1, "time": 3.14},
        {"frame_no": 2, "time": 6.28},
    ]

    out_analyses = analyses_module.format_candidate_frames(raw_frames)
    out_nodes = nodes_module.format_candidate_frames(raw_frames)
    out_workflow = workflow_module.format_candidate_frames(raw_frames)

    assert out_analyses == expected_output
    assert out_nodes == expected_output
    assert out_workflow == expected_output
    assert out_analyses == out_nodes == out_workflow


