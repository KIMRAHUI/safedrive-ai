from collections.abc import Iterator, Mapping
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from app import observability
from app.config import settings
from app.observability import (
    build_langgraph_config,
    calculate_cost_details,
    flush_langfuse,
    get_langfuse_callback_handler,
    get_langfuse_client,
    get_trace_id_for_analysis,
    load_model_prices,
    mask_sensitive_data,
    record_report_trace_summary,
    reset_langfuse_client,
    trace_embedding,
    trace_generation,
)


@pytest.fixture(autouse=True)
def _clean_langfuse_state() -> Iterator[None]:
    reset_langfuse_client()
    yield
    reset_langfuse_client()


def test_empty_keys_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    """LANGFUSE_ENABLED=True여도 키가 비어 있으면 완전히 꺼짐(no-op)으로 동작해야 한다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "")

    assert get_langfuse_client() is None
    assert get_langfuse_callback_handler("analysis-001") is None

    cfg = build_langgraph_config("analysis-001")
    assert cfg == {"configurable": {"thread_id": "analysis-001"}}
    assert "callbacks" not in cfg
    assert "metadata" not in cfg

    with trace_generation(name="test_gen", model="gemini-3.5-flash-lite", input_data={"q": "hi"}) as gen:
        gen.record_success(output={"ans": "ok"}, usage={"prompt_token_count": 10, "candidates_token_count": 5})

    flush_langfuse()


def test_init_failure_graceful_fallback(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """키가 있어도 초기화/연결 실패 시 예외를 던지지 않고 경고 로그 1줄만 남기고 추적을 포기해야 한다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_HOST", "https://jp.cloud.langfuse.com")

    mock_cls = MagicMock(side_effect=RuntimeError("connection refused"))
    monkeypatch.setattr(observability, "Langfuse", mock_cls)

    with caplog.at_level(logging.WARNING):
        client = get_langfuse_client()

    assert client is None
    warning_lines = [r for r in caplog.records if r.levelname == "WARNING" and "Langfuse" in r.message]
    assert len(warning_lines) == 1

    cfg = build_langgraph_config("analysis-002")
    assert cfg == {"configurable": {"thread_id": "analysis-002"}}


def test_client_and_callback_receive_explicit_host_and_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """LANGFUSE_HOST와 마스킹 함수가 클라이언트에 명시적으로 전달되고 session_id=analysis_id로 설정된다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_HOST", "https://jp.cloud.langfuse.com")

    fake_client = MagicMock()
    mock_cls = MagicMock(return_value=fake_client)
    mock_cls.create_trace_id.return_value = "a" * 32
    fake_handler = MagicMock()
    mock_cb_cls = MagicMock(return_value=fake_handler)
    monkeypatch.setattr(observability, "Langfuse", mock_cls)
    monkeypatch.setattr(observability, "CallbackHandler", mock_cb_cls)

    client = get_langfuse_client()
    assert client is fake_client
    mock_cls.assert_called_once_with(
        public_key="pk-lf-test-dummy",
        secret_key="sk-lf-test-dummy",
        base_url="https://jp.cloud.langfuse.com",
        host="https://jp.cloud.langfuse.com",
        mask=mask_sensitive_data,
    )

    cfg = build_langgraph_config("analysis-session-99")
    assert cfg["configurable"] == {"thread_id": "analysis-session-99"}
    assert cfg["metadata"] == {"langfuse_session_id": "analysis-session-99"}
    assert "user_id" not in cfg["configurable"]
    assert "langfuse_user_id" not in cfg["metadata"]
    assert cfg["callbacks"] == [fake_handler]
    mock_cb_cls.assert_called_once_with(
        public_key="pk-lf-test-dummy",
        trace_context={"trace_id": "a" * 32},
    )


def test_mask_phone_rrn_and_plate() -> None:
    """전화번호, 주민등록번호, 차량번호가 각각 정해진 토큰으로 마스킹되어야 한다."""
    raw_text = "신고자 연락처 010-1234-5678, 일반전화 02-345-6789, 주민번호 900101-1234567, 위반 차량 12가 3456 및 서울 345나6789"
    masked = mask_sensitive_data(raw_text)
    assert "010-1234-5678" not in masked
    assert "02-345-6789" not in masked
    assert "900101-1234567" not in masked
    assert "12가 3456" not in masked
    assert "345나6789" not in masked
    assert masked == "신고자 연락처 [개인정보], 일반전화 [개인정보], 주민번호 [개인정보], 위반 차량 [차량번호] 및 [차량번호]"


def test_mask_extra_note_and_addresses() -> None:
    """사용자 자유 텍스트(extra_note, 신고자 설명)와 주소(road_address, jibun_address, place_name)는 [마스킹:N자]로 변환된다."""
    payload = {
        "extra_note": "테스트 설명입니다",  # 9자
        "description": "갑자기 실선에서 끼어들었습니다",  # 16자
        "road_address": "서울특별시 중구 세종대로 110",  # 17자
        "jibun_address": "서울특별시 중구 태평로1가 31",  # 17자
        "place_name": "서울특별시청",  # 6자
    }
    masked = mask_sensitive_data(payload)
    assert masked["extra_note"] == "[마스킹:9자]"
    assert masked["description"] == "[마스킹:16자]"
    assert masked["road_address"] == "[마스킹:17자]"
    assert masked["jibun_address"] == "[마스킹:17자]"
    assert masked["place_name"] == "[마스킹:6자]"


def test_mask_video_path_and_base64_images() -> None:
    """영상 경로, 이미지 바이너리, base64 이미지는 [이미지 생략]으로 마스킹된다."""
    b64_uri = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wCEAAkGBxISEhUSEhIVFhUVFRUV"
    raw_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
    video_path = "D:/safedrive-ai/data/tmp/sessions/abc/input_video.mp4"
    frame_path = "/tmp/sessions/abc/frame_001.jpg"

    assert mask_sensitive_data(b64_uri) == "[이미지 생략]"
    assert mask_sensitive_data(raw_bytes) == "[이미지 생략]"
    assert mask_sensitive_data(video_path) == "[이미지 생략]"
    assert mask_sensitive_data(frame_path) == "[이미지 생략]"
    assert mask_sensitive_data({"video_path": video_path, "frame_bytes": raw_bytes}) == {
        "video_path": "[이미지 생략]",
        "frame_bytes": "[이미지 생략]",
    }


def test_preserve_dates_times_legal_citations_and_violation_types() -> None:
    """날짜, 시각, 법령 조문 번호, 위반 유형명, 증거 파일 인용명은 가려지면 안 된다."""
    safe_payload = {
        "occurred_at": "2026-11-09T14:30:00",
        "date_kr": "2026년 11월 09일 14시 30분경",
        "time_range": "00:03.4 ~ 00:05.8",
        "citation": "도로교통법 제14조 제5항, 도로교통법 제13조 제3항, 도로교통법 시행규칙 별표 6",
        "violation_type": "lane_change",
        "violation_display": "진로변경 위반, 중앙선 침범, 방향지시등 불이행",
        "evidence_refs": ["증거 1.jpg (00:03.4)", "증거2.jpg (00:04.5)"],
    }
    masked = mask_sensitive_data(safe_payload)
    assert masked == safe_payload


def test_mask_nested_dict_and_list() -> None:
    """중첩된 dict와 list 내부의 민감 정보도 모두 가려지고 user_id는 제거되어야 한다."""
    nested = {
        "analysis_id": "a-100",
        "user_id": "user-uuid-secret",
        "intake": {
            "occurred_at": "2026-11-09T09:15:00",
            "plate_number": "12가 3456",
            "extra_note": "깜빡이 없이 차선 변경 010-1234-5678",
            "location": {
                "road_address": "서울특별시 중구 세종대로 110",
                "jibun_address": "서울특별시 중구 태평로1가 31",
                "place_name": "시청역 교차로",
            },
        },
        "candidate_frames": [
            {"time_sec": 3.4, "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA=="},
            {"time_sec": 4.0, "path": "/tmp/sessions/a-100/cand_2.jpg"},
        ],
        "messages": [
            "2026년 11월 09일 도로교통법 제14조 제5항 진로변경 위반: 12가 3456 차량 및 연락처 010-9999-8888",
        ],
    }
    masked = mask_sensitive_data(nested)

    assert masked["analysis_id"] == "a-100"
    assert masked["user_id"] is None
    assert masked["intake"]["occurred_at"] == "2026-11-09T09:15:00"
    assert masked["intake"]["plate_number"] == "[차량번호]"
    assert masked["intake"]["extra_note"] == "[마스킹:26자]"
    assert masked["intake"]["location"]["road_address"] == "[마스킹:17자]"
    assert masked["intake"]["location"]["jibun_address"] == "[마스킹:17자]"
    assert masked["intake"]["location"]["place_name"] == "[마스킹:7자]"
    assert masked["candidate_frames"][0]["url"] == "[이미지 생략]"
    assert masked["candidate_frames"][1]["path"] == "[이미지 생략]"
    assert (
        masked["messages"][0]
        == "2026년 11월 09일 도로교통법 제14조 제5항 진로변경 위반: [차량번호] 차량 및 연락처 [개인정보]"
    )


class _BrokenMapping(Mapping[str, Any]):
    def __getitem__(self, key: str) -> Any:
        raise RuntimeError("boom during item access")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("boom during iteration")

    def __len__(self) -> int:
        return 1


def test_mask_exception_returns_failure_placeholder() -> None:
    """마스킹 도중 예외가 발생하면 원문을 절대 반환하지 않고 '[마스킹 실패]'를 반환해야 한다."""
    broken = _BrokenMapping()
    result = mask_sensitive_data(broken)
    assert result == "[마스킹 실패]"


def test_trace_id_determinism_across_phases(monkeypatch: pytest.MonkeyPatch) -> None:
    """같은 analysis_id는 항상 같은 trace_id를, 다른 analysis_id는 다른 trace_id를 생성해야 한다."""
    id1_a = get_trace_id_for_analysis("analysis-001")
    id1_b = get_trace_id_for_analysis("analysis-001")
    id2 = get_trace_id_for_analysis("analysis-002")

    assert id1_a == id1_b
    assert id1_a != id2
    assert len(id1_a) == 32

    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")

    fake_client = MagicMock()
    monkeypatch.setattr(observability, "Langfuse", MagicMock(return_value=fake_client))
    observability.Langfuse.create_trace_id.side_effect = lambda seed: f"{seed:0<32}"[:32]

    captured_contexts: list[dict[str, str] | None] = []

    def _fake_cb(*, public_key: str | None = None, trace_context: dict[str, str] | None = None) -> MagicMock:
        captured_contexts.append(trace_context)
        return MagicMock()

    monkeypatch.setattr(observability, "CallbackHandler", _fake_cb)

    # Phase 1, Phase 2, Regenerate, Finalize 4회 호출 시뮬레이션
    for _ in range(4):
        build_langgraph_config("analysis-001")

    assert len(captured_contexts) == 4
    assert all(ctx == captured_contexts[0] for ctx in captured_contexts)


def test_disabled_langfuse_noop_all_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """LANGFUSE_ENABLED=False일 때 모든 추적/요약/임베딩 헬퍼가 no-op으로 동작해야 한다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", False)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")

    assert get_langfuse_client() is None
    assert build_langgraph_config("analysis-disabled") == {"configurable": {"thread_id": "analysis-disabled"}}

    with trace_embedding(name="embed_query", model="gemini-embedding-2", input_data={"query": "신호위반"}) as emb:
        emb.record_success(output={"dimensions": 768}, usage={"input": 12})

    record_report_trace_summary(analysis_id="analysis-disabled", report_id="report-001")
    flush_langfuse()


def test_transmission_exception_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Langfuse start_observation/update/end/summary가 예외를 던져도 서비스 흐름으로 전파되지 않아야 한다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")

    broken_obs = MagicMock()
    broken_obs.update.side_effect = RuntimeError("network timeout during update")
    broken_obs.end.side_effect = RuntimeError("network timeout during end")

    fake_client = MagicMock()
    fake_client.start_observation.return_value = broken_obs
    monkeypatch.setattr(observability, "Langfuse", MagicMock(return_value=fake_client))

    with trace_generation(name="gen_fail", model="gemini-3.5-flash-lite", input_data={"q": "x"}) as gen:
        gen.record_success(output={"ok": True}, usage={"input": 100, "output": 50})

    fake_client.start_observation.side_effect = RuntimeError("langfuse down")
    record_report_trace_summary(analysis_id="analysis-err", report_id="report-err")


def test_calculate_cost_details_pure() -> None:
    """비용 계산 순수 함수가 model_prices.json, 0 토큰, 큰 토큰, 임베딩, null 단가를 정확히 처리해야 한다."""
    default_prices = load_model_prices()
    assert "gemini-3.8-flash" in default_prices
    assert "gemini-3.5-flash-lite" in default_prices
    assert "gemini-embedding-2" in default_prices

    # (a) gemini-3.5-flash-lite: 입력 16,517 / 출력 250 -> 0.0049551 + 0.000625 = 0.0055801
    lite_cost = calculate_cost_details(
        "gemini-3.5-flash-lite",
        {"input": 16_517, "output": 250},
        prices=default_prices,
    )
    assert lite_cost is not None
    assert lite_cost["total"] == pytest.approx(0.00558, abs=1e-5)

    # (b) gemini-3.8-flash: 입력 1,000,000 / 출력 1,000,000 -> 0.75 + 3.75 = 4.50
    flash38_cost = calculate_cost_details(
        "gemini-3.8-flash",
        {"input": 1_000_000, "output": 1_000_000},
        prices=default_prices,
    )
    assert flash38_cost == {"input": 0.75, "output": 3.75, "total": 4.5}

    # (c) 임베딩 usage 없음 -> None
    assert calculate_cost_details("gemini-embedding-2", None, prices=default_prices) is None

    # 0 토큰 및 null 단가 테이블 동작 확인
    null_prices = {"gemini-3.8-flash": {"input_per_1m_usd": None, "output_per_1m_usd": None}}
    assert calculate_cost_details("gemini-3.8-flash", {"input": 1000, "output": 200}, prices=null_prices) is None

    sample_prices = {
        "gemini-3.5-flash-lite": {"input_per_1m_usd": 0.10, "output_per_1m_usd": 0.40},
        "gemini-embedding-2": {"input_per_1m_usd": 0.05, "output_per_1m_usd": None},
    }
    assert calculate_cost_details("gemini-3.5-flash-lite", {"input": 0, "output": 0}, prices=sample_prices) == {
        "input": 0.0,
        "output": 0.0,
        "total": 0.0,
    }
    assert calculate_cost_details(
        "models/gemini-embedding-2",
        {"input": 100_000, "output": 0},
        prices=sample_prices,
    ) == {
        "input": 0.005,
        "output": 0.0,
        "total": 0.005,
    }
    assert calculate_cost_details("unknown-model", {"input": 100, "output": 10}, prices=sample_prices) is None


def test_report_trace_summary_records_report_id_and_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    """신고서 확정 시 누적 토큰·호출 수와 report_id가 동일 trace_id span metadata로 기록되어야 한다."""
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")

    trace_id = "f" * 32
    obs_list: list[MagicMock] = []

    def _start_obs(**kwargs: Any) -> MagicMock:
        m = MagicMock()
        m.trace_id = trace_id
        m.kwargs = kwargs
        obs_list.append(m)
        return m

    fake_client = MagicMock()
    fake_client.start_observation.side_effect = _start_obs
    mock_cls = MagicMock(return_value=fake_client)
    mock_cls.create_trace_id.return_value = trace_id
    monkeypatch.setattr(observability, "Langfuse", mock_cls)

    with trace_generation(name="analyze_video", model="gemini-3.8-flash", input_data={}) as g1:
        g1.record_success(output={}, usage={"input": 1000, "output": 200, "total": 1200})

    with trace_generation(name="call_draft_model", model="gemini-3.5-flash-lite", input_data={}) as g2:
        g2.record_success(output={}, usage={"input": 500, "output": 100, "total": 600})

    record_report_trace_summary(analysis_id="analysis-sum-1", report_id="report-xyz-9")

    summary_call = obs_list[-1].kwargs
    assert summary_call["name"] == "report_finalized"
    assert summary_call["trace_context"] == {"trace_id": trace_id}
    assert summary_call["metadata"]["report_id"] == "report-xyz-9"
    assert summary_call["metadata"]["total_input_tokens"] == 1500
    assert summary_call["metadata"]["total_output_tokens"] == 300
    assert summary_call["metadata"]["total_tokens"] == 1800
    assert summary_call["metadata"]["total_calls"] == 2


def test_get_query_embedding_instrumentation_preserves_return_and_masks_query(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """임베딩 계측은 get_query_embedding 반환값을 바꾸지 않고, 기록 전 질의를 마스킹해야 한다."""
    from app.rag import retrieve

    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-dummy")
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", "sk-lf-test-dummy")
    monkeypatch.setattr(settings, "GEMINI_EMBED_MODEL", "gemini-embedding-2")
    monkeypatch.setattr(settings, "EMBED_DIM", 4)

    captured_inputs: list[Any] = []
    fake_obs = MagicMock()

    def _start_obs(**kwargs: Any) -> MagicMock:
        captured_inputs.append(kwargs.get("input"))
        return fake_obs

    fake_client = MagicMock()
    fake_client.start_observation.side_effect = _start_obs
    monkeypatch.setattr(observability, "Langfuse", MagicMock(return_value=fake_client))

    fake_genai_client = MagicMock()
    fake_emb = MagicMock()
    fake_emb.values = [0.1, 0.2, 0.3, 0.4]
    fake_res = MagicMock()
    fake_res.embeddings = [fake_emb]
    fake_res.usage_metadata = None
    fake_res.usage = None
    fake_genai_client.models.embed_content.return_value = fake_res

    vec, cache_hit = retrieve.get_query_embedding(
        "진로변경 위반 12가 3456 010-1234-5678",
        cache_dir=tmp_path,
        client=fake_genai_client,
    )

    assert vec == [0.1, 0.2, 0.3, 0.4]
    assert cache_hit is False
    assert len(captured_inputs) == 1
    assert "12가 3456" not in captured_inputs[0]["query"]
    assert "010-1234-5678" not in captured_inputs[0]["query"]
    assert "[차량번호]" in captured_inputs[0]["query"]
    assert "[개인정보]" in captured_inputs[0]["query"]


def test_workflow_stream_exhausted_without_generator_exit_on_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    """__interrupt__ 수신 시 조기 return으로 GeneratorExit가 발생하지 않고 스트림이 끝까지 소진되어야 한다."""
    from app.services import workflow

    generator_events: list[str] = []
    updated_statuses: list[str] = []

    class _FakeRepo:
        def update_analysis(self, analysis_id: str, payload: dict[str, Any]) -> None:
            if "status" in payload:
                updated_statuses.append(payload["status"])

    class _FakeGraph:
        def stream(self, *args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
            try:
                yield {"__interrupt__": ()}
                generator_events.append("exhausted")
            except GeneratorExit:
                generator_events.append("generator_exit")
                raise

        def get_state(self, config: Any) -> Any:
            snap = MagicMock()
            snap.values = {
                "ai_candidate": None,
                "ai_status": "unavailable",
                "video_model_used": None,
                "candidate_frames": [],
                "recommended_times": [],
                "report_mode": "single",
                "draft": {"title": "t", "body": "b"},
                "regenerate_count": 0,
            }
            return snap

    monkeypatch.setattr(workflow, "get_repository_instance", lambda: _FakeRepo())
    monkeypatch.setattr(workflow, "build_graph", lambda: _FakeGraph())
    monkeypatch.setattr(workflow.event_manager, "publish", lambda *args, **kwargs: None)

    workflow.run_graph_phase1("a-int-1", "u-1", "video.mp4", "center_line")
    workflow.run_graph_phase2("a-int-1", "u-1", {}, [1.0])

    assert generator_events == ["exhausted", "exhausted"]
    assert "awaiting_inputs" in updated_statuses
    assert "awaiting_review" in updated_statuses
