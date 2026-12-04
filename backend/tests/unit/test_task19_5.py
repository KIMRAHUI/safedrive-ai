import pytest
from unittest.mock import MagicMock
from fastapi import HTTPException

from app.api.analyses import resolve_report_mode
from app.graph.nodes import retrieve_law
from app.rag.retrieve import build_legal_context
from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    build_draft_title,
    build_template_draft,
    validate_draft,
)


def test_build_draft_title_multi_mode():
    # 1. multi 모드 제목 생성 확인
    t1 = build_draft_title({"road_address": "서울시 강남구 테헤란로 123"}, "other", report_mode="multi")
    assert t1 == "서울시 강남구 테헤란로 123 부근 교통법규 위반 의심 차량 신고"

    t2 = build_draft_title({}, "other", report_mode="multi")
    assert t2 == "교통법규 위반 의심 차량 신고"

    # single 모드 other 회귀 확인
    t_single = build_draft_title({"road_address": "서울시 강남구 테헤란로 123"}, "other", report_mode="single")
    assert t_single == "서울시 강남구 테헤란로 123 부근 교통법규 위반 차량 신고"


def test_validate_draft_multi_mode_inside_candidate_allowed():
    # multi 모드: candidates 안의 조문 인용은 정상 허용
    candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "paragraph_no": 3,
        }
    ]
    d_input = DraftInput(
        violation_type="other",
        report_mode="multi",
        location={"road_address": "테헤란로"},
        occurred_at="2026-10-22T10:00:00+09:00",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    llm_out = DraftLLMOutput(
        title="",
        body=(
            "2026년 10월 22일 10시경 서울시 강남구 테헤란로 부근 도로에서 있었던 상황입니다. "
            "신고자는 주변 교통 상황을 지켜보던 중 이상 주행을 목격하였습니다.\n\n"
            "첨부한 증거1.jpg 장면에서 위반 의심 차량이 차로를 침범하여 진행하는 것으로 보이는 장면이 확인됩니다.\n\n"
            "관련 조항은 도로교통법 제13조 제3항입니다. 차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 하며 "
            "이를 준수하지 않을 경우 안전한 도로 주행 질서를 해칠 우려가 있습니다.\n\n"
            "위반 의심 차량의 번호는 [차량번호 입력]입니다. 첨부한 증거 사진 1장을 확인하시어 위반 여부를 검토해 주시기를 정중히 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "우측 통행 규정입니다."},
    )

    issues = validate_draft(llm_out, d_input, candidates)
    assert issues == []
    assert llm_out.basis_chunk_ids == ["road_traffic_act:13:3:0"]
    assert "교통법규 위반 의심 차량 신고" in llm_out.title


def test_validate_draft_multi_mode_outside_candidate_rejected():
    # multi 모드: candidates 밖의 조문 인용은 거부
    candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
        }
    ]
    d_input = DraftInput(
        violation_type="other",
        report_mode="multi",
        location={"road_address": "테헤란로"},
        occurred_at="2026-10-22T10:00:00+09:00",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    llm_out = DraftLLMOutput(
        title="",
        body=(
            "2026년 10월 22일 상황입니다.\n\n"
            "증거1.jpg 장면입니다.\n\n"
            "관련 조항은 도로교통법 제99조 제1항입니다.\n\n"
            "확인 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:99:1:0"],
        basis_reasons={},
    )

    issues = validate_draft(llm_out, d_input, candidates)
    assert any("후보 밖" in iss for iss in issues)


def test_validate_draft_multi_mode_zero_citation_allowed():
    # multi 모드: 인용이 0건이어도 오류로 보지 않음
    d_input = DraftInput(
        violation_type="other",
        report_mode="multi",
        location={"road_address": "테헤란로"},
        occurred_at="2026-10-22T10:00:00+09:00",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    llm_out = DraftLLMOutput(
        title="",
        body=(
            "2026년 10월 22일 10시경 서울시 강남구 테헤란로 부근 도로에서 있었던 상황입니다. "
            "신고자는 주변 주행 상황을 확인하던 중 교통법규에 부합하지 않는 위험한 운행을 목격하였습니다.\n\n"
            "첨부한 증거1.jpg 장면에서 위반 의심 차량이 위험하게 차로를 변경하고 운행하는 것으로 보이는 장면이 확인됩니다.\n\n"
            "해당 도로는 모든 운전자가 안전하게 통행할 수 있도록 교통법규를 준수해야 하는 곳입니다. "
            "원활한 교통 흐름과 안전을 위해 제반 규정을 준수하며 안전하게 운행하여야 합니다.\n\n"
            "위반 의심 차량의 번호는 [차량번호 입력]입니다. 첨부한 증거 사진 1장을 확인하시어 위반 여부를 검토해 주시기를 정중히 요청드립니다."
        ),
        basis_chunk_ids=[],
        basis_reasons={},
    )

    issues = validate_draft(llm_out, d_input, candidates=[])
    assert issues == []


def test_validate_draft_single_mode_regression():
    # single 모드의 other 회귀 검증: 조문 인용 시 오류 발생
    d_input = DraftInput(
        violation_type="other",
        report_mode="single",
        location={"road_address": "테헤란로"},
        occurred_at="2026-10-22T10:00:00+09:00",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    llm_out = DraftLLMOutput(
        title="",
        body=(
            "2026년 10월 22일 상황입니다.\n\n"
            "증거1.jpg 장면입니다.\n\n"
            "관련 조항은 도로교통법 제13조 제3항입니다.\n\n"
            "확인 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={},
    )

    issues = validate_draft(llm_out, d_input, candidates=[])
    assert any("법령 근거를 가질 수 없습니다" in iss for iss in issues)
    assert any("법령 조항을 인용할 수 없습니다" in iss for iss in issues)


def test_build_legal_context_multi_empty_on_no_result(monkeypatch):
    # multi 모드: 검색 결과가 0건이어도 예외 없이 빈 묶음 반환
    from app.rag import retrieve

    monkeypatch.setattr(retrieve, "hybrid_search", lambda *args, **kwargs: [])
    bundle = build_legal_context("위반 상황 설명", report_mode="multi")

    assert bundle["basis"] == []
    assert bundle["penalties"] == []
    assert bundle["related"] == []
    assert bundle["chunk_ids"] == []
    assert bundle["total_chunks"] == 0


def test_build_template_draft_multi_mode():
    # multi 모드 폴백 템플릿: 조문 인용 없이 4문단 안전 생성
    d_input = DraftInput(
        violation_type="other",
        report_mode="multi",
        location={"road_address": "강남대로 100"},
        occurred_at="2026-10-22T14:30:00+09:00",
        extra_note="불법 주정차와 신호위반을 동시에 했습니다.",
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=2.0)],
    )

    tmpl = build_template_draft(d_input, candidates=[])
    assert "교통법규 위반 의심 차량 신고" in tmpl.title
    assert tmpl.basis_chunk_ids == []
    paras = tmpl.body.split("\n\n")
    assert len(paras) == 4
    assert "강남대로 100" in paras[0]
    assert "불법 주정차와 신호위반" in paras[0]
    assert "증거1.jpg" in paras[1]
    assert "안전하게 운행하여야 합니다" in paras[2]


def test_retrieve_law_node_empty_description_rejected():
    # retrieve_law 노드: report_mode == "multi"인데 설명이 없으면 ValueError
    state = {
        "violation_type": "other",
        "report_mode": "multi",
        "intake": {"extra_note": "   "},
    }
    with pytest.raises(ValueError, match="설명.*필수"):
        retrieve_law(state)


def test_resolve_report_mode_consistency():
    # 직렬화 함수 통일성 검증
    assert resolve_report_mode({"report_mode": "multi"}) == "multi"
    assert resolve_report_mode({"report_mode": "single"}) == "single"
    assert resolve_report_mode({}) == "single"
    assert resolve_report_mode(None, {"final": {"report_mode": "multi"}}) == "multi"
    assert resolve_report_mode(None, {"draft": {"report_mode": "multi"}}) == "multi"
    assert resolve_report_mode(None, None) == "single"
