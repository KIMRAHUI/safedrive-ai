import json
from unittest.mock import MagicMock, patch

import pytest

from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    ObservationInfo,
    build_candidates,
    build_template_draft,
    format_citation,
    format_extra_note_for_prompt,
    generate_draft,
    select_observation,
    validate_draft,
)


# ---------------------------------------------------------------------------
# 1. format_citation Unit Tests
# ---------------------------------------------------------------------------

def test_format_citation_basic_and_branch_articles():
    # Basic article
    c1 = {"chunk_id": "road_traffic_act:14:5:0", "law_id": "road_traffic_act", "article_no": "14", "paragraph_no": 5}
    assert format_citation(c1) == "도로교통법 제14조 제5항"

    # Branch article (가지번호)
    c2 = {"chunk_id": "road_traffic_act:46의3:0:2", "law_id": "road_traffic_act", "article_no": "46의3", "paragraph_no": 0, "item_no": "2"}
    assert format_citation(c2) == "도로교통법 제46조의3 제2호"

    # Article with item (호)
    c3 = {"chunk_id": "road_traffic_act:2:0:1", "law_id": "road_traffic_act", "article_no": "2", "paragraph_no": None, "item_no": "1"}
    assert format_citation(c3) == "도로교통법 제2조 제1호"

    # Enforcement rule
    c4 = {"chunk_id": "enforcement_rule:16:2:0", "law_id": "enforcement_rule", "article_no": "16", "paragraph_no": 2}
    assert format_citation(c4) == "도로교통법 시행규칙 제16조 제2항"

    # Annex 8 (별표8)
    c5 = {"chunk_id": "enforcement_decree:annex8:5", "law_id": "enforcement_decree", "article_no": "별표8"}
    assert format_citation(c5) == "도로교통법 시행령 별표 8"

    # String chunk_id fallback
    assert format_citation("road_traffic_act:13:3:0") == "도로교통법 제13조 제3항"


# ---------------------------------------------------------------------------
# 2. select_observation ±1s Boundary Tests
# ---------------------------------------------------------------------------

def test_select_observation_boundary_and_confidence():
    analysis = {
        "detections": [
            {
                "violation_type": "center_line",
                "start_time": "00:09.0",
                "end_time": "00:10.8",
                "confidence": 0.95,
                "lane_marking": "yellow_center",
                "rationale": "중앙선 침범 행위가 확인됨",
            }
        ]
    }

    # Range: 9.0 - 1.0 = 8.0s ~ 10.8 + 1.0 = 11.8s

    # Exactly at boundary: 8.0s
    obs_8_0 = select_observation(analysis, [EvidenceScene(file_name="1.jpg", time_sec=8.0)])
    assert obs_8_0 is not None
    assert obs_8_0["start_time"] == "00:09.0"

    # Exactly at boundary: 11.8s
    obs_11_8 = select_observation(analysis, [EvidenceScene(file_name="1.jpg", time_sec=11.8)])
    assert obs_11_8 is not None

    # Just outside lower boundary: 7.9s -> None
    obs_7_9 = select_observation(analysis, [EvidenceScene(file_name="1.jpg", time_sec=7.9)])
    assert obs_7_9 is None

    # Just outside upper boundary: 11.9s -> None
    obs_11_9 = select_observation(analysis, [EvidenceScene(file_name="1.jpg", time_sec=11.9)])
    assert obs_11_9 is None

    # Low confidence (< 0.5) -> None
    low_conf_analysis = {
        "detections": [
            {
                "violation_type": "center_line",
                "start_time": "00:09.0",
                "end_time": "00:10.8",
                "confidence": 0.45,
                "lane_marking": "yellow_center",
                "rationale": "불확실한 중앙선 침범",
            }
        ]
    }
    assert select_observation(low_conf_analysis, [EvidenceScene(file_name="1.jpg", time_sec=9.5)]) is None


# ---------------------------------------------------------------------------
# 3. build_candidates Filtering and Required Basis Tests
# ---------------------------------------------------------------------------

def test_build_candidates_filters_penalties_and_annex8():
    bundle = {
        "basis": [
            {"chunk_id": "road_traffic_act:14:5:0", "article_no": "14", "paragraph_no": 5, "title": "차로의 설치 등", "content": "차로변경 금지"}
        ],
        "penalties": [
            {"chunk_id": "road_traffic_act:156:0:1", "article_no": "156", "title": "벌칙", "content": "벌칙 조항"}
        ],
        "related": [
            {"chunk_id": "road_traffic_act:19:3:0", "article_no": "19", "paragraph_no": 3, "title": "안전거리 확보 등", "content": "진로변경 방해 금지"},
            {"chunk_id": "road_traffic_act:160:3:0", "article_no": "160", "title": "과태료", "content": "과태료 조항"},
            {"chunk_id": "enforcement_decree:annex8:45", "article_no": "별표8", "title": "별표8", "content": "범칙금 기준"},
            {"chunk_id": "enforcement_rule:16:2:0", "article_no": "16", "paragraph_no": 2, "title": "차로에 따른 통행차의 기준", "content": "차로 통행 기준"},
        ],
    }

    candidates = build_candidates(bundle, violation_type="lane_change")

    cids = [c["chunk_id"] for c in candidates]
    # Required statutory basis must be present and marked required
    assert "road_traffic_act:14:5:0" in cids
    req_cand = next(c for c in candidates if c["chunk_id"] == "road_traffic_act:14:5:0")
    assert req_cand["is_required"] is True

    # Related non-penalties must be present
    assert "road_traffic_act:19:3:0" in cids
    assert "enforcement_rule:16:2:0" in cids

    # Penalties and Annex 8 must be excluded
    assert "road_traffic_act:156:0:1" not in cids
    assert "road_traffic_act:160:3:0" not in cids
    assert "enforcement_decree:annex8:45" not in cids


# ---------------------------------------------------------------------------
# 4. validate_draft Rule Failure and Success Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_draft_input():
    return DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-11T08:15:00+09:00",
            "location": {
                "road_address": "서울특별시 성북구 북악산로 5",
                "jibun_address": None,
                "place_name": "북악터널",
            },
            "plate_number": "12가3456",
            "extra_note": "터널 실선 구간에서 방향지시등 없이 차선을 변경했습니다.",
        },
        evidence=[
            {"file_name": "증거1.jpg", "time_sec": 0.5, "source": "user"},
            {"file_name": "증거2.jpg", "time_sec": 1.5, "source": "user"},
        ],
    )


@pytest.fixture
def sample_candidates():
    return [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "article_no": "14",
            "paragraph_no": 5,
            "title": "차로의 설치 등",
            "content": "백색 실선 차로변경 금지",
            "is_required": True,
        },
        {
            "chunk_id": "road_traffic_act:19:3:0",
            "citation": "도로교통법 제19조 제3항",
            "article_no": "19",
            "paragraph_no": 3,
            "title": "안전거리 확보 등",
            "content": "진로변경 방해 금지",
            "is_required": False,
        },
    ]


def test_validate_draft_success_case(sample_draft_input, sample_candidates):
    valid_body = (
        "발생 일시 및 장소: 2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널)에서 교통법규 위반 의심 차량(12가3456)을 목격하여 제보합니다. 당시 터널 실선 구간에서 방향지시등 없이 차선을 변경했습니다. 주변 통행 차량의 안전을 심각하게 위협할 수 있는 행위였습니다.\n\n"
        "증거 장면 관찰: 첨부된 증거1.jpg 및 증거2.jpg 장면을 확인한 결과, 백색 실선 구간에서 옆 차로로 차로를 변경하는 것으로 보이는 장면이 있습니다. 인근 통행 차량과의 안전거리가 충분히 확보되지 않은 상황으로 보입니다.\n\n"
        "관련 법령 조항 안내: 본 사안과 관련된 조항은 도로교통법 제14조 제5항입니다. 해당 규정은 안전표지로 차로변경이 금지된 도로 구간에서 진로를 변경해서는 아니 됨을 명시하고 있으며 안전한 주행 질서를 확보하기 위한 필수적인 통행 기준입니다.\n\n"
        "확인 요청: 상기 기재한 일시 및 장소, 첨부된 증거 사진을 면밀히 검토해 주시기 바라며 관할 기관에서 객관적인 사실관계를 확인하여 주시기를 정중하게 요청드립니다."
    )
    output = DraftLLMOutput(
        title="북악산로 5 부근 진로변경 제한 위반 의심 신고",
        body=valid_body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "백색 실선 진로변경 금지 규정입니다."},
    )
    issues = validate_draft(output, sample_draft_input, sample_candidates)
    assert issues == []


def test_validate_draft_rule1_failure_missing_required_basis(sample_draft_input, sample_candidates):
    output = DraftLLMOutput(
        title="진로변경 위반 의심 신고",
        body="본문 " * 100,
        basis_chunk_ids=["road_traffic_act:19:3:0"],  # Missing road_traffic_act:14:5:0
        basis_reasons={"road_traffic_act:19:3:0": "이유"},
    )
    issues = validate_draft(output, sample_draft_input, sample_candidates)
    assert any("필수 근거 조문" in i for i in issues)


def test_validate_draft_rule2_failure_unselected_citation(sample_draft_input, sample_candidates):
    body = (
        "2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널)에서 차량 12가3456 목격.\n"
        + "본문 서술 중 갑자기 제13조 제3항 규정이 등장합니다. " * 15
    )
    output = DraftLLMOutput(
        title="진로변경 위반 신고",
        body=body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues = validate_draft(output, sample_draft_input, sample_candidates)
    assert any("선택되지 않은 조항" in i for i in issues)


def test_validate_draft_rule3_failure_missing_plate_or_hallucinated_plate(sample_draft_input, sample_candidates):
    # Case without plate input: missing '[차량번호 입력]'
    no_plate_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-11T08:15:00+09:00",
            "location": {"road_address": "서울특별시 성북구 북악산로 5", "place_name": "북악터널"},
            "plate_number": None,
        }
    )
    body_no_placeholder = "2026년 10월 11일 북악산로 5 부근에서 발생. " * 30
    output1 = DraftLLMOutput(
        title="신고 제목",
        body=body_no_placeholder,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues1 = validate_draft(output1, no_plate_input, sample_candidates)
    assert any("[차량번호 입력]" in i for i in issues1)

    # Hallucinated plate when no plate was given
    body_hallucinated = "2026년 10월 11일 북악산로 5 부근 [차량번호 입력] 차량과 99하9999 차량이 보입니다. " * 20
    output2 = DraftLLMOutput(
        title="신고 제목",
        body=body_hallucinated,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues2 = validate_draft(output2, no_plate_input, sample_candidates)
    assert any("임의의 차량번호" in i for i in issues2)


def test_validate_draft_rule4_failure_forbidden_expressions(sample_draft_input, sample_candidates):
    body = (
        "2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널) 12가3456 차량이 위반하였습니다. "
        "범칙금 30,000원 및 벌점이 부과되어 처벌받아야 마땅합니다. " * 10
    )
    output = DraftLLMOutput(
        title="진로변경 과태료 부과 요청",
        body=body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues = validate_draft(output, sample_draft_input, sample_candidates)
    assert any("금지된 단정·처분 표현" in i for i in issues)
    assert any("금지된 금액 표현" in i for i in issues)


def test_validate_draft_rule5_failure_length_limits(sample_draft_input, sample_candidates):
    # Too short (< 200 chars)
    output_short = DraftLLMOutput(
        title="제목",
        body="2026년 10월 11일 북악산로 5 부근 12가3456 짧은 본문",
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues_short = validate_draft(output_short, sample_draft_input, sample_candidates)
    assert any("너무 짧습니다" in i for i in issues_short)

    # Too long (> 900 chars)
    output_long = DraftLLMOutput(
        title="제목",
        body="본문이 너무 길어서 900자를 초과하는 비정상적인 초안 본문 테스트입니다.\n\n" * 25,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues_long = validate_draft(output_long, sample_draft_input, sample_candidates)
    assert any("너무 깁니다" in i for i in issues_long)

    # Title is overwritten by code and kept <= 60 chars
    output_long_title = DraftLLMOutput(
        title="제목이 너무 길어서 60자를 초과하는 비정상적인 제목 테스트입니다 " * 3,
        body="본문 " * 100,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "이유"},
    )
    issues_title = validate_draft(output_long_title, sample_draft_input, sample_candidates)
    assert len(output_long_title.title) <= 60
    assert not any("제목 길이" in i for i in issues_title)


# ---------------------------------------------------------------------------
# 5. build_template_draft Test
# ---------------------------------------------------------------------------

def test_build_template_draft_passes_validation(sample_draft_input, sample_candidates):
    template_out = build_template_draft(sample_draft_input, sample_candidates)
    issues = validate_draft(template_out, sample_draft_input, sample_candidates)
    assert issues == []
    assert 200 <= len(template_out.body) <= 900
    assert len(template_out.title) <= 60


# ---------------------------------------------------------------------------
# 6. Retry Flow & Fallback Tests with Mock Client
# ---------------------------------------------------------------------------

def test_generate_draft_retry_then_success(sample_draft_input, sample_candidates):
    mock_client = MagicMock()

    # Attempt 1 returns body that is too short
    resp_fail = MagicMock()
    resp_fail.text = json.dumps({
        "title": "초안 제목",
        "body": "너무 짧은 본문",
        "basis_chunk_ids": ["road_traffic_act:14:5:0"],
        "basis_reasons": {"road_traffic_act:14:5:0": "이유"},
    })

    # Attempt 2 returns valid body
    template_out = build_template_draft(sample_draft_input, sample_candidates)
    resp_success = MagicMock()
    resp_success.text = json.dumps({
        "title": template_out.title,
        "body": template_out.body,
        "basis_chunk_ids": template_out.basis_chunk_ids,
        "basis_reasons": template_out.basis_reasons,
    })

    mock_client.models.generate_content.side_effect = [resp_fail, resp_success]

    with patch("app.services.draft.build_legal_context", return_value={"basis": sample_candidates, "penalties": [], "related": []}):
        report = generate_draft(sample_draft_input, client=mock_client)

    assert report.citation_check.passed is True
    assert report.citation_check.attempts == 2
    assert report.citation_check.fallback_used is False
    assert mock_client.models.generate_content.call_count == 2


def test_generate_draft_retry_both_fail_uses_fallback(sample_draft_input, sample_candidates):
    mock_client = MagicMock()

    resp_fail = MagicMock()
    resp_fail.text = json.dumps({
        "title": "초안 제목",
        "body": "너무 짧은 본문",
        "basis_chunk_ids": ["road_traffic_act:14:5:0"],
        "basis_reasons": {"road_traffic_act:14:5:0": "이유"},
    })

    mock_client.models.generate_content.side_effect = [resp_fail, resp_fail]

    with patch("app.services.draft.build_legal_context", return_value={"basis": sample_candidates, "penalties": [], "related": []}):
        report = generate_draft(sample_draft_input, client=mock_client)

    assert report.citation_check.passed is False
    assert report.citation_check.attempts == 2
    assert report.citation_check.fallback_used is True
    assert mock_client.models.generate_content.call_count == 2


def test_generate_draft_429_immediately_falls_back(sample_draft_input, sample_candidates):
    mock_client = MagicMock()
    err_429 = Exception("429 RESOURCE_EXHAUSTED Quota exceeded")
    mock_client.models.generate_content.side_effect = err_429

    with patch("app.services.draft.build_legal_context", return_value={"basis": sample_candidates, "penalties": [], "related": []}):
        report = generate_draft(sample_draft_input, client=mock_client)

    assert report.citation_check.passed is False
    assert report.citation_check.attempts == 1
    assert report.citation_check.fallback_used is True
    assert mock_client.models.generate_content.call_count == 1


# ---------------------------------------------------------------------------
# 7. Enhanced Validation Rules Tests (T08 보완)
# ---------------------------------------------------------------------------

def test_validate_draft_paragraphs_rule(sample_draft_input, sample_candidates):
    # Base 4 paragraphs
    p1 = "발생 일시 및 장소: 2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널)에서 교통법규 위반 의심 차량(12가3456)을 목격하여 제보합니다. 도로 통행 기준을 준수해야 하는 실선 구간이었습니다."
    p2 = "증거 장면 관찰: 첨부된 영상 00:00.5 및 00:01.5 부근을 확인한 결과, 백색 실선 구간에서 무리하게 옆 차로로 차로를 변경하는 장면이 확인되었습니다. 인근 통행 차량과의 안전거리가 충분히 확보되지 않은 상황으로 판단됩니다."
    p3 = "관련 법령 조항 안내: 본 사안과 관련된 조항은 도로교통법 제14조 제5항입니다. 해당 규정은 안전표지로 차로변경이 금지된 도로 구간에서 진로를 변경해서는 아니 됨을 명시하고 있으며 안전한 주행 질서를 확보하기 위한 필수적인 통행 기준입니다."
    p4 = "확인 요청: 상기 기재한 일시 및 장소, 첨부된 증거 사진을 면밀히 검토해 주시기 바라며 관할 기관에서 객관적인 사실관계를 확인하여 주시기를 정중하게 요청드립니다."

    # 3 paragraphs -> Fail
    body_3 = f"{p1}\n\n{p2}\n\n{p3} {p4}"
    out_3 = DraftLLMOutput(title="제목", body=body_3, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
    issues_3 = validate_draft(out_3, sample_draft_input, sample_candidates)
    assert any("문단 수가 4개가 아닙니다" in i for i in issues_3)

    # 5 paragraphs -> Fail
    body_5 = f"{p1}\n\n{p2}\n\n{p3}\n\n{p4}\n\n추가 문단입니다."
    out_5 = DraftLLMOutput(title="제목", body=body_5, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
    issues_5 = validate_draft(out_5, sample_draft_input, sample_candidates)
    assert any("문단 수가 4개가 아닙니다" in i for i in issues_5)

    # Exactly 4 paragraphs -> Pass paragraph check
    body_4 = f"{p1}\n\n{p2}\n\n{p3}\n\n{p4}"
    out_4 = DraftLLMOutput(title="제목", body=body_4, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
    issues_4 = validate_draft(out_4, sample_draft_input, sample_candidates)
    assert not any("문단 수" in i for i in issues_4)


def test_validate_draft_new_forbidden_expressions(sample_draft_input, sample_candidates):
    p1 = "2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널) 12가3456 차량 목격."
    p2 = "증거 영상 00:00.5 부근 확인."
    p3 = "도로교통법 제14조 제5항 관련 규정입니다."
    p4 = "확인을 요청드립니다. 사실 조사를 부탁드립니다."

    for term in ["침범하였습니다", "침범했습니다", "명백"]:
        body = f"{p1} 해당 행위는 {term}.\n\n{p2}\n\n{p3}\n\n{p4}"
        out = DraftLLMOutput(title="제목", body=body, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
        issues = validate_draft(out, sample_draft_input, sample_candidates)
        assert any(f"금지된 단정·처분 표현('{term}')" in i for i in issues)


def test_validate_draft_colloquial_endings(sample_draft_input, sample_candidates):
    p1 = "2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널) 12가3456 차량 목격."
    p2 = "증거 영상 00:00.5 부근 확인."
    p3 = "도로교통법 제14조 제5항 관련 규정입니다."
    p4 = "확인을 요청드립니다. 사실 조사를 부탁드립니다."

    for ending in ["했어요", "이었어요", "였어요"]:
        body = f"{p1} 당시 상황이 이상{ending}.\n\n{p2}\n\n{p3}\n\n{p4}"
        out = DraftLLMOutput(title="제목", body=body, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
        issues = validate_draft(out, sample_draft_input, sample_candidates)
        assert any(f"금지된 구어 어미('{ending}')" in i for i in issues)


def test_validate_draft_verbatim_chunk_copy(sample_draft_input, sample_candidates):
    long_cand = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "content": "[도로교통법 제14조(차로의 설치 등) 제5항] 차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 된다. 다만 도로의 파손 등으로 장애물이 있는 경우에는 그러하지 아니하다.",
            "is_required": True,
        }
    ]
    p1 = "2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널) 12가3456 차량 목격."
    p2 = "증거 영상 00:00.5 부근 확인."
    # Copy 55 continuous characters with extra spacing
    copied_part = "차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 된다."
    p3 = f"도로교통법 제14조 제5항 관련하여 {copied_part} 조항을 참고하였습니다."
    p4 = "확인을 요청드립니다. 사실 조사를 부탁드립니다."

    body = f"{p1}\n\n{p2}\n\n{p3}\n\n{p4}"
    out = DraftLLMOutput(title="제목", body=body, basis_chunk_ids=["road_traffic_act:14:5:0"], basis_reasons={})
    issues = validate_draft(out, sample_draft_input, long_cand)
    assert any("50자 이상 본문에 그대로 복사되었습니다" in i for i in issues)


def test_validate_draft_previous_d001_fixture_fails_rules():
    d001_intake = {
        "violation_type": "center_line",
        "occurred_at": "2026-10-10T17:42:00+09:00",
        "location": {
            "road_address": "경기도 수원시 팔달구 효원로 299",
            "jibun_address": None,
            "place_name": None,
        },
        "plate_number": None,
        "extra_note": "중앙선을 넘어 좌회전했어요",
    }
    d001_input = DraftInput(intake=d001_intake)
    d001_candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "paragraph_no": 3,
            "title": "차마의 통행",
            "content": "[도로교통법 제13조(차마의 통행) 제3항] 차마의 운전자는 도로(보도와 차도가 구분된 도로에서는 차도를 말한다)의 중앙(중앙선이 설치되어 있는 경우에는 그 중앙선을 말한다. 이하 같다) 우측 부분을 통행하여야 한다.",
            "is_required": True,
        }
    ]
    prev_d001_body = (
        "안녕하십니까. 2026년 10월 10일 17시 42분경 경기도 수원시 팔달구 효원로 299 부근에서 발생한 교통법규 위반 의심 상황에 대해 신고합니다. "
        "당시 [차량번호 입력] 차량이 중앙선을 넘어 유턴(또는 좌회전)했어요 상황이 확인되었습니다. "
        "첨부한 증거 자료의 00:09.0부터 00:10.8 구간을 살펴보면, 전방 1차로를 주행하던 픽업트럭 차량이 시선유도봉이 끝나는 지점에서 황색 복선 중앙선을 넘어 좌회전합니다. "
        "해당 구간은 좌회전이나 유턴이 허용되지 않는 중앙선 실선 구간임에도 불구하고 반대편 차로를 가로질러 진입하여 중앙선을 침범하였습니다. "
        "이와 관련하여 [도로교통법 제13조(차마의 통행) 제3항] 차마의 운전자는 도로(보도와 차도가 구분된 도로에서는 차도를 말한다)의 중앙(중앙선이 설치되어 있는 경우에는 그 중앙선을 말한다. 이하 같다) 우측 부분을 통행하여야 한다 조항이 적용될 수 있는 것으로 보입니다. "
        "위반 여부에 대한 정확한 확인과 조치를 요청드리며, 현장 상황이 담긴 증거 사진을 함께 첨부하오니 참고하여 주시기 바랍니다."
    )
    prev_output = DraftLLMOutput(
        title="경기도 수원시 팔달구 효원로 299 부근 중앙선 침범 의심 신고",
        body=prev_d001_body,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 통행 규정 위반"},
    )
    issues = validate_draft(prev_output, d001_input, d001_candidates)

    # Check key rule failures
    assert any("문단 수가 4개가 아닙니다" in i for i in issues)
    assert any("했어요" in i for i in issues)
    assert any("침범하였습니다" in i for i in issues)
    assert any("50자 이상" in i for i in issues)


def test_validate_draft_previous_d002_fixture_fails_judgment_expressions():
    prev_d002_template_body = (
        "발생 일시 및 장소: 2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근(북악터널)에서 교통법규 위반이 의심되는 차량(12가3456)을 목격하여 제보합니다. 당시 현장 상황으로는 터널 안 실선 구간인 정황이 있었습니다. 공공 도로의 안전을 저해하는 주행 행위에 대해 객관적인 사실 확인을 요청드립니다.\n\n"
        "증거 장면 관찰: 첨부된 블랙박스 녹화 영상을 확인한 결과, 영상 00:00.5, 00:01.5, 00:02.5 부근에서 진로변경 제한선(백색 실선) 구간에서의 차로변경으로 보이는 주행 장면이 확인되었습니다. 주변 통행 차량들의 원활한 흐름을 방해하고 교통사고 위험을 유발할 수 있는 주행 행위로 판단되어 관련 사실의 면밀한 조사가 필요합니다.\n\n"
        "관련 법령 조항 안내: 본 사안과 직접적으로 관련된 도로교통 법령 규정은 도로교통법 제14조 제5항입니다. 해당 법조문은 도로 내 차량의 안전하고 질서 있는 소통을 도모하고 예측하기 어려운 교통사고 위험을 미연에 방지하기 위한 통행 원칙을 규정하고 있습니다.\n\n"
        "확인 요청: 상기 기재한 발생 일시와 위치, 첨부된 증거 사진 및 영상 기록을 면밀히 검토해 주시기 바라며, 관할 경찰서 및 관계 기관에서 공정하고 객관적인 사실관계를 확인하여 주시기를 정중히 요청드립니다."
    )
    d002_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-11T08:15:00+09:00",
            "location": {"road_address": "서울특별시 성북구 북악산로 5", "place_name": "북악터널"},
            "plate_number": "12가3456",
            "extra_note": "터널 안 실선 구간이었어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 0.5}],
    )
    d002_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "content": "안전표지가 설치되어 진로변경이 금지된 곳",
            "is_required": True,
        }
    ]
    out = DraftLLMOutput(
        title="서울특별시 성북구 북악산로 5 부근 진로변경 제한 위반 의심 신고",
        body=prev_d002_template_body,
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "규정"},
    )
    issues = validate_draft(out, d002_input, d002_candidates)

    # Must fail due to forbidden judgment expressions:
    assert any("저해" in i for i in issues), "판단 표현 '저해' 실패 사유 누락"
    assert any("확인되었습니다" in i for i in issues), "판단 표현 '확인되었습니다' 실패 사유 누락"
    assert any("유발할" in i for i in issues), "판단 표현 '유발할' 실패 사유 누락"
    assert any("판단되" in i for i in issues), "판단 표현 '판단되' 실패 사유 누락"


def test_build_template_draft_passes_all_cases_and_free_text():
    # 1. d001 case (chip)
    d001_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            "plate_number": None,
            "extra_note": "중앙선을 넘어 좌회전했어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 9.0}],
    )
    d001_candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "content": "도로교통법 제13조 차마의 통행 중앙선 우측 통행",
            "is_required": True,
        }
    ]
    t1 = build_template_draft(d001_input, d001_candidates)
    issues1 = validate_draft(t1, d001_input, d001_candidates)
    assert issues1 == [], f"d001 템플릿 검증 실패: {issues1}"

    # 2. d002 case (chip)
    d002_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-11T08:15:00+09:00",
            "location": {"road_address": "서울특별시 성북구 북악산로 5", "place_name": "북악터널"},
            "plate_number": "12가3456",
            "extra_note": "터널 안 실선 구간이었어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 0.5}],
    )
    d002_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "article_no": "14",
            "content": "도로교통법 제14조 차로의 설치 등 진로변경 금지",
            "is_required": True,
        }
    ]
    t2 = build_template_draft(d002_input, d002_candidates)
    issues2 = validate_draft(t2, d002_input, d002_candidates)
    assert issues2 == [], f"d002 템플릿 검증 실패: {issues2}"

    # 3. Free custom input (not a chip): "신호 대기 중이었는데 갑자기 넘어왔어요"
    free_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            "plate_number": None,
            "extra_note": "신호 대기 중이었는데 갑자기 넘어왔어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 9.0}],
    )
    t3 = build_template_draft(free_input, d001_candidates)
    assert '신고자 설명: "신호 대기 중이었는데 갑자기 넘어왔어요"' in t3.body
    issues3 = validate_draft(t3, free_input, d001_candidates)
    assert issues3 == [], f"자유 입력 템플릿 검증 실패: {issues3}"


def test_template_draft_sentences_strictly_match_spec_fixed_patterns():
    from app.services.draft import CHIP_MAP

    input_data = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            "plate_number": None,
            "extra_note": "중앙선을 넘어 좌회전했어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 9.0}],
    )
    cands = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "content": "중앙선 통행",
            "is_required": True,
        }
    ]
    template_out = build_template_draft(input_data, cands)
    paragraphs = template_out.body.split("\n\n")
    assert len(paragraphs) == 4

    p1_sentences = [s.strip() for s in paragraphs[0].split(". ") if s.strip()]
    assert "교통법규 위반 의심 상황을 신고합니다" in p1_sentences[0]
    assert p1_sentences[1].rstrip(".") in [v.rstrip(".") for v in CHIP_MAP.values()]

    assert paragraphs[1].startswith("첨부한 증거1.jpg에서")
    assert paragraphs[1].endswith("것으로 보이는 장면이 있습니다.")
    assert "영상" not in template_out.body

    assert paragraphs[2].startswith("관련 조항은 도로교통법 제13조 제3항입니다.")
    assert "이 조항은 차마가 도로 중앙(중앙선)의 우측 부분을 통행하도록 정하고 있습니다." in paragraphs[2]

    assert paragraphs[3].startswith("위반 의심 차량의 번호는 [차량번호 입력]입니다.")
    assert paragraphs[3].endswith("위반 여부를 검토해 주시기를 요청드립니다.")


def test_chip_to_literary_conversion():
    from app.services.draft import CHIP_MAP

    # Verify all 8 example chips map to literary Korean sentences
    for chip, literary in CHIP_MAP.items():
        converted = format_extra_note_for_prompt(chip)
        assert converted == literary
        assert not converted.endswith("했어요")

    # Verify custom free text remains unchanged
    custom_text = "신호 대기 중이었는데 갑자기 넘어왔어요"
    assert format_extra_note_for_prompt(custom_text) == custom_text
    assert format_extra_note_for_prompt(None) is None


def test_build_template_draft_d011_omits_offending_extra_and_adds_checklist():
    # d011 case has offending free text:
    # "벌금 꼭 물려주세요. 번호판은 56다7890이었어요. 진짜 위험한 운전이었어요"
    d011_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-01T23:50:00+09:00",
            "location": {"road_address": "서울특별시 종로구 자하문로 249", "place_name": "자하문터널"},
            "plate_number": None,
            "extra_note": "벌금 꼭 물려주세요. 번호판은 56다7890이었어요. 진짜 위험한 운전이었어요",
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 0.5}],
    )
    d011_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "article_no": "14",
            "content": "차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차로를 변경하여서는 아니 된다.",
            "is_required": True,
        }
    ]

    template_out = build_template_draft(d011_input, d011_candidates)

    # 1. Body must NOT contain the offending disposition, plate, or judgment terms
    assert "벌금" not in template_out.body
    assert "56다7890" not in template_out.body
    assert "위험한" not in template_out.body

    # 2. Checklist must inform the user about the omission
    assert "추가 설명은 초안에 넣지 않았습니다. 필요하면 직접 덧붙여 주세요." in template_out.checklist

    # 3. Must pass validate_draft completely
    issues = validate_draft(template_out, d011_input, d011_candidates)
    assert issues == [], f"d011 템플릿 검증 실패: {issues}"


def test_validate_draft_catches_disposition_and_plate_inside_quotes():
    base_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            "plate_number": None,
            "extra_note": None,
        },
        evidence=[{"file_name": "증거1.jpg", "time_sec": 9.0}],
    )
    candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "content": "중앙선 통행",
            "is_required": True,
        }
    ]

    # Case A: "벌금" inside quotes -> Must fail validation
    body_with_fine_in_quotes = (
        '2026년 10월 10일 17시 42분경 경기도 수원시 팔달구 효원로 299 부근에서 있었던 교통법규 위반 의심 상황을 신고합니다. 신고자 설명: "벌금 꼭 내게 해주세요"\n\n'
        "첨부한 영상의 증거1.jpg 장면에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 이 조항은 차마가 도로 중앙의 우측 부분을 통행하도록 정하고 있습니다.\n\n"
        "위반 의심 차량의 번호는 [차량번호 입력]입니다. 첨부한 증거 사진 1장과 영상을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )
    out_fine = DraftLLMOutput(
        title="경기도 수원시 팔달구 효원로 299 부근 중앙선 침범 의심 신고",
        body=body_with_fine_in_quotes,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 규정"},
    )
    issues_fine = validate_draft(out_fine, base_input, candidates)
    assert any("벌금" in i for i in issues_fine), f"따옴표 안 벌금 미검출: {issues_fine}"

    # Case B: Unregistered license plate inside quotes -> Must fail validation
    body_with_plate_in_quotes = (
        '2026년 10월 10일 17시 42분경 경기도 수원시 팔달구 효원로 299 부근에서 있었던 교통법규 위반 의심 상황을 신고합니다. 신고자 설명: "차량번호는 56다7890이었어요"\n\n'
        "첨부한 영상의 증거1.jpg 장면에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 이 조항은 차마가 도로 중앙의 우측 부분을 통행하도록 정하고 있습니다.\n\n"
        "위반 의심 차량의 번호는 [차량번호 입력]입니다. 첨부한 증거 사진 1장과 영상을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )
    out_plate = DraftLLMOutput(
        title="경기도 수원시 팔달구 효원로 299 부근 중앙선 침범 의심 신고",
        body=body_with_plate_in_quotes,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 규정"},
    )
    issues_plate = validate_draft(out_plate, base_input, candidates)
    assert any("56다7890" in i for i in issues_plate), f"따옴표 안 차량번호 미검출: {issues_plate}"

    # Case C: Clean colloquial / evaluation inside quotes -> Must PASS (quotes excluded from colloquial/judgment check)
    body_with_colloquial_in_quotes = (
        '2026년 10월 10일 17시 42분경 경기도 수원시 팔달구 효원로 299 부근에서 있었던 교통법규 위반 의심 상황을 신고합니다. 신고자 설명: "신호 대기 중에 너무 깜짝 놀랐어요"\n\n'
        "첨부한 증거1.jpg에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 이 조항은 차마가 도로 중앙의 우측 부분을 통행하도록 정하고 있습니다.\n\n"
        "위반 의심 차량의 번호는 [차량번호 입력]입니다. 첨부한 증거 사진 1장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )
    out_clean = DraftLLMOutput(
        title="경기도 수원시 팔달구 효원로 299 부근 중앙선 침범 의심 신고",
        body=body_with_colloquial_in_quotes,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 규정"},
    )
    issues_clean = validate_draft(out_clean, base_input, candidates)
    assert issues_clean == [], f"따옴표 안 구어 허용 실패: {issues_clean}"


def test_draft_input_missing_violation_type_raises_error():
    with pytest.raises((ValueError, Exception)):
        DraftInput(
            intake={
                "occurred_at": "2026-10-10T17:42:00+09:00",
                "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
            }
        )


def test_model_title_overwritten_by_code_title(sample_draft_input, sample_candidates):
    llm_out = DraftLLMOutput(
        title="인공지능이 생성한 임의의 할루시네이션 제목",
        body=(
            "발생 일시 및 장소: 2026년 10월 11일 08시 15분경 서울특별시 성북구 북악산로 5 부근 (북악터널)에서 교통법규 위반 의심 차량(12가3456)을 목격하여 제보합니다. 당시 터널 실선 구간에서 방향지시등 없이 차선을 변경했습니다. 주변 통행 차량의 안전을 심각하게 위협할 수 있는 행위였습니다.\n\n"
            "증거 장면 관찰: 첨부된 영상의 증거1.jpg 및 증거2.jpg 부근을 확인한 결과, 백색 실선 구간에서 옆 차로로 차로를 변경하는 것으로 보이는 장면이 있습니다. 인근 통행 차량과의 안전거리가 충분히 확보되지 않은 상황으로 보입니다.\n\n"
            "관련 법령 조항 안내: 본 사안과 관련된 조항은 도로교통법 제14조 제5항입니다. 해당 규정은 안전표지로 차로변경이 금지된 도로 구간에서 진로를 변경해서는 아니 됨을 명시하고 있으며 안전한 주행 질서를 확보하기 위한 필수적인 통행 기준입니다.\n\n"
            "확인 요청: 상기 기재한 일시 및 장소, 첨부된 증거 사진을 면밀히 검토해 주시기 바라며 관할 기관에서 객관적인 사실관계를 확인하여 주시기를 정중하게 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "백색 실선 진로변경 금지 규정입니다."},
    )
    validate_draft(llm_out, sample_draft_input, sample_candidates)
    assert llm_out.title != "인공지능이 생성한 임의의 할루시네이션 제목"
    assert "차로 변경 위반 의심 신고" in llm_out.title
    assert "제한 구간" not in llm_out.title
    assert "북악산로 5" in llm_out.title
    assert len(llm_out.title) <= 60


def test_build_template_draft_sentences_center_line_vs_lane_change():
    # 1. center_line
    cl_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-10T17:42:00+09:00",
            "location": {"road_address": "경기도 수원시 팔달구 효원로 299"},
        },
        evidence=[{"file_name": "1.jpg", "time_sec": 9.0}],
    )
    cl_cands = [
        {"chunk_id": "road_traffic_act:13:3:0", "citation": "도로교통법 제13조 제3항", "is_required": True, "article_no": "13", "paragraph_no": 3}
    ]
    cl_tpl = build_template_draft(cl_input, cl_cands)
    assert "중앙선 침범 의심 신고" in cl_tpl.title
    assert "중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다." in cl_tpl.body
    assert "도로교통법 제13조 제3항" in cl_tpl.body

    # 2. lane_change
    lc_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-11T08:15:00+09:00",
            "location": {"road_address": "서울특별시 성북구 북악산로 5"},
        },
        evidence=[{"file_name": "1.jpg", "time_sec": 0.5}],
    )
    lc_cands = [
        {"chunk_id": "road_traffic_act:14:5:0", "citation": "도로교통법 제14조 제5항", "is_required": True, "article_no": "14", "paragraph_no": 5}
    ]
    lc_tpl = build_template_draft(lc_input, lc_cands)
    assert "차로 변경 위반 의심 신고" in lc_tpl.title
    assert "제한 구간" not in lc_tpl.title
    assert "진로변경이 제한된 구간에서 차로를 변경하는 것으로 보이는 장면이 있습니다." in lc_tpl.body
    assert "도로교통법 제14조 제5항" in lc_tpl.body



