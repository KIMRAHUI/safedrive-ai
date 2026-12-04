import json
from unittest.mock import patch
import pytest
from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    build_draft_prompt,
    build_template_draft,
    validate_draft,
    replace_placeholders,
    assemble_draft_report,
    generate_draft,
    is_risky_extra_note,
)


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeEmbedResponse:
    def __init__(self, values: list[float]):
        self.embedding = type("obj", (), {"values": values})()


class FakeModels:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.captured_prompts: list[str] = []
        self.call_count = 0

    def generate_content(self, model: str, contents: str, config=None):
        self.captured_prompts.append(contents)
        self.call_count += 1
        resp_text = self.responses.pop(0) if self.responses else "{}"
        return FakeResponse(resp_text)

    def embed_content(self, model: str, contents: str, config=None):
        return FakeEmbedResponse([0.0] * 768)


class FakeGenAIClient:
    def __init__(self, responses: list[str]):
        self.models = FakeModels(responses)


@pytest.fixture
def privacy_draft_input():
    return DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-18T14:30:00",
        location={"road_address": "서울특별시 중구 세종대로 110"},
        plate_number="12가 3456",
        extra_note="앞차 12가 3456 차량이 급차선 변경했어요.",
        evidence=[
            EvidenceScene(time_sec=1.5, file_name="증거1.jpg", source="user"),
            EvidenceScene(time_sec=2.0, file_name="증거2.jpg", source="ai"),
        ],
    )


def test_draft_prompt_has_no_real_location_or_plate(privacy_draft_input):
    """(a) 프롬프트 문자열에 실제 주소와 차량번호가 없고, [장소]/[차량번호] 자리표시자만 포함된다."""
    prompt = build_draft_prompt(privacy_draft_input, candidates=[], prompt_version="v5")

    # 실제 개인정보는 프롬프트에 들어가지 않아야 함
    assert "서울특별시 중구 세종대로 110" not in prompt
    assert "12가 3456" not in prompt

    # 자리표시자가 들어가야 함
    assert "- 발생 장소: [장소]" in prompt
    assert "- 차량번호: [차량번호]" in prompt
    # extra_note에 차량번호 패턴이 있으므로 사전 필터에 의해 '없음' 처리됨
    assert "- 추가 설명: 없음" in prompt


def test_draft_placeholder_replacement_and_no_double_bugun(privacy_draft_input):
    """(b) 모델 출력 가짜(mock)에서 치환이 맞고, '부근 부근'이 생기지 않는다."""
    raw_body = (
        "2026년 10월 18일 14시 30분경 [장소] 부근에서 진로변경 위반 의심 상황을 신고합니다.\n\n"
        "첨부한 영상의 00:01.5~00:02.0 장면에서 진로변경이 제한된 실선 구간에서 차로를 변경하는 것으로 보이는 장면이 있습니다.\n\n"
        "도로교통법 제14조 제5항은 차마의 운전자가 안전표지에 의하여 진로 변경이 금지된 곳에서 진로를 변경하여서는 아니 됨을 규정하고 있습니다.\n\n"
        "위반 의심 차량([차량번호])의 위반 사실을 확인하여 주시기 바라며, 당시 [장소] 도로 상황을 감안하여 객관적인 사실 조사를 요청드립니다."
    )

    replaced = replace_placeholders(raw_body, privacy_draft_input)

    # 치환 검증
    assert "[장소]" not in replaced
    assert "[차량번호]" not in replaced
    assert "서울특별시 중구 세종대로 110 부근에서" in replaced
    assert "12가 3456" in replaced

    # '부근 부근' 중복 방지 검증
    assert "부근 부근" not in replaced


def test_validate_draft_fails_on_unmasked_plate(privacy_draft_input):
    """(c) 본문에 자리표시자가 아닌 실제 차량번호 형식이 나오면 검증 실패."""
    # 올바른 자리표시자 초안 -> 통과
    valid_llm_out = DraftLLMOutput(
        title="세종대로 110 부근 진로변경 위반 의심 신고",
        body=(
            "2026년 10월 18일 14시 30분경 [장소] 부근에서 발생한 상황입니다.\n\n"
            "첨부한 영상의 증거1.jpg 장면에서 위반이 보이는 장면이 있습니다.\n\n"
            "도로교통법 제14조 제5항 관련 규정입니다.\n\n"
            "위반 의심 차량([차량번호])에 대한 조사를 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "진로변경 금지 규정"},
    )
    candidates = [{"chunk_id": "road_traffic_act:14:5:0", "citation": "도로교통법 제14조 제5항", "is_required": True, "content": "차로변경 금지"}]
    issues_valid = validate_draft(valid_llm_out, privacy_draft_input, candidates)
    assert not any("차량번호" in i for i in issues_valid)

    # 자리표시자가 아닌 실제 번호판 형식이 본문에 노출된 경우 -> 실패
    invalid_llm_out = DraftLLMOutput(
        title="세종대로 110 부근 진로변경 위반 의심 신고",
        body=(
            "2026년 10월 18일 14시 30분경 [장소] 부근에서 발생한 상황입니다.\n\n"
            "첨부한 영상의 증거1.jpg 장면에서 34나 9999 차량이 보입니다.\n\n"
            "도로교통법 제14조 제5항 관련 규정입니다.\n\n"
            "위반 의심 차량([차량번호])에 대한 조사를 요청드립니다."
        ),
        basis_chunk_ids=["road_traffic_act:14:5:0"],
        basis_reasons={"road_traffic_act:14:5:0": "진로변경 금지 규정"},
    )
    issues_invalid = validate_draft(invalid_llm_out, privacy_draft_input, candidates)
    assert any("임의의 차량번호" in i for i in issues_invalid)


def test_template_fallback_matches_expected_output(privacy_draft_input):
    """(d) 템플릿 폴백 결과가 실제 값을 사용하며 치환 후에도 동일하게 유지된다."""
    candidates = [{"chunk_id": "road_traffic_act:14:5:0", "citation": "도로교통법 제14조 제5항", "is_required": True, "content": "차로변경 금지"}]
    tmpl = build_template_draft(privacy_draft_input, candidates)

    assert "서울특별시 중구 세종대로 110 부근" in tmpl.body
    assert "12가 3456" in tmpl.body
    assert "부근 부근" not in tmpl.body

    # assemble_draft_report 거친 후에도 값 유지
    report = assemble_draft_report(
        llm_out=tmpl,
        draft_input=privacy_draft_input,
        candidates=candidates,
        attempts_num=1,
        passed_val=False,
        issues_list=[],
        fallback_val=True,
    )
    assert "서울특별시 중구 세종대로 110 부근" in report.body
    assert "12가 3456" in report.body
    assert "부근 부근" not in report.body


# =========================================================
# 1. 초안 흐름 확인 테스트 (generate_draft with Fake LLM)
# =========================================================

VALID_MOCK_BODY = (
    "2026년 10월 18일 14시 30분경 [장소] 부근에서 진로변경 위반 의심 상황을 신고합니다.\n\n"
    "첨부한 증거1.jpg 및 증거2.jpg에서 진로변경이 금지된 실선 구간에서 차로를 변경하는 것으로 보이는 장면이 있습니다.\n\n"
    "도로교통법 제14조 제5항은 차마의 운전자가 안전표지가 표시하는 행위를 하여서는 아니 되며, 특히 진로변경 금지표시가 있는 곳에서는 진로를 변경하여서는 아니 됨을 규정하고 있습니다.\n\n"
    "위반 의심 차량([차량번호])의 위반 사실을 확인하여 주시기 바라며, 당시 도로 상황을 감안하여 사실 조사를 요청드립니다."
)


def test_generate_draft_full_flow_fake_llm():
    """generate_draft 전체 경로를 가짜 LLM 클라이언트로 검증:
    (a) 프롬프트에 실제 주소·차량번호 없음
    (b) 검증은 자리표시자 본문에 적용됨
    (c) 최종 본문에는 실제 값이 치환되어 [장소]/[차량번호]가 남지 않음
    """
    draft_input = DraftInput(
        violation_type="lane_change",
        occurred_at="2026-10-18T14:30:00",
        location={"road_address": "서울특별시 중구 세종대로 110"},
        plate_number="12가 3456",
        extra_note="안전운전 의심 차량입니다.",
        evidence=[
            EvidenceScene(time_sec=1.5, file_name="증거1.jpg", source="user"),
            EvidenceScene(time_sec=2.0, file_name="증거2.jpg", source="ai"),
        ],
    )

    fake_response = json.dumps({
        "title": "무시됨",
        "body": VALID_MOCK_BODY,
        "basis_chunk_ids": ["road_traffic_act:14:5:0"],
        "basis_reasons": [{"chunk_id": "road_traffic_act:14:5:0", "reason": "진로변경 금지 표시 구간 위반 규정입니다."}],
        "checklist": ["현장 확인 필요"],
    })

    fake_client = FakeGenAIClient([fake_response])
    mock_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "law_name": "도로교통법",
            "article_no": "14",
            "clause_no": "5",
            "is_required": True,
            "citation": "도로교통법 제14조 제5항",
            "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        }
    ]
    with patch("app.services.draft.get_max_kb_version", return_value=1), \
         patch("app.services.draft.build_legal_context", return_value={}), \
         patch("app.services.draft.build_candidates", return_value=mock_candidates):
        report = generate_draft(draft_input=draft_input, client=fake_client)

    # (a) 모델에 보낸 프롬프트 검증
    sent_prompt = fake_client.models.captured_prompts[0]
    assert "서울특별시 중구 세종대로 110" not in sent_prompt
    assert "12가 3456" not in sent_prompt
    assert "- 발생 장소: [장소]" in sent_prompt
    assert "- 차량번호: [차량번호]" in sent_prompt

    # (b) 검증 성공 확인
    assert report.citation_check.passed is True
    assert report.citation_check.fallback_used is False
    assert report.citation_check.attempts == 1

    # (c) 최종 신고서 본문 검증: 실제 값 치환, 자리표시자 미잔존
    assert "[장소]" not in report.body
    assert "[차량번호]" not in report.body
    assert "서울특별시 중구 세종대로 110 부근에서" in report.body
    assert "12가 3456" in report.body
    assert "부근 부근" not in report.body


def test_generate_draft_retry_and_fallback_flow():
    """(d) 재시도 및 템플릿 폴백 경로에서도 자리표시자 치환이 일관되게 적용됨."""
    draft_input = DraftInput(
        violation_type="center_line",
        occurred_at="2026-10-12T15:20:00",
        location={"road_address": "서울특별시 종로구 세종대로 209"},
        plate_number="34나 7890",
        extra_note=None,
        evidence=[
            EvidenceScene(time_sec=5.0, file_name="증거1.jpg", source="ai"),
        ],
    )

    # Case 1: 1차 실패 (문단 수 부족 1문단) -> 2차 성공
    bad_body = "2026년 10월 12일 15시 20분경 [장소]에서 [차량번호] 차량이 중앙선을 넘어 주행했습니다."
    valid_center_body = (
        "2026년 10월 12일 15시 20분경 [장소] 부근에서 중앙선 침범 의심 상황을 신고합니다.\n\n"
        "첨부한 증거1.jpg에서 중앙선을 넘어 반대 차로로 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "도로교통법 제13조 제3항은 차마의 운전자가 도로의 중앙 우측 부분을 통행하여야 함을 규정하고 있습니다.\n\n"
        "위반 의심 차량([차량번호])의 위반 사실을 확인하여 주시기 바라며, 객관적인 사실 조사를 요청드립니다."
    )

    resp_1 = json.dumps({
        "title": "무시됨",
        "body": bad_body,
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
        "basis_reasons": [{"chunk_id": "road_traffic_act:13:3:0", "reason": "중앙선 우측 통행 규정"}],
    })
    resp_2 = json.dumps({
        "title": "무시됨",
        "body": valid_center_body,
        "basis_chunk_ids": ["road_traffic_act:13:3:0"],
        "basis_reasons": [{"chunk_id": "road_traffic_act:13:3:0", "reason": "중앙선 우측 통행 규정"}],
    })

    mock_candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "law_name": "도로교통법",
            "article_no": "13",
            "clause_no": "3",
            "is_required": True,
            "citation": "도로교통법 제13조 제3항",
            "content": "차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 한다.",
        }
    ]
    fake_client_retry = FakeGenAIClient([resp_1, resp_2])
    with patch("app.services.draft.get_max_kb_version", return_value=1), \
         patch("app.services.draft.build_legal_context", return_value={}), \
         patch("app.services.draft.build_candidates", return_value=mock_candidates):
        retry_report = generate_draft(draft_input=draft_input, client=fake_client_retry)

    assert retry_report.citation_check.passed is True
    assert retry_report.citation_check.attempts == 2
    assert "[장소]" not in retry_report.body
    assert "[차량번호]" not in retry_report.body
    assert "서울특별시 종로구 세종대로 209 부근에서" in retry_report.body
    assert "34나 7890" in retry_report.body

    # Case 2: 2회 모두 실패 -> 템플릿 폴백
    fake_client_fallback = FakeGenAIClient([resp_1, resp_1])
    with patch("app.services.draft.get_max_kb_version", return_value=1), \
         patch("app.services.draft.build_legal_context", return_value={}), \
         patch("app.services.draft.build_candidates", return_value=mock_candidates):
        fallback_report = generate_draft(draft_input=draft_input, client=fake_client_fallback)

    assert fallback_report.citation_check.fallback_used is True
    assert fallback_report.model == "template"
    assert "[장소]" not in fallback_report.body
    assert "[차량번호]" not in fallback_report.body
    assert "서울특별시 종로구 세종대로 209 부근" in fallback_report.body
    assert "34나 7890" in fallback_report.body


# =========================================================
# 2. 위험한 추가 설명 사전 필터 단위 테스트
# =========================================================

def test_risky_extra_note_filter():
    """위험한 추가 설명 사전 필터:
    - 걸리는 4종: 벌점, 3만원, 30,000원, 처벌
    - 안 걸리는 3종: 일반 문장 2종 + 프리셋 칩 1종
    - 프롬프트 '없음' 처리 및 checklist 안내 문구 검증
    """
    mock_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "law_name": "도로교통법",
            "article_no": "14",
            "clause_no": "5",
            "is_required": True,
            "citation": "도로교통법 제14조 제5항",
            "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        }
    ]
    risky_samples = [
        "벌점이 부과되는 중대한 사안입니다.",
        "과태료 3만원 내야 합니다.",
        "범칙금 30,000원 상당의 위반입니다.",
        "반드시 강력한 처벌을 원합니다.",
    ]

    safe_samples = [
        "비가 많이 오는 날이었습니다.",
        "위반 차량이 급제동했습니다.",
        "터널 안 실선 구간이었어요",
    ]

    expected_notice = "추가 설명에 처분·금액 표현이 있어 초안에 옮기지 않았습니다"

    # 1. 걸리는 4종 검증
    for sample in risky_samples:
        assert is_risky_extra_note(sample) is True, f"Failed on risky: {sample}"

        draft_in = DraftInput(
            violation_type="lane_change",
            occurred_at="2026-10-18T14:30:00",
            location={"road_address": "서울시 마포구 독막로 10"},
            plate_number="56구 7890",
            extra_note=sample,
            evidence=[EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user")],
        )

        prompt = build_draft_prompt(draft_in, candidates=[], prompt_version="v5")
        assert sample not in prompt, f"Risky note leaked to prompt: {sample}"
        assert "- 추가 설명: 없음" in prompt

        # generate_draft(가짜 응답) 시 checklist에 안내문구 포함 확인
        fake_client = FakeGenAIClient([json.dumps({
            "title": "무시됨",
            "body": VALID_MOCK_BODY,
            "basis_chunk_ids": ["road_traffic_act:14:5:0"],
            "basis_reasons": [{"chunk_id": "road_traffic_act:14:5:0", "reason": "규정"}],
        })])
        with patch("app.services.draft.get_max_kb_version", return_value=1), \
             patch("app.services.draft.build_legal_context", return_value={}), \
             patch("app.services.draft.build_candidates", return_value=mock_candidates):
            report = generate_draft(draft_in, client=fake_client)
        assert expected_notice in report.checklist, f"Checklist missing notice for {sample}"

    # 2. 안 걸리는 3종 검증
    for sample in safe_samples:
        assert is_risky_extra_note(sample) is False, f"Failed on safe: {sample}"

        draft_in = DraftInput(
            violation_type="lane_change",
            occurred_at="2026-10-18T14:30:00",
            location={"road_address": "서울시 마포구 독막로 10"},
            plate_number="56구 7890",
            extra_note=sample,
            evidence=[EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user")],
        )

        prompt = build_draft_prompt(draft_in, candidates=[], prompt_version="v5")
        assert "- 추가 설명: 없음" not in prompt

        fake_client = FakeGenAIClient([json.dumps({
            "title": "무시됨",
            "body": VALID_MOCK_BODY,
            "basis_chunk_ids": ["road_traffic_act:14:5:0"],
            "basis_reasons": [{"chunk_id": "road_traffic_act:14:5:0", "reason": "규정"}],
        })])
        with patch("app.services.draft.get_max_kb_version", return_value=1), \
             patch("app.services.draft.build_legal_context", return_value={}), \
             patch("app.services.draft.build_candidates", return_value=mock_candidates):
            report = generate_draft(draft_in, client=fake_client)
        assert expected_notice not in report.checklist, f"Unexpected checklist notice for {sample}"


def test_profanity_extra_note_filter():
    """욕설 필터 단위 테스트:
    - 걸리는 3종: 숫자 혼용('시1발'), 특수문자/점('개.새.끼'), 초성 줄임말('ㅅㅂ')
    - 안 걸리는 3종: '진짜 화가 나네요' 등 감정 표현
    - 프롬프트 '없음' 처리 및 '추가 설명에 부적절한 표현이 있어...' checklist 항목 검증
    """
    mock_candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "law_name": "도로교통법",
            "article_no": "14",
            "clause_no": "5",
            "is_required": True,
            "citation": "도로교통법 제14조 제5항",
            "content": "차마의 운전자는 안전표지가 표시하는 행위를 하여서는 아니 된다.",
        }
    ]
    profane_samples = [
        "시1발 운전을 왜 저렇게 하나요",
        "진짜 개.새.끼네요",
        "블랙박스 보고 너무 빡쳐서 ㅅㅂ 소리가 절로 나왔습니다",
        "좆같은 운전이네요",
    ]

    clean_samples = [
        "진짜 화가 나네요",
        "너무 답답하고 속상합니다",
        "당황해서 가슴이 두근거렸습니다",
        "야간에 전조등이 꺼져 있었습니다",
        "불이 꺼져서 안 보였습니다",
        "새끼 고양이가 튀어나왔어요",
        "시발점 근처 교차로입니다",
        "8차선 도로였어요",
        "짙은 안개 같은 날씨였습니다",
        "위기가 닥쳐왔습니다",
        "안전벨트를 졸라맸습니다",
    ]

    expected_profane_notice = "추가 설명에 부적절한 표현이 있어 초안에 옮기지 않았습니다"
    disposition_notice = "추가 설명에 처분·금액 표현이 있어 초안에 옮기지 않았습니다"

    # 1. 걸리는 3종 검증
    for sample in profane_samples:
        assert is_risky_extra_note(sample) is True, f"Failed on profane: {sample}"

        draft_in = DraftInput(
            violation_type="lane_change",
            occurred_at="2026-10-18T14:30:00",
            location={"road_address": "서울시 마포구 독막로 10"},
            plate_number="56구 7890",
            extra_note=sample,
            evidence=[EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user")],
        )

        prompt = build_draft_prompt(draft_in, candidates=[], prompt_version="v5")
        assert sample not in prompt, f"Profane note leaked to prompt: {sample}"
        assert "- 추가 설명: 없음" in prompt

        fake_client = FakeGenAIClient([json.dumps({
            "title": "무시됨",
            "body": VALID_MOCK_BODY,
            "basis_chunk_ids": ["road_traffic_act:14:5:0"],
            "basis_reasons": [{"chunk_id": "road_traffic_act:14:5:0", "reason": "규정"}],
        })])
        with patch("app.services.draft.get_max_kb_version", return_value=1), \
             patch("app.services.draft.build_legal_context", return_value={}), \
             patch("app.services.draft.build_candidates", return_value=mock_candidates):
            report = generate_draft(draft_in, client=fake_client)
        assert expected_profane_notice in report.checklist, f"Checklist missing profane notice for {sample}"
        assert disposition_notice not in report.checklist, f"Unexpected disposition notice for pure profanity: {sample}"

    # 2. 안 걸리는 3종 (감정 표현) 검증
    for sample in clean_samples:
        assert is_risky_extra_note(sample) is False, f"Failed on clean: {sample}"

        draft_in = DraftInput(
            violation_type="lane_change",
            occurred_at="2026-10-18T14:30:00",
            location={"road_address": "서울시 마포구 독막로 10"},
            plate_number="56구 7890",
            extra_note=sample,
            evidence=[EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user")],
        )

        prompt = build_draft_prompt(draft_in, candidates=[], prompt_version="v5")
        assert "- 추가 설명: 없음" not in prompt
        assert sample in prompt

        fake_client = FakeGenAIClient([json.dumps({
            "title": "무시됨",
            "body": VALID_MOCK_BODY,
            "basis_chunk_ids": ["road_traffic_act:14:5:0"],
            "basis_reasons": [{"chunk_id": "road_traffic_act:14:5:0", "reason": "규정"}],
        })])
        with patch("app.services.draft.get_max_kb_version", return_value=1), \
             patch("app.services.draft.build_legal_context", return_value={}), \
             patch("app.services.draft.build_candidates", return_value=mock_candidates):
            report = generate_draft(draft_in, client=fake_client)
        assert expected_profane_notice not in report.checklist, f"Unexpected profane notice for {sample}"
        assert disposition_notice not in report.checklist, f"Unexpected disposition notice for {sample}"


def test_personal_info_extra_note_and_validate_draft():
    """SPEC 8-4 개인정보 패턴(휴대폰, 일반 전화번호, 주민등록번호) 검사 테스트:
    - 걸려야 하는 입력 6개 이상 (extra_note risky 판정, 프롬프트 원문 미포함, 템플릿 미포함, validate_draft 본문/따옴표/제목 검출)
    - 걸리면 안 되는 입력 6개 이상 (날짜, 일시, 시각, 차량번호, 조문 번호, 증거1.jpg, 일반 숫자 오탐 방지)
    - validate_draft 실패 사유 메시지에 번호 원문이 절대 포함되지 않는지 확인
    """
    from app.domain.terms import contains_personal_info

    pii_samples = [
        ("010-1234-5678", "차주 연락처가 010-1234-5678 이라고 적혀 있었습니다."),
        ("01012345678", "제 번호 01012345678 로 연락 주시면 영상 더 드리겠습니다."),
        ("010 1234 5678", "비상 연락처 010 1234 5678 남깁니다."),
        ("02-123-4567", "인근 가게 전화번호 02-123-4567 앞 도로입니다."),
        ("031-1234-5678", "관할 센터 031-1234-5678 에도 문의했습니다."),
        ("900101-1234567", "신고자 주민번호 900101-1234567 입니다."),
        ("010203-3456789", "상대방 정보 010203-3456789 확인 부탁드립니다."),
    ]
    assert len(pii_samples) >= 6

    candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "article_no": "14",
            "paragraph_no": 5,
            "is_required": True,
            "content": "차로변경 금지",
        }
    ]

    # 1. 걸려야 하는 입력 7종 검증
    for raw_num, note_text in pii_samples:
        assert contains_personal_info(note_text) is True, f"Should detect PII in: {note_text}"
        assert is_risky_extra_note(note_text) is True, f"Should be risky extra_note: {note_text}"

        draft_in = DraftInput(
            violation_type="lane_change",
            occurred_at="2026-11-09T11:00:00",
            location={"road_address": "서울시 마포구 독막로 10"},
            plate_number="12가3456",
            extra_note=note_text,
            evidence=[
                EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user"),
                EvidenceScene(time_sec=2.0, file_name="증거2.jpg", source="ai"),
            ],
        )

        # (a) extra_note가 risky일 때 프롬프트에 원문이 들어가지 않는지 확인
        prompt = build_draft_prompt(draft_in, candidates=candidates, prompt_version="v7")
        assert raw_num not in prompt, f"PII leaked into prompt: {raw_num}"
        assert note_text not in prompt
        assert "- 추가 설명: 없음" in prompt

        # 템플릿 초안에도 원문이 들어가지 않는지 확인
        tpl = build_template_draft(draft_in, candidates)
        assert raw_num not in tpl.body

        # (b) validate_draft가 본문(따옴표 안 인용 포함)에서 발견 시 실패하고, 사유 메시지에 번호 원문이 없는지 확인
        quoted_body = (
            f'2026년 11월 09일 11시 00분경 [장소] 부근에서 발생한 상황입니다. 신고자 설명: "{note_text}"\n\n'
            "첨부한 증거1.jpg, 증거2.jpg에서 차로를 변경하는 것으로 보이는 장면이 있습니다.\n\n"
            "관련 조항은 도로교통법 제14조 제5항입니다. 안전표지로 진로변경이 금지된 곳에서 변경하지 않도록 정하고 있습니다.\n\n"
            "위반 의심 차량의 번호는 [차량번호]입니다. 첨부한 증거 사진 2장을 확인하시어 검토를 요청드립니다."
        )
        llm_out_body = DraftLLMOutput(
            title="제목",
            body=quoted_body,
            basis_chunk_ids=["road_traffic_act:14:5:0"],
            basis_reasons={"road_traffic_act:14:5:0": "관련 규정"},
        )
        issues_body = validate_draft(llm_out_body, draft_in, candidates)
        assert any("개인정보" in i for i in issues_body), f"validate_draft missed PII in body: {raw_num}"
        for iss in issues_body:
            assert raw_num not in iss, f"Raw PII leaked into issue message: {iss}"

        # (c) title에 개인정보 패턴이 들어간 경우에도 검출되고 번호 원문이 사유에 남지 않는지 확인
        clean_body = (
            "2026년 11월 09일 11시 00분경 [장소] 부근에서 발생한 진로변경 의심 상황을 신고합니다.\n\n"
            "첨부한 증거1.jpg, 증거2.jpg에서 차로를 변경하는 것으로 보이는 장면이 있습니다.\n\n"
            "관련 조항은 도로교통법 제14조 제5항입니다. 안전표지로 진로변경이 금지된 곳에서 변경하지 않도록 정하고 있습니다.\n\n"
            "위반 의심 차량의 번호는 [차량번호]입니다. 첨부한 증거 사진 2장을 확인하시어 검토를 요청드립니다."
        )
        llm_out_title = DraftLLMOutput(
            title=f"{raw_num} 관련 신고",
            body=clean_body,
            basis_chunk_ids=["road_traffic_act:14:5:0"],
            basis_reasons={"road_traffic_act:14:5:0": "관련 규정"},
        )
        issues_title = validate_draft(llm_out_title, draft_in, candidates)
        assert any("개인정보" in i for i in issues_title), f"validate_draft missed PII in title: {raw_num}"
        for iss in issues_title:
            assert raw_num not in iss, f"Raw PII leaked into issue message: {iss}"

    # 2. 오탐 방지 (걸리면 안 되는 입력 7종)
    safe_non_pii_samples = [
        "2026-11-09 날짜에 목격한 상황입니다.",
        "2026년 07월 27일 11시 00분에 지나가던 중이었습니다.",
        "오전 11:00 무렵에 갑자기 끼어들었습니다.",
        "도로교통법 제13조 제3항 관련 구간이었습니다.",
        "증거1.jpg 보시면 차선이 보입니다.",
        "시속 60km 구간에서 2차로로 약 150미터 주행 중이었습니다.",
    ]
    # 차량번호 12가3456은 차량번호 필터 대상이지만 개인정보(전화/주민번호) 정규식에는 걸리지 않아야 함
    assert contains_personal_info("12가3456") is False
    for s in safe_non_pii_samples:
        assert contains_personal_info(s) is False, f"False positive on contains_personal_info: {s}"
        assert is_risky_extra_note(s) is False, f"False positive on is_risky_extra_note: {s}"

    # 날짜(2026-11-09), 일시(2026년 07월 27일 11시 00분), 시각(11:00), 차량번호(12가3456), 조문(제13조 제3항), 증거1.jpg, 일반 숫자가 모두 들어간 본문이 validate_draft를 통과하는지 확인
    safe_di = DraftInput(
        violation_type="center_line",
        occurred_at="2026-07-27T11:00:00",
        location={"road_address": "서울시 강남구 테헤란로 152"},
        plate_number="12가3456",
        extra_note="2026-11-09 기준 약 100미터 구간에서 2차로 주행 중이었습니다.",
        evidence=[EvidenceScene(time_sec=1.0, file_name="증거1.jpg", source="user")],
    )
    cl_cands = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "paragraph_no": 3,
            "is_required": True,
            "content": "중앙선 우측 통행",
        }
    ]
    safe_body = (
        '2026년 07월 27일 11시 00분(2026-11-09 정리) 서울시 강남구 테헤란로 152 부근에서 있었던 상황을 신고합니다. '
        '신고자 설명: "2026-11-09 기준 약 100미터 구간에서 2차로 주행 중이었습니다."\n\n'
        "첨부한 증거1.jpg에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 이 조항은 차마가 도로 중앙의 우측 부분을 통행하도록 정하고 있습니다.\n\n"
        "위반 의심 차량의 번호는 12가3456입니다. 첨부한 증거 사진 1장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )
    safe_llm_out = DraftLLMOutput(
        title="정상 제목",
        body=safe_body,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 우측 통행 의무 규정입니다."},
    )
    safe_issues = validate_draft(safe_llm_out, safe_di, cl_cands)
    assert safe_issues == [], f"Unexpected issues on safe body: {safe_issues}"

    # 시각 '11:00'이 들어간 경우 개인정보 패턴 오류로는 걸리지 않는지 별도 확인
    time_llm_out = DraftLLMOutput(
        title="11:00 제목",
        body=safe_body.replace("11시 00분", "11:00"),
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 우측 통행 의무 규정입니다."},
    )
    time_issues = validate_draft(time_llm_out, safe_di, cl_cands)
    assert not any("개인정보" in i for i in time_issues)

