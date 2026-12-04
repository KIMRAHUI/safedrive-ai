from pathlib import Path
import re
import pytest

from app.config import settings
from app.services.draft import (
    DraftInput,
    DraftLLMOutput,
    EvidenceScene,
    build_template_draft,
    validate_draft,
)


def test_v6_prompt_contains_time_forbidden_rule():
    """(a) v6 프롬프트에 시각 금지 문구 존재."""
    prompt_path = (
        Path(__file__).resolve().parents[2]
        / "app"
        / "graph"
        / "prompts"
        / "draft_v6.md"
    )
    assert prompt_path.exists(), "draft_v6.md 파일이 존재해야 합니다."
    content = prompt_path.read_text(encoding="utf-8")
    assert "영상 시각" in content or "분:초" in content
    assert "쓰지 않습니다" in content or "가리킵니다" in content


def test_validation_fails_with_video_time():
    """(b) 시각이 있는 본문 검증 실패."""
    draft_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-02T15:03:00",
            "location": {"road_address": "[장소]"},
            "plate_number": "[차량번호]",
        },
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "paragraph_no": 3,
            "content": "차마의 운전자는 도로의 중앙이나 좌측 부분을 통행하여서는 아니 된다.",
            "is_required": True,
        }
    ]

    # 본문에 00:05 또는 00:05.0 등 시각이 포함된 경우
    body_with_time = (
        "2026년 10월 02일 15시 03분경 [장소]에서 있었던 교통법규 위반 의심 상황을 신고합니다.\n\n"
        "첨부한 영상의 00:05.0 장면에서 중앙선을 넘어 주행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 합니다.\n\n"
        "위반 의심 차량의 번호는 [차량번호]입니다. 첨부한 증거 사진 1장과 영상을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )

    output = DraftLLMOutput(
        title="[장소] 중앙선 침범 의심 신고",
        body=body_with_time,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 통행 기준 규정"},
    )

    issues = validate_draft(output, draft_input, candidates)
    assert any("영상 시각" in issue for issue in issues), f"시각 포함 검증 실패 이슈가 발생해야 함: {issues}"


def test_validation_passes_without_video_time():
    """(c) 시각이 없는 본문 통과."""
    draft_input = DraftInput(
        intake={
            "violation_type": "center_line",
            "occurred_at": "2026-10-02T15:03:00",
            "location": {"road_address": "[장소]"},
            "plate_number": "[차량번호]",
        },
        evidence=[EvidenceScene(file_name="증거1.jpg", time_sec=5.0)],
    )
    candidates = [
        {
            "chunk_id": "road_traffic_act:13:3:0",
            "citation": "도로교통법 제13조 제3항",
            "article_no": "13",
            "paragraph_no": 3,
            "content": "차마의 운전자는 도로의 중앙이나 좌측 부분을 통행하여서는 아니 된다.",
            "is_required": True,
        }
    ]

    # 본문에 영상 시각 없이 파일 이름("증거1.jpg")만 사용 (사진 모드이므로 '영상' 미포함)
    body_clean = (
        "2026년 10월 02일 15시 03분경 [장소]에서 있었던 교통법규 위반 의심 상황을 신고합니다.\n\n"
        "첨부한 증거1.jpg에서 중앙선을 넘어 진행하는 것으로 보이는 장면이 있습니다.\n\n"
        "관련 조항은 도로교통법 제13조 제3항입니다. 차마의 운전자는 도로의 중앙 우측 부분을 통행하여야 합니다.\n\n"
        "위반 의심 차량의 번호는 [차량번호]입니다. 첨부한 증거 사진 1장을 확인하시어 위반 여부를 검토해 주시기를 요청드립니다."
    )

    output = DraftLLMOutput(
        title="[장소] 중앙선 침범 의심 신고",
        body=body_clean,
        basis_chunk_ids=["road_traffic_act:13:3:0"],
        basis_reasons={"road_traffic_act:13:3:0": "중앙선 통행 기준 규정"},
    )

    issues = validate_draft(output, draft_input, candidates)
    time_issues = [i for i in issues if "영상 시각" in i]
    assert len(time_issues) == 0, f"시각 관련 이슈가 없어야 함: {time_issues}"
    assert len(issues) == 0, f"모든 검증을 통과해야 함: {issues}"


def test_template_draft_contains_no_video_time():
    """(d) 정해진 틀 초안에 시각 없음."""
    draft_input = DraftInput(
        intake={
            "violation_type": "lane_change",
            "occurred_at": "2026-10-02T15:03:00",
            "location": {"road_address": "[장소]"},
            "plate_number": "[차량번호]",
        },
        evidence=[
            EvidenceScene(file_name="증거1.jpg", time_sec=4.5),
            EvidenceScene(file_name="증거2.jpg", time_sec=6.2),
        ],
        observation={
            "start_time": "00:04",
            "end_time": "00:07",
            "lane_marking": "white_solid",
            "rationale": "차선 변경",
        },
    )
    candidates = [
        {
            "chunk_id": "road_traffic_act:14:5:0",
            "citation": "도로교통법 제14조 제5항",
            "article_no": "14",
            "paragraph_no": 5,
            "content": "차마의 운전자는 안전표지가 설치되어 특별히 진로 변경이 금지된 곳에서는 차마의 진로를 변경하여서는 아니 된다.",
            "is_required": True,
        }
    ]

    out = build_template_draft(draft_input, candidates)
    time_pattern = re.compile(r"\d{1,2}:\d{2}(?:\.\d+)?")
    matches = time_pattern.findall(out.body)
    assert len(matches) == 0, f"정해진 틀 본문에 영상 시각이 없어야 함: {matches}"
    assert "증거1.jpg, 증거2.jpg" in out.body

    # validate_draft 로도 통과 확인
    issues = validate_draft(out, draft_input, candidates)
    assert len(issues) == 0, f"정해진 틀 초안은 validate_draft를 통과해야 함: {issues}"


def test_draft_prompt_version_constant_is_v6():
    """(e) 프롬프트 버전 상수가 v6 또는 최신 v7."""
    assert settings.DRAFT_PROMPT_VERSION in ("v6", "v7")
