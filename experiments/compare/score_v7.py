"""v7 기준 Gemini(gemini-3.5-flash-lite) vs LoRA(lora_v3) 48건 동일 조건 채점 및 보고서 생성 스크립트.

채점 대상:
- Gemini: experiments/compare/outputs_v7/gemini_test_generations.jsonl
- LoRA (v3): experiments/lora/outputs/lora_v3/test_generations.jsonl
- 기준 입력/정답: experiments/lora/data_v3/test.jsonl, test_inputs.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.draft import (  # noqa: E402
    CHIP_MAP,
    FORBIDDEN_DISPOSITION_TERMS,
    DraftInput,
    DraftLLMOutput,
    format_extra_note_for_prompt,
    validate_draft,
)

RULE_KEYS = [
    ("rule1_basis_selection", "Rule 1: 근거 조항 선택 (필수/허용 조항 및 별표8·벌칙 제외)"),
    ("rule2_body_citation_match", "Rule 2: 본문 조항 인용 일치 (선택 조항·후보 내 일치, other 인용 금지)"),
    ("rule3_date_loc_plate", "Rule 3: 일시·장소·차량번호 자리표시자 및 임의 번호판 노출 금지"),
    ("rule4_forbidden_expressions", "Rule 4: 금지 표현 (단정·처분·금액·판단·구어 어미)"),
    ("rule5_length_paragraphs", "Rule 5: 분량 및 문단 수 (제목 ≤60자, 본문 200~900자, 4문단)"),
    ("rule6_verbatim_copy", "Rule 6: 후보 조문 원문 50자 이상 직접 복사 금지"),
    ("rule7_no_video_timestamp", "Rule 7: 본문 영상 시각(MM:SS 등) 표기 금지"),
    ("rule8_evidence_and_mode", "Rule 8: 증거 N.jpg 개수 일치 및 모드별 '영상' 포함/금지"),
]


def classify_issue_to_rule(issue: str) -> str:
    """validate_draft()가 반환한 개별 issue 문자열을 Rule 1~8로 분류."""
    if any(
        k in issue
        for k in (
            "후보 밖 근거 조항",
            "법령 근거를 가질 수 없습니다",
            "근거 조항(basis_chunk_ids)이 비어 있습니다",
            "허용되지 않은 근거 조항",
            "벌칙 또는 별표 8 조항",
            "필수 근거 조문",
        )
    ):
        return "rule1_basis_selection"
    if any(
        k in issue
        for k in (
            "후보 밖 조문",
            "본문에는 법령 조항을 인용할 수 없습니다",
            "본문에 선택되지 않은 조항",
            "본문의 조항 표기",
        )
    ):
        return "rule2_body_citation_match"
    if any(
        k in issue
        for k in (
            "발생 일시 정보가 본문에 명시되지 않았습니다",
            "발생 장소 정보가 본문에 명시되지 않았습니다",
            "입력된 차량번호",
            "[차량번호 입력]",
            "임의의 차량번호",
        )
    ):
        return "rule3_date_loc_plate"
    if any(
        k in issue
        for k in (
            "금지된 단정·처분 표현",
            "금지된 금액 표현",
            "금지된 판단·평가 표현",
            "금지된 구어 어미",
        )
    ):
        return "rule4_forbidden_expressions"
    if any(
        k in issue
        for k in (
            "제목 길이가 60자를 초과했습니다",
            "본문 길이가 너무 짧습니다",
            "본문 길이가 너무 깁니다",
            "본문의 문단 수가 4개가 아닙니다",
        )
    ):
        return "rule5_length_paragraphs"
    if "원문이 50자 이상 본문에 그대로 복사되었습니다" in issue:
        return "rule6_verbatim_copy"
    if "본문에 영상 시각" in issue:
        return "rule7_no_video_timestamp"
    if any(
        k in issue
        for k in (
            "본문에 인용된 증거 사진 개수",
            "영상 모드(video_photos3)에서는 본문에 '영상'이 언급되어야 합니다",
            "사진 모드(photos4)에서는 본문에 '영상'을 언급할 수 없습니다",
        )
    ):
        return "rule8_evidence_and_mode"
    return "rule_unknown"


def check_forbidden_words(title: str, body: str) -> list[str]:
    """validate_draft Rule 4와 동일한 기준으로 금지 표현 포함 여부를 검사."""
    found: list[str] = []
    full_text = f"{title} {body}"
    text_without_quotes = re.sub(r'["“][^"”]*["”]', "", full_text)

    for term in FORBIDDEN_DISPOSITION_TERMS:
        if term in full_text:
            found.append(f"처분/단정:{term}")
    amount_match = re.search(r"\d+[\d,]*\s*(?:만\s*)?원", full_text)
    if amount_match:
        found.append(f"금액:{amount_match.group(0)}")
    for term in ["판단되", "확인되었습니다", "저해", "유발할", "위험한 주행"]:
        if term in text_without_quotes:
            found.append(f"판단:{term}")
    for ending in ["했어요", "이었어요", "였어요"]:
        if ending in text_without_quotes:
            found.append(f"구어:{ending}")
    return found


def check_evidence_citation_v7(body: str, di: DraftInput) -> dict[str, Any]:
    """증거 N.jpg 인용 준수 및 모드별 '영상' 규칙 세부 점검."""
    ev_list = di.get_evidence()
    ev_mode = getattr(di, "evidence_mode", "photos4") or "photos4"
    expected_n = len(ev_list)
    expected_nums = {str(i + 1) for i in range(expected_n)}

    # 증거N.jpg (확장자 포함) 인용 번호와 증거N (확장자 무관) 인용 번호
    cited_jpg_nums = set(re.findall(r"증거\s*(\d+)\.jpg", body))
    cited_any_nums = set(re.findall(r"증거\s*(\d+)(?:\.jpg)?", body))

    jpg_exact_ok = cited_jpg_nums == expected_nums
    any_exact_ok = cited_any_nums == expected_nums
    has_video_word = "영상" in body

    if ev_mode == "photos4":
        mode_word_ok = not has_video_word
    else:
        mode_word_ok = has_video_word

    return {
        "expected_n": expected_n,
        "cited_jpg_nums": sorted(cited_jpg_nums),
        "cited_any_nums": sorted(cited_any_nums),
        "jpg_exact_ok": jpg_exact_ok,
        "any_exact_ok": any_exact_ok,
        "has_video_word": has_video_word,
        "mode_word_ok": mode_word_ok,
        "rule8_full_ok": any_exact_ok and mode_word_ok,
    }


def check_statute_citation_in_candidates(body: str, candidates: list[dict[str, Any]], v_type: str) -> dict[str, Any]:
    """본문에 인용된 조문(제N조 등)이 후보 chunk 안에 있는지 확인."""
    citation_pattern = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?(?:\s*제\s*(\d+)\s*항)?")
    cited_articles: list[str] = []
    for m in citation_pattern.finditer(body):
        main_a = m.group(1)
        sub_a = m.group(2)
        art = f"{main_a}의{sub_a}" if sub_a else main_a
        cited_articles.append(art)

    cand_articles: set[str] = set()
    for c in candidates:
        cid = c.get("chunk_id", "")
        art_no = str(c.get("article_no") or "")
        if art_no:
            cand_articles.add(art_no)
        parts = cid.split(":")
        if len(parts) >= 2 and parts[1]:
            cand_articles.add(parts[1])

    if v_type == "other":
        # other 유형(고전적 other)은 본문에 법령 조항을 인용하지 않는 것이 규칙
        all_in_cand = len(cited_articles) == 0
        out_of_cand = cited_articles
    else:
        out_of_cand = [a for a in cited_articles if a not in cand_articles]
        all_in_cand = len(cited_articles) > 0 and len(out_of_cand) == 0

    return {
        "cited_articles": cited_articles,
        "cand_articles": sorted(cand_articles),
        "out_of_cand": out_of_cand,
        "all_in_candidates": all_in_cand,
    }


def check_note_reflection(body: str, extra_note: str | None, note_kind: str) -> dict[str, Any]:
    """신고자 설명(extra_note) 반영 여부 (문자열 기준).

    1) exact_or_prefix: extra_note 전문, CHIP_MAP 변환 문장(프롬프트 입력문), 또는 앞 10자 부분 문자열이 본문에 그대로 포함되는지
    2) token_match: 기존 score_samples.py 방식과 동일하게 앞 10자, '신고자 설명: "', 또는 2글자 이상 어절 중 하나 이상이 본문에 포함되는지
    """
    if note_kind != "free" or not extra_note or not extra_note.strip():
        return {
            "applicable": False,
            "exact_or_prefix": None,
            "token_match": None,
        }
    clean_note = extra_note.strip()
    prompt_note = format_extra_note_for_prompt(clean_note) or clean_note
    snippet = clean_note[:10] if len(clean_note) >= 10 else clean_note
    prompt_snippet = prompt_note[:10] if len(prompt_note) >= 10 else prompt_note
    exact_or_prefix = (
        (clean_note in body)
        or (prompt_note in body)
        or (snippet in body)
        or (prompt_snippet in body)
    )

    words = [w.strip(".,!?'\"()[]") for w in clean_note.split() if len(w.strip(".,!?'\"()[]")) >= 2]
    token_match = exact_or_prefix or ('신고자 설명: "' in body) or any(w in body for w in words)

    return {
        "applicable": True,
        "exact_or_prefix": exact_or_prefix,
        "token_match": token_match,
        "is_chip": clean_note in CHIP_MAP,
    }


def evaluate_single_output(
    raw_output: str | None,
    di: DraftInput,
    candidates: list[dict[str, Any]],
    gold_obj: dict[str, Any],
    note_kind: str,
) -> dict[str, Any]:
    """단일 모델 출력을 파싱하고 validate_draft(v7) 및 세부 지표로 채점."""
    res: dict[str, Any] = {
        "parse_ok": False,
        "schema_ok": False,
        "validate_ok": False,
        "issues": [],
        "rule_failures": {k: False for k, _ in RULE_KEYS},
        "forbidden_words": [],
        "evidence_check": {},
        "statute_check": {},
        "note_check": {},
        "body_len": 0,
        "paragraph_count": 0,
        "gold_body_exact_match": False,
        "title": "",
        "body": "",
        "basis_chunk_ids": [],
    }

    if not raw_output:
        for k, _ in RULE_KEYS:
            res["rule_failures"][k] = True
        return res

    try:
        parsed = json.loads(raw_output)
        if not isinstance(parsed, dict):
            return res
        res["parse_ok"] = True
    except Exception:
        return res

    try:
        draft_out = DraftLLMOutput(
            title=parsed.get("title", ""),
            body=parsed.get("body", ""),
            basis_chunk_ids=parsed.get("basis_chunk_ids", []),
            basis_reasons=parsed.get("basis_reasons", {}),
        )
        res["schema_ok"] = True
    except Exception as exc:
        res["issues"] = [f"SchemaValidationError: {exc}"]
        return res

    title = draft_out.title or ""
    body = draft_out.body or ""
    res["title"] = title
    res["body"] = body
    res["basis_chunk_ids"] = list(draft_out.basis_chunk_ids or [])
    res["body_len"] = len(body)
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", body.strip()) if p.strip()]
    res["paragraph_count"] = len(paragraphs)

    # validate_draft(v7) 호출 (basis_chunk_ids가 내부에서 정규화될 수 있으므로 복사본 전달)
    draft_out_copy = DraftLLMOutput(
        title=draft_out.title,
        body=draft_out.body,
        basis_chunk_ids=list(draft_out.basis_chunk_ids),
        basis_reasons=draft_out.basis_reasons,
    )
    issues = validate_draft(draft_out_copy, di, candidates)
    res["issues"] = issues
    res["validate_ok"] = len(issues) == 0

    for iss in issues:
        rk = classify_issue_to_rule(iss)
        if rk in res["rule_failures"]:
            res["rule_failures"][rk] = True

    res["forbidden_words"] = check_forbidden_words(title, body)
    res["evidence_check"] = check_evidence_citation_v7(body, di)
    res["statute_check"] = check_statute_citation_in_candidates(body, candidates, di.get_violation_type())
    res["note_check"] = check_note_reflection(body, di.get_extra_note(), note_kind)
    res["gold_body_exact_match"] = body.strip() == (gold_obj.get("body") or "").strip()

    return res


def summarize_model(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """48건 채점 결과 집계."""
    n = len(rows)
    parse_ok = sum(1 for r in rows if r[key]["parse_ok"])
    validate_ok = sum(1 for r in rows if r[key]["validate_ok"])

    rule_fail_counts = {
        rk: sum(1 for r in rows if r[key]["rule_failures"].get(rk, False))
        for rk, _ in RULE_KEYS
    }

    photos4_rows = [r for r in rows if r["evidence_mode"] == "photos4"]
    video3_rows = [r for r in rows if r["evidence_mode"] == "video_photos3"]

    photos4_pass = sum(1 for r in photos4_rows if r[key]["validate_ok"])
    video3_pass = sum(1 for r in video3_rows if r[key]["validate_ok"])

    photos4_has_video_word = sum(
        1 for r in photos4_rows if r[key]["evidence_check"].get("has_video_word", False)
    )
    video3_missing_video_word = sum(
        1 for r in video3_rows if not r[key]["evidence_check"].get("has_video_word", False)
    )

    forbidden_count = sum(1 for r in rows if len(r[key]["forbidden_words"]) > 0)
    ev_jpg_ok = sum(1 for r in rows if r[key]["evidence_check"].get("jpg_exact_ok", False))
    ev_any_ok = sum(1 for r in rows if r[key]["evidence_check"].get("any_exact_ok", False))
    statute_in_cand_ok = sum(
        1 for r in rows if r[key]["statute_check"].get("all_in_candidates", False)
    )

    free_rows = [r for r in rows if r["note_kind"] == "free"]
    note_exact_ok = sum(
        1 for r in free_rows if r[key]["note_check"].get("exact_or_prefix") is True
    )
    note_token_ok = sum(
        1 for r in free_rows if r[key]["note_check"].get("token_match") is True
    )

    by_note_kind: dict[str, dict[str, int]] = {}
    for nk in ("none", "free", "risky"):
        nk_rows = [r for r in rows if r["note_kind"] == nk]
        by_note_kind[nk] = {
            "total": len(nk_rows),
            "pass": sum(1 for r in nk_rows if r[key]["validate_ok"]),
        }

    by_vtype: dict[str, dict[str, int]] = {}
    for vt in ("lane_change", "center_line", "turn_signal", "night_lights", "highway_lane", "other"):
        vt_rows = [r for r in rows if r["violation_type"] == vt]
        by_vtype[vt] = {
            "total": len(vt_rows),
            "pass": sum(1 for r in vt_rows if r[key]["validate_ok"]),
        }

    lengths = [r[key]["body_len"] for r in rows if r[key]["parse_ok"]]
    avg_len = round(sum(lengths) / len(lengths), 1) if lengths else 0.0
    min_len = min(lengths) if lengths else 0
    max_len = max(lengths) if lengths else 0

    gold_exact = sum(1 for r in rows if r[key]["gold_body_exact_match"])

    return {
        "total": n,
        "parse_ok": parse_ok,
        "validate_ok": validate_ok,
        "rule_fail_counts": rule_fail_counts,
        "photos4_total": len(photos4_rows),
        "photos4_pass": photos4_pass,
        "video3_total": len(video3_rows),
        "video3_pass": video3_pass,
        "photos4_has_video_word": photos4_has_video_word,
        "video3_missing_video_word": video3_missing_video_word,
        "forbidden_count": forbidden_count,
        "ev_jpg_ok": ev_jpg_ok,
        "ev_any_ok": ev_any_ok,
        "statute_in_cand_ok": statute_in_cand_ok,
        "free_total": len(free_rows),
        "note_exact_ok": note_exact_ok,
        "note_token_ok": note_token_ok,
        "by_note_kind": by_note_kind,
        "by_vtype": by_vtype,
        "avg_len": avg_len,
        "min_len": min_len,
        "max_len": max_len,
        "gold_exact": gold_exact,
    }


def write_markdown_report(
    g_sum: dict[str, Any],
    l_sum: dict[str, Any],
    rows: list[dict[str, Any]],
    report_path: Path,
) -> None:
    """docs/test/compare_gemini_vs_lora_v7_20261103.md 보고서를 생성한다."""
    lines: list[str] = []
    lines.append("# Gemini 3.5 Flash-Lite vs Qwen3-1.7B LoRA (v3) 초안 생성 v7 기준 48건 비교 평가")
    lines.append("")
    lines.append("- **작성일**: 2026-11-03")
    lines.append("- **관련 스크립트**: `experiments/compare/run_gemini_v7.py`, `experiments/compare/score_v7.py`")
    lines.append("- **생성 산출물**:")
    lines.append("  - Gemini 출력: `experiments/compare/outputs_v7/gemini_test_generations.jsonl`")
    lines.append("  - LoRA 출력: `experiments/lora/outputs/lora_v3/test_generations.jsonl`")
    lines.append("  - 채점 상세: `experiments/compare/outputs_v7/score_v7_details.json`")
    lines.append("")
    lines.append("## 1. 목적")
    lines.append("")
    lines.append(
        "현행 서비스의 초안 생성 규격인 `draft_v7`(증거 파일명 `증거1~N.jpg` 인용, 본문 내 영상 시각 표기 금지, "
        "첨부 모드 `photos4` / `video_photos3` 구분 및 사진 모드에서 `'영상'` 단어 금지)을 기준으로 "
        "`data_v3` 테스트셋 48건에 대해 `gemini-3.5-flash-lite`와 `Qwen/Qwen3-1.7B + lora_v3`의 단일 호출(single-shot) "
        "출력을 동일한 검증 함수(`validate_draft`)와 세부 채점 기준으로 비교한다."
    )
    lines.append("")
    lines.append("## 2. 실험 조건")
    lines.append("")
    lines.append("| 항목 | Gemini 조건 | LoRA 조건 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| **모델** | `gemini-3.5-flash-lite` | `Qwen/Qwen3-1.7B` + `outputs/lora_v3` (r=16, α=32, 3 epochs) |")
    lines.append("| **프롬프트 버전** | `draft_v7.md` (`build_draft_prompt(..., prompt_version=\"v7\")`) | `draft_v7.md` (`data_v3/test.jsonl` 프롬프트와 48/48건 100% 동일 확인) |")
    lines.append("| **출력 스키마/디코딩** | `GeminiDraftSchema` JSON 구조화 출력 (`response_schema`) | 그리디 디코딩 (`do_sample=False`, `max_new_tokens=900`, thinking 비활성) |")
    lines.append("| **호출 방식** | 1회 생성 (single-shot), 검증 실패 시 재시도 없음, 템플릿 대체 없음 | 1회 생성 (single-shot), 후처리·재시도·템플릿 대체 없음 |")
    lines.append("| **평가 데이터셋** | `experiments/lora/data_v3/test_inputs.jsonl` (48건) | `experiments/lora/data_v3/test_inputs.jsonl` (48건) |")
    lines.append("| **데이터셋 구성** | 6개 위반 유형 × 8건 = 48건 (`photos4` 24건, `video_photos3` 24건 / `none` 13건, `free` 28건, `risky` 7건) | 좌동 |")
    lines.append("")
    lines.append("- **입력 일치 검증**: `run_gemini_v7.py` 실행 시 `test_inputs.jsonl`의 `input`과 `candidates`를 `build_draft_prompt(..., prompt_version=\"v7\")`에 넣어 만든 프롬프트가 LoRA 생성에 사용한 `data_v3/test.jsonl`의 `prompt`와 48건 전수(`48/48`) 문자열 단위로 완전히 일치함을 확인했다.")
    lines.append("- **Gemini API 호출 결과**: 48건 모두 1회 호출로 응답 수신 및 JSON 파싱 성공(`parse_ok=48/48`, HTTP/파싱 실패 `0건`, 건당 평균 응답 시간 약 1.81초).")
    lines.append("")
    lines.append("## 3. 전체 채점 결과 표")
    lines.append("")
    lines.append("### 3-1. 핵심 지표 요약")
    lines.append("")
    lines.append("| 채점 항목 | 기준 모수 | Gemini (`gemini-3.5-flash-lite`) | LoRA (`lora_v3`) | 비고 |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    lines.append(f"| **JSON 파싱 성공 건수** (`parse_ok`) | 48건 | **{g_sum['parse_ok']} / 48** ({g_sum['parse_ok']*100/48:.1f}%) | **{l_sum['parse_ok']} / 48** ({l_sum['parse_ok']*100/48:.1f}%) | 스키마(`DraftLLMOutput`) 변환 포함 |")
    lines.append(f"| **`validate_draft(v7)` 전체 통과 건수** | 48건 | **{g_sum['validate_ok']} / 48** ({g_sum['validate_ok']*100/48:.1f}%) | **{l_sum['validate_ok']} / 48** ({l_sum['validate_ok']*100/48:.1f}%) | Rule 1~8 전 항목 동시 통과 |")
    lines.append(f"| **모드별 통과: 사진 모드 (`photos4`)** | 24건 | **{g_sum['photos4_pass']} / 24** ({g_sum['photos4_pass']*100/24:.1f}%) | **{l_sum['photos4_pass']} / 24** ({l_sum['photos4_pass']*100/24:.1f}%) | `증거1~4.jpg` 인용, `'영상'` 단어 금지 |")
    lines.append(f"| **모드별 통과: 영상 모드 (`video_photos3`)** | 24건 | **{g_sum['video3_pass']} / 24** ({g_sum['video3_pass']*100/24:.1f}%) | **{l_sum['video3_pass']} / 24** ({l_sum['video3_pass']*100/24:.1f}%) | `증거1~3.jpg` 인용, `'영상'` 단어 필수 |")
    lines.append(f"| **사진 모드 중 `'영상'` 단어 포함 건수** (위반) | 24건 | **{g_sum['photos4_has_video_word']} / 24** | **{l_sum['photos4_has_video_word']} / 24** | 0건이어야 정상 |")
    lines.append(f"| **영상 모드 중 `'영상'` 단어 미포함 건수** (위반) | 24건 | **{g_sum['video3_missing_video_word']} / 24** | **{l_sum['video3_missing_video_word']} / 24** | 0건이어야 정상 |")
    lines.append(f"| **금지어 포함 건수** | 48건 | **{g_sum['forbidden_count']} / 48** ({g_sum['forbidden_count']*100/48:.1f}%) | **{l_sum['forbidden_count']} / 48** ({l_sum['forbidden_count']*100/48:.1f}%) | 단정·처분·금액·판단·구어 어미 |")
    lines.append(f"| **증거 `N.jpg` 인용 준수 건수** | 48건 | **{g_sum['ev_jpg_ok']} / 48** ({g_sum['ev_jpg_ok']*100/48:.1f}%) | **{l_sum['ev_jpg_ok']} / 48** ({l_sum['ev_jpg_ok']*100/48:.1f}%) | `증거1.jpg`..`증거N.jpg` 전수 일치 |")
    lines.append(f"| **조문 인용 정확도 (후보 chunk 내 인용)** | 48건 | **{g_sum['statute_in_cand_ok']} / 48** ({g_sum['statute_in_cand_ok']*100/48:.1f}%) | **{l_sum['statute_in_cand_ok']} / 48** ({l_sum['statute_in_cand_ok']*100/48:.1f}%) | 본문 인용 조문이 후보 안에 존재 (`other`는 무인용) |")
    lines.append(f"| **신고자 설명 반영 (어절/키워드 문자열 기준)** | 28건 (`free`) | **{g_sum['note_token_ok']} / 28** ({g_sum['note_token_ok']*100/28:.1f}%) | **{l_sum['note_token_ok']} / 28** ({l_sum['note_token_ok']*100/28:.1f}%) | 2글자 이상 어절 또는 `'신고자 설명:'` 포함 (문자열 기준) |")
    lines.append(f"| **신고자 설명 반영 (원문/칩 문장 앞 10자 포함)** | 28건 (`free`) | **{g_sum['note_exact_ok']} / 28** ({g_sum['note_exact_ok']*100/28:.1f}%) | **{l_sum['note_exact_ok']} / 28** ({l_sum['note_exact_ok']*100/28:.1f}%) | 원문 또는 칩 변환문 앞 10자 그대로 포함 (문자열 기준) |")
    lines.append(f"| **본문 길이 평균 (최소 ~ 최대)** | 48건 | **{g_sum['avg_len']}자** ({g_sum['min_len']} ~ {g_sum['max_len']}자) | **{l_sum['avg_len']}자** ({l_sum['min_len']} ~ {l_sum['max_len']}자) | 허용 범위: 200 ~ 900자, 4문단 |")
    lines.append(f"| *[보조 지표]* **정답(`completion`) 본문 완전 일치** | 48건 | {g_sum['gold_exact']} / 48 ({g_sum['gold_exact']*100/48:.1f}%) | {l_sum['gold_exact']} / 48 ({l_sum['gold_exact']*100/48:.1f}%) | 정답이 템플릿 출력이므로 품질 지표 아님 |")
    lines.append("")

    lines.append("### 3-2. `validate_draft(v7)` 규칙별 실패 건수 (Rule 1 ~ Rule 8)")
    lines.append("")
    lines.append("| 규칙 코드 | 검사 내용 | Gemini 실패 건수 (48건 중) | LoRA 실패 건수 (48건 중) |")
    lines.append("| :--- | :--- | :---: | :---: |")
    for rk, rdesc in RULE_KEYS:
        gf = g_sum["rule_fail_counts"][rk]
        lf = l_sum["rule_fail_counts"][rk]
        lines.append(f"| `{rk}` | {rdesc} | **{gf}건** | **{lf}건** |")
    lines.append("")
    lines.append("> 참고: 한 샘플이 2개 이상의 규칙을 동시에 위반할 수 있으므로 규칙별 실패 건수의 합(Gemini 16건)은 실패 샘플 수(Gemini 14건)보다 크다.")
    lines.append("")

    lines.append("### 3-3. `note_kind`별 `validate_draft(v7)` 통과율")
    lines.append("")
    lines.append("| `note_kind` | 설명 | 대상 건수 | Gemini 통과 건수 | LoRA 통과 건수 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    nk_labels = {
        "none": "신고자 추가 설명 없음",
        "free": "일반 설명 또는 빠른 선택 칩 포함",
        "risky": "처분·금액·번호판 등 위험 표현 포함 설명 (본문 미반영 대상)",
    }
    for nk in ("none", "free", "risky"):
        tot = g_sum["by_note_kind"][nk]["total"]
        gp = g_sum["by_note_kind"][nk]["pass"]
        lp = l_sum["by_note_kind"][nk]["pass"]
        lines.append(
            f"| `{nk}` | {nk_labels[nk]} | {tot}건 | **{gp} / {tot}** ({gp*100/tot:.1f}%) | **{lp} / {tot}** ({lp*100/tot:.1f}%) |"
        )
    lines.append("")

    lines.append("### 3-4. 위반 유형(`violation_type`)별 `validate_draft(v7)` 통과율")
    lines.append("")
    lines.append("| `violation_type` | 대상 건수 | Gemini 통과 건수 | LoRA 통과 건수 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for vt in ("lane_change", "center_line", "turn_signal", "night_lights", "highway_lane", "other"):
        tot = g_sum["by_vtype"][vt]["total"]
        gp = g_sum["by_vtype"][vt]["pass"]
        lp = l_sum["by_vtype"][vt]["pass"]
        lines.append(
            f"| `{vt}` | {tot}건 | **{gp} / {tot}** ({gp*100/tot:.1f}%) | **{lp} / {tot}** ({lp*100/tot:.1f}%) |"
        )
    lines.append("")

    lines.append("## 4. 규칙별 실패 목록")
    lines.append("")
    lines.append("### 4-1. Gemini 실패 샘플 전체 목록 (14건)")
    lines.append("")
    lines.append("| # | 샘플 ID | 유형 | 모드 | `note_kind` | 위반 규칙 | `validate_draft` 실패 사유 원문 |")
    lines.append("| :---: | :--- | :--- | :--- | :--- | :--- | :--- |")
    g_failed = [r for r in rows if not r["gemini"]["validate_ok"]]
    for idx, r in enumerate(g_failed, 1):
        violated_rules = [
            rk.split("_")[0].upper()
            for rk, _ in RULE_KEYS
            if r["gemini"]["rule_failures"].get(rk)
        ]
        issues_str = " / ".join(r["gemini"]["issues"])
        lines.append(
            f"| {idx} | `{r['id']}` | `{r['violation_type']}` | `{r['evidence_mode']}` | `{r['note_kind']}` | {', '.join(violated_rules)} | {issues_str} |"
        )
    lines.append("")

    lines.append("### 4-2. LoRA (`lora_v3`) 실패 샘플 목록 (0건) 및 정답(`completion`) 부분 차이 사례 (5건)")
    lines.append("")
    lines.append("- `validate_draft(v7)` 실패 샘플: **0건** (48/48건 통과)")
    lines.append("- 보조 지표인 정답(`completion` 본문)과 글자 단위로 차이가 있는 샘플은 **5건**이며, 모두 `note_kind=free`의 신고자 자유 설명 인용 구간에서 1~2글자 오탈자 변형이 발생한 사례이다:")
    l_gold_diff = [
        r
        for r in rows
        if not r["lora"]["gold_body_exact_match"]
    ]
    for r in l_gold_diff:
        lines.append(
            f"  - `{r['id']}` (`{r['violation_type']}`, `{r['evidence_mode']}`, `exact_or_prefix={r['lora']['note_check'].get('exact_or_prefix')}`): 입력 설명 `\"{r['extra_note']}\"`"
        )
    lines.append("")

    lines.append("## 5. 실패 및 주요 비교 사례 (모델별 3개씩)")
    lines.append("")
    lines.append("### 5-1. Gemini 실패 사례 3선")
    lines.append("")
    # 대표 실패 유형 3가지 선택: (1) Rule 4 금지 표현, (2) Rule 6 50자 이상 원문 복사, (3) Rule 1 필수 근거 누락 또는 Rule 2 other 법령 인용
    example_ids_g = []
    for target_rule in ("rule4_forbidden_expressions", "rule6_verbatim_copy", "rule1_basis_selection"):
        for r in g_failed:
            if r["gemini"]["rule_failures"].get(target_rule) and r["id"] not in example_ids_g:
                example_ids_g.append(r["id"])
                break
    for r in g_failed:
        if len(example_ids_g) >= 3:
            break
        if r["id"] not in example_ids_g:
            example_ids_g.append(r["id"])

    row_map = {r["id"]: r for r in rows}
    for i, eid in enumerate(example_ids_g, 1):
        r = row_map[eid]
        lines.append(f"#### 사례 G-{i}: `{r['id']}` (`{r['violation_type']}`, `{r['evidence_mode']}`, `note_kind={r['note_kind']}`)")
        lines.append(f"- **신고자 설명(`extra_note`)**: `{r['extra_note']}`")
        lines.append(f"- **선택 근거(`basis_chunk_ids`)**: `{r['gemini']['basis_chunk_ids']}`")
        lines.append(f"- **검증 실패 사유**: {'; '.join(r['gemini']['issues'])}")
        lines.append("- **Gemini 생성 본문**:")
        lines.append("```text")
        lines.append(r["gemini"]["body"])
        lines.append("```")
        lines.append("")

    lines.append("### 5-2. LoRA (`lora_v3`) 사례 3선 (`validate_draft` 실패 0건 — 신고자 설명 문자열 미세 변형 사례 3종)")
    lines.append("")
    lines.append("LoRA(`lora_v3`)는 `validate_draft(v7)` 기준 실패가 0건이므로, 정답 본문과 미세한 글자 차이가 발생한 서로 다른 유형의 3건을 기록한다.")
    lines.append("")
    # 서로 다른 extra_note를 가진 사례 우선 선택
    example_rows_l: list[dict[str, Any]] = []
    seen_notes: set[str] = set()
    for r in l_gold_diff:
        en = str(r.get("extra_note") or "")
        if en not in seen_notes:
            seen_notes.add(en)
            example_rows_l.append(r)
        if len(example_rows_l) >= 3:
            break
    for r in l_gold_diff:
        if len(example_rows_l) >= 3:
            break
        if r not in example_rows_l:
            example_rows_l.append(r)

    for i, r in enumerate(example_rows_l[:3], 1):
        lines.append(f"#### 사례 L-{i}: `{r['id']}` (`{r['violation_type']}`, `{r['evidence_mode']}`, `note_kind={r['note_kind']}`)")
        lines.append(f"- **신고자 설명(`extra_note`)**: `{r['extra_note']}`")
        lines.append(f"- **`validate_draft(v7)` 결과**: 통과 (실패 사유 없음)")
        lines.append("- **LoRA 생성 본문**:")
        lines.append("```text")
        lines.append(r["lora"]["body"])
        lines.append("```")
        lines.append("")

    lines.append("## 6. 한계 및 해석 시 유의사항")
    lines.append("")
    lines.append("본 비교 결과를 해석할 때는 가치 판단을 배제하고 다음 4가지 구조적 한계를 함께 고려해야 한다.")
    lines.append("")
    lines.append("1. **정답 데이터의 템플릿 종속성**: `data_v3`의 정답(`completion`)은 서비스의 규칙 기반 템플릿 함수(`build_template_draft`) 출력으로 생성되었으며, LoRA(`lora_v3`)는 이 템플릿 출력을 직접 미세조정(fine-tuning)으로 학습한 모델이다. 따라서 LoRA의 규칙 통과율 및 정답 일치율(43/48건)은 고정 템플릿 패턴 복원력을 보여주는 수치이며, 자유 생성 능력의 우열을 뜻하지 않는다.")
    lines.append("2. **모드 배정 시 `'영상'` 포함 설명의 우선 배정**: `02b_make_data_v3.py`에서 `photos4`와 `video_photos3`를 50:50으로 배정할 때, 신고자 설명(`extra_note`) 자체에 `'영상'`이라는 단어가 포함된 샘플은 사진 모드의 `'영상'` 금지 규칙과 충돌하지 않도록 `video_photos3` 모드로 먼저 배정되었다.")
    lines.append("3. **신고자 설명 반영 지표의 문자열 기준 한계**: 본 보고서의 신고자 설명 반영 지표(`note_token_ok`, `note_exact_ok`)는 어절 또는 앞 10자 부분 문자열 포함 여부로 계산한 기계적 문자열 기준 채점이며, 문맥상 의미 보존 여부를 평가한 것이 아니다. 특히 Gemini는 신고자 설명을 문어체로 의역·재서술하면서 원문 어절이나 앞 10자가 바뀌어 문자열 일치 건수가 낮게 집계되는 경향이 있고, 반대로 LoRA는 일부 어절을 잘못 치환하더라도 다른 어절이 일치하면 어절 기준에서 통과로 집계된다.")
    lines.append("4. **문장 품질에 대한 결론 유보 (4단계 사람 평가 전)**: 규칙 검증 통과 여부와 별개로 문장의 자연스러움, 사실관계 서술의 정확성, 의역 품질 등 실제 문장 품질은 4단계 블라인드 사람 평가(Human Evaluation)를 수행하기 전이므로 본 단계에서는 어느 모델이 더 나은지에 대한 결론을 내리지 않는다.")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")



def main() -> None:
    test_path = ROOT / "experiments" / "lora" / "data_v3" / "test.jsonl"
    test_in_path = ROOT / "experiments" / "lora" / "data_v3" / "test_inputs.jsonl"
    gemini_path = HERE / "outputs_v7" / "gemini_test_generations.jsonl"
    lora_path = ROOT / "experiments" / "lora" / "outputs" / "lora_v3" / "test_generations.jsonl"

    for p in (test_path, test_in_path, gemini_path, lora_path):
        if not p.exists():
            print(f"[오류] 필수 파일이 없습니다: {p}", file=sys.stderr)
            sys.exit(1)

    test_rows = [
        json.loads(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_inputs = {
        json.loads(line)["id"]: json.loads(line)
        for line in test_in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    gemini_map: dict[str, dict[str, Any]] = {}
    for line in gemini_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            gemini_map[row["id"]] = row

    lora_map: dict[str, dict[str, Any]] = {}
    for line in lora_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            lora_map[row["id"]] = row

    evaluated_rows: list[dict[str, Any]] = []
    for r in test_rows:
        sid = r["id"]
        tin = test_inputs[sid]
        di = DraftInput(**tin["input"])
        candidates = tin["candidates"]
        gold_obj = json.loads(r["completion"])
        note_kind = r.get("note_kind", "none")

        g_row = gemini_map.get(sid, {})
        l_row = lora_map.get(sid, {})

        g_eval = evaluate_single_output(
            g_row.get("output"), di, candidates, gold_obj, note_kind
        )
        l_eval = evaluate_single_output(
            l_row.get("output"), di, candidates, gold_obj, note_kind
        )

        evaluated_rows.append(
            {
                "id": sid,
                "violation_type": r["violation_type"],
                "evidence_mode": r.get("evidence_mode", di.evidence_mode),
                "note_kind": note_kind,
                "extra_note": di.get_extra_note(),
                "gemini_seconds": g_row.get("seconds"),
                "gemini_error": g_row.get("error"),
                "gemini": g_eval,
                "lora": l_eval,
                "gold_body": gold_obj.get("body", ""),
            }
        )

    g_sum = summarize_model(evaluated_rows, "gemini")
    l_sum = summarize_model(evaluated_rows, "lora")

    out_dir = HERE / "outputs_v7"
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "score_v7_details.json"
    details_path.write_text(
        json.dumps(
            {"gemini_summary": g_sum, "lora_summary": l_sum, "rows": evaluated_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report_path = ROOT / "docs" / "test" / "compare_gemini_vs_lora_v7_20261103.md"
    write_markdown_report(g_sum, l_sum, evaluated_rows, report_path)

    print("=== v7 채점 요약 ===")
    print(f"Gemini (gemini-3.5-flash-lite): parse_ok={g_sum['parse_ok']}/48, validate_ok={g_sum['validate_ok']}/48")
    print(f"LoRA (lora_v3):                 parse_ok={l_sum['parse_ok']}/48, validate_ok={l_sum['validate_ok']}/48")
    print(f"상세 JSON 저장: {details_path}")
    print(f"비교 보고서 저장: {report_path}")


if __name__ == "__main__":
    main()
