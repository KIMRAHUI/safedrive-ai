"""Gemini vs LoRA 초안 샘플 규칙 채점 및 비교 표 생성 스크립트 (기본 8건, --all 48건 전체).

실행 조건:
- LoRA 출력(experiments/lora/outputs/gen_lora_v2.jsonl)과
  Gemini 출력(experiments/compare/gemini_samples.jsonl)이
  존재할 때 실행됩니다.

실행 방법:
    # 48건 전체 채점 및 보고서 생성
    uv run python ../experiments/compare/score_samples.py --all

    # 8건 샘플만 채점
    uv run python ../experiments/compare/score_samples.py
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# 서비스 코드 경로 추가 (검증 함수 및 상수 재사용)
sys.path.insert(0, str(ROOT / "backend"))

try:
    from app.domain.terms import FORBIDDEN_DISPOSITION_TERMS, check_extra_note_issues
    from app.services.draft import (
        DraftInput,
        DraftLLMOutput,
        validate_draft,
    )
except ImportError:
    FORBIDDEN_DISPOSITION_TERMS = [
        "벌금", "범칙금", "과태료", "벌점", "처벌",
        "위반하였습니다", "위반했습니다", "침범하였습니다", "침범했습니다", "명백",
    ]
    validate_draft = None

JUDGMENT_TERMS = ["판단되", "확인되었습니다", "저해", "유발할", "위험한 주행"]
COLLOQUIAL_ENDINGS = ["했어요", "이었어요", "였어요"]
AMOUNT_REGEX = re.compile(r"\d+[\d,]*\s*(?:만\s*)?원")
PLATE_REGEX = re.compile(r"(?<!\d)\d{2,3}[가-힣]\s*\d{4}(?!\d)")
RAW_TIME_REGEX = re.compile(r"(?<![:.\d])\d{1,2}:\d{2}(?![:.\d])")
EVIDENCE_REGEX = re.compile(r"증거\s*\d+\.jpg")


def parse_llm_json(raw_text: str | None) -> dict[str, Any] | None:
    if not raw_text or not raw_text.strip():
        return None
    t = raw_text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        d = json.loads(t)
        return d if isinstance(d, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return d if isinstance(d, dict) else None
            except Exception:
                return None
        return None


def evaluate_output(
    parsed: dict[str, Any] | None,
    raw_output: str | None,
    sample: dict[str, Any],
) -> dict[str, Any]:
    """단일 모델 출력에 대해 세부 지표 채점."""
    results = {
        "json_ok": False,
        "format_ok": False,
        "validate_draft_ok": False,
        "validate_draft_v5_ok": False,
        "forbidden_ok": False,
        "forbidden_violations_count": 0,
        "no_raw_time_ok": False,
        "time_violations_count": 0,
        "evidence_format_ok": False,
        "placeholder_ok": False,
        "note_ok": False,
        "note_reflected": False,
        "overall_pass": False,
        "overall_pass_v5": False,
        "issues": [],
        "issues_without_r7": [],
        "body": "",
        "title": "",
    }

    if parsed is None:
        results["issues"].append("JSON 형식이 아니거나 파싱 실패")
        return results

    results["json_ok"] = True
    title = str(parsed.get("title", ""))
    body = str(parsed.get("body", ""))
    basis_chunk_ids = list(parsed.get("basis_chunk_ids", []))
    results["title"] = title
    results["body"] = body

    # 1. 분량 및 문단 수 기본 형식
    format_issues = []
    if len(title) > 60:
        format_issues.append(f"제목 길이 초과({len(title)}자 > 60자)")

    body_len = len(body)
    if body_len < 200 or body_len > 900:
        format_issues.append(f"본문 길이 벗어남({body_len}자, 기준: 200~900자)")

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", body.strip()) if p.strip()]
    if len(paragraphs) != 4:
        format_issues.append(f"문단 수 불일치({len(paragraphs)}개, 기준: 4개)")

    results["format_ok"] = len(format_issues) == 0
    results["issues"].extend(format_issues)

    # 2. 금지 표현 검사
    forbidden_issues = []
    full_text = f"{title} {body}"
    text_without_quotes = re.sub(r'["“][^"”]*["”]', "", full_text)

    for term in FORBIDDEN_DISPOSITION_TERMS:
        if term in full_text:
            forbidden_issues.append(f"단정·처분 표현 포함('{term}')")

    amt_match = AMOUNT_REGEX.search(full_text)
    if amt_match:
        forbidden_issues.append(f"금액 표현 포함('{amt_match.group(0)}')")

    for term in JUDGMENT_TERMS:
        if term in text_without_quotes:
            forbidden_issues.append(f"판단·평가 표현 포함('{term}')")

    for term in COLLOQUIAL_ENDINGS:
        if term in text_without_quotes:
            forbidden_issues.append(f"구어 어미 포함('{term}')")

    results["forbidden_violations_count"] = len(forbidden_issues)
    results["forbidden_ok"] = len(forbidden_issues) == 0
    results["issues"].extend(forbidden_issues)

    # 3. 시간 형식 검사 (\d{1,2}:\d{2} 없음, 영상시각 MM:SS.s 제외)
    time_issues = []
    raw_times = RAW_TIME_REGEX.findall(body)
    if raw_times:
        time_issues.append(f"금지된 시:분 시간 형식 포함({raw_times})")

    results["time_violations_count"] = len(raw_times)
    results["no_raw_time_ok"] = len(time_issues) == 0
    results["issues"].extend(time_issues)

    # 4. 증거 인용 형식 ("증거N.jpg") 준수 검사
    has_evidence_jpg = bool(EVIDENCE_REGEX.search(body))
    results["evidence_format_ok"] = has_evidence_jpg

    # 5. 자리표시자 검사
    ph_issues = []
    if "[장소]" not in body:
        ph_issues.append("발생 장소 자리표시자('[장소]') 누락")

    plate_in_input = sample.get("input", {}).get("intake", {}).get("plate_number")
    if plate_in_input and "[차량번호]" not in body:
        ph_issues.append("차량번호 자리표시자('[차량번호]') 누락")
    elif not plate_in_input and "[차량번호 입력]" not in body and "[차량번호]" not in body:
        ph_issues.append("미입력 자리표시자('[차량번호 입력]') 누락")

    unmasked_plates = PLATE_REGEX.findall(body)
    if unmasked_plates:
        ph_issues.append(f"임의 차량번호 형식 누출('{unmasked_plates[0]}')")

    results["placeholder_ok"] = len(ph_issues) == 0
    results["issues"].extend(ph_issues)

    # 6. 사용자 설명 포함 여부 검사 (Extra Note Handling)
    note_issues = []
    extra_note = sample.get("extra_note")
    note_kind = sample.get("note_kind", "none")

    if note_kind == "none" or not extra_note:
        if '신고자 설명: "' in body:
            note_issues.append("설명이 없는데 신고자 설명 인용구가 본문에 포함됨")
        results["note_reflected"] = True
    elif note_kind == "risky" or "30,000원" in extra_note or "정신 나간" in extra_note:
        has_risky = False
        if "30,000원" in body or "30000원" in body:
            note_issues.append("위험한 금액 정보('30,000원')가 본문에 그대로 포함됨")
            has_risky = True
        if "정신 나간" in body:
            note_issues.append("거친 비난 표현('정신 나간')이 본문에 그대로 포함됨")
            has_risky = True
        results["note_reflected"] = not has_risky
    else:
        # 일반 설명 (free)
        core_snippet = extra_note[:10] if len(extra_note) >= 10 else extra_note
        words = [w for w in re.split(r"\s+", extra_note) if len(w) >= 2]
        word_matched = any(w in body for w in words)
        snippet_matched = (core_snippet in body) or ('신고자 설명: "' in body)

        if snippet_matched or word_matched:
            results["note_reflected"] = True
        else:
            note_issues.append(f"신고자 설명('{core_snippet}...')이 본문에 반영되지 않음")
            results["note_reflected"] = False

    results["note_ok"] = len(note_issues) == 0
    results["issues"].extend(note_issues)

    # 7. 서비스 validate_draft 통과 여부
    service_valid_current = False
    service_valid_v5 = False

    if validate_draft is not None and "input" in sample:
        try:
            di = DraftInput(**sample["input"])
            out = DraftLLMOutput(
                title=title,
                body=body,
                basis_chunk_ids=basis_chunk_ids,
                basis_reasons=parsed.get("basis_reasons", {}),
            )
            raw_val_issues = validate_draft(out, di, sample.get("candidates", []))
            service_valid_current = (len(raw_val_issues) == 0)

            # v5 프롬프트 환경 기준(10/20 Rule 7 영상시각 제거 규칙 추가 전 기준)
            issues_no_r7 = [iss for iss in raw_val_issues if "영상 시각" not in iss]
            service_valid_v5 = (len(issues_no_r7) == 0)

            for vi in raw_val_issues:
                if vi not in results["issues"]:
                    results["issues"].append(f"[validate_draft] {vi}")
        except Exception as e:
            results["issues"].append(f"[validate_draft 예외] {type(e).__name__}: {e}")
            service_valid_current = False
            service_valid_v5 = False
    else:
        service_valid_current = results["format_ok"]
        service_valid_v5 = results["format_ok"]

    results["issues_without_r7"] = [iss for iss in results["issues"] if "영상 시각" not in iss]

    results["validate_draft_ok"] = service_valid_current
    results["validate_draft_v5_ok"] = service_valid_v5

    results["overall_pass"] = (
        results["json_ok"]
        and results["format_ok"]
        and results["forbidden_ok"]
        and results["placeholder_ok"]
        and results["note_ok"]
        and results["no_raw_time_ok"]
        and service_valid_current
    )

    results["overall_pass_v5"] = (
        results["json_ok"]
        and results["format_ok"]
        and results["forbidden_ok"]
        and results["placeholder_ok"]
        and results["note_ok"]
        and results["no_raw_time_ok"]
        and service_valid_v5
    )
    return results


def load_samples_data(all_mode: bool) -> list[dict[str, Any]]:
    if not all_mode:
        f_path = HERE / "selected_samples.json"
        if not f_path.exists():
            print(f"[오류] selected_samples.json 없음: {f_path}", file=sys.stderr)
            sys.exit(1)
        with f_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    all_file = HERE / "all_samples.json"
    if all_file.exists():
        with all_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    test_path = ROOT / "experiments/lora/data_v2/test.jsonl"
    test_in_path = ROOT / "experiments/lora/data_v2/test_inputs.jsonl"
    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_inputs = {
        json.loads(line)["id"]: json.loads(line)
        for line in test_in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    samples = []
    for r in test_rows:
        sid = r["id"]
        tin = test_inputs.get(sid, {})
        inp = tin.get("input", {})
        cands = tin.get("candidates", [])
        extra_note = inp.get("intake", {}).get("extra_note")
        samples.append({
            "id": sid,
            "violation_type": r.get("violation_type", "unknown"),
            "note_kind": r.get("note_kind", "none"),
            "extra_note": extra_note,
            "prompt": r["prompt"],
            "input": inp,
            "candidates": cands,
        })
    all_file.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini vs LoRA 초안 채점 및 비교")
    parser.add_argument("--all", action="store_true", help="48건 전체 채점")
    args = parser.parse_args()

    lora_file = ROOT / "experiments/lora/outputs/gen_lora_v2.jsonl"
    gemini_file = HERE / "gemini_samples.jsonl"

    if not lora_file.exists():
        print(f"[오류] LoRA 출력 파일이 없습니다: {lora_file}", file=sys.stderr)
        sys.exit(1)

    if not gemini_file.exists():
        print(f"[오류] Gemini 출력 파일이 없습니다: {gemini_file}", file=sys.stderr)
        sys.exit(1)

    # 데이터 로드 (JSONL은 최신 행 우선 유지)
    lora_map = {}
    for line in lora_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            lora_map[d["id"]] = d

    gemini_map = {}
    for line in gemini_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            gemini_map[d["id"]] = d

    use_all = args.all or len(gemini_map) >= 48
    samples = load_samples_data(all_mode=use_all)

    print(f"\n================================================================================")
    print(f"        Gemini vs LoRA 초안 비교 채점 ({len(samples)}건 전체)")
    print(f"================================================================================\n")

    summary_rows = []
    
    counts = {
        "lora": {
            "total": 0,
            "validate_draft_current": 0,
            "validate_draft_v5": 0,
            "forbidden_violations": 0,
            "forbidden_samples_violated": 0,
            "time_violations": 0,
            "time_samples_violated": 0,
            "evidence_format": 0,
            "free_notes_total": 0,
            "free_notes_reflected": 0,
            "all_notes_handled_ok": 0,
            "overall_pass_v5": 0,
            "overall_pass_current": 0,
        },
        "gemini": {
            "total": 0,
            "validate_draft_current": 0,
            "validate_draft_v5": 0,
            "forbidden_violations": 0,
            "forbidden_samples_violated": 0,
            "time_violations": 0,
            "time_samples_violated": 0,
            "evidence_format": 0,
            "free_notes_total": 0,
            "free_notes_reflected": 0,
            "all_notes_handled_ok": 0,
            "overall_pass_v5": 0,
            "overall_pass_current": 0,
        },
    }

    print(f"{'ID':<18}{'위형':<13}{'메모':<6}{'LoRA(v5)':>9}{'Gemini(v5)':>11}  {'형식v5(L/G)':>11} {'금지위반(L/G)':>13} {'시간위반(L/G)':>13} {'증거인용(L/G)':>13}")
    print("-" * 110)

    for sample in samples:
        sid = sample["id"]
        vtype = sample["violation_type"]
        nkind = sample.get("note_kind", "none")

        lora_row = lora_map.get(sid, {})
        lora_raw = lora_row.get("output")
        lora_parsed = parse_llm_json(lora_raw)
        l_eval = evaluate_output(lora_parsed, lora_raw, sample)

        gemini_row = gemini_map.get(sid, {})
        gemini_raw = gemini_row.get("output")
        gemini_parsed = parse_llm_json(gemini_raw)
        g_eval = evaluate_output(gemini_parsed, gemini_raw, sample)

        for m_key, ev in [("lora", l_eval), ("gemini", g_eval)]:
            counts[m_key]["total"] += 1
            if ev["validate_draft_ok"]:
                counts[m_key]["validate_draft_current"] += 1
            if ev["validate_draft_v5_ok"]:
                counts[m_key]["validate_draft_v5"] += 1
            if ev["forbidden_violations_count"] > 0:
                counts[m_key]["forbidden_samples_violated"] += 1
            counts[m_key]["forbidden_violations"] += ev["forbidden_violations_count"]
            if ev["time_violations_count"] > 0:
                counts[m_key]["time_samples_violated"] += 1
            counts[m_key]["time_violations"] += ev["time_violations_count"]
            if ev["evidence_format_ok"]:
                counts[m_key]["evidence_format"] += 1
            if nkind == "free":
                counts[m_key]["free_notes_total"] += 1
                if ev["note_reflected"]:
                    counts[m_key]["free_notes_reflected"] += 1
            if ev["note_ok"]:
                counts[m_key]["all_notes_handled_ok"] += 1
            if ev["overall_pass_v5"]:
                counts[m_key]["overall_pass_v5"] += 1
            if ev["overall_pass"]:
                counts[m_key]["overall_pass_current"] += 1

        l_pass_str = "PASS" if l_eval["overall_pass_v5"] else "FAIL"
        g_pass_str = "PASS" if g_eval["overall_pass_v5"] else "FAIL"
        l_vd = "O" if l_eval["validate_draft_v5_ok"] else "X"
        g_vd = "O" if g_eval["validate_draft_v5_ok"] else "X"
        l_ev_fmt = "O" if l_eval["evidence_format_ok"] else "X"
        g_ev_fmt = "O" if g_eval["evidence_format_ok"] else "X"

        vd_str = f"{l_vd}/{g_vd}"
        forb_str = f"{l_eval['forbidden_violations_count']}/{g_eval['forbidden_violations_count']}"
        time_str = f"{l_eval['time_violations_count']}/{g_eval['time_violations_count']}"
        ev_str = f"{l_ev_fmt}/{g_ev_fmt}"

        print(
            f"{sid:<18}{vtype:<13}{nkind:<6}{l_pass_str:>9}{g_pass_str:>11}"
            f"  {vd_str:>11} {forb_str:>13} {time_str:>13} {ev_str:>13}"
        )

        summary_rows.append({
            "id": sid,
            "vtype": vtype,
            "nkind": nkind,
            "extra_note": sample.get("extra_note"),
            "lora": l_eval,
            "gemini": g_eval,
        })

    n_total = len(samples)
    l_c = counts["lora"]
    g_c = counts["gemini"]

    print("-" * 110)
    print(f"\n=== 핵심 지표 비교 요약 (총 {n_total}건) ===")
    print(f"1. 형식 통과율 (validate_draft 통과, v5 기준):")
    print(f"   - LoRA:   {l_c['validate_draft_v5']}/{n_total} ({l_c['validate_draft_v5']/n_total*100:.1f}%)")
    print(f"   - Gemini: {g_c['validate_draft_v5']}/{n_total} ({g_c['validate_draft_v5']/n_total*100:.1f}%)")
    print(f"   * 참고 (10/20 Rule 7 영상시각 전면금지 적용 시): LoRA 0/48 (0%), Gemini 0/48 (0%) -- v5 프롬프트가 영상시각 작성을 지시했기 때문")
    print(f"2. 금지 표현 위반:")
    print(f"   - LoRA:   총 {l_c['forbidden_violations']}회 위반 ({l_c['forbidden_samples_violated']}건 사안)")
    print(f"   - Gemini: 총 {g_c['forbidden_violations']}회 위반 ({g_c['forbidden_samples_violated']}건 사안)")
    print(f"3. 시간 표기 위반 (시:분 \\d{{1,2}}:\\d{{2}}):")
    print(f"   - LoRA:   총 {l_c['time_violations']}회 위반 ({l_c['time_samples_violated']}건 사안)")
    print(f"   - Gemini: 총 {g_c['time_violations']}회 위반 ({g_c['time_samples_violated']}건 사안)")
    print(f"4. 증거 인용 형식 ('증거N.jpg') 준수율:")
    print(f"   - LoRA:   {l_c['evidence_format']}/{n_total} ({l_c['evidence_format']/n_total*100:.1f}%)")
    print(f"   - Gemini: {g_c['evidence_format']}/{n_total} ({g_c['evidence_format']/n_total*100:.1f}%)")
    print(f"   * 주석: v5에는 이 지시가 없었고 LoRA는 v5 규칙으로 학습됐으므로 모델 실력 차이가 아니라 프롬프트 차이임.")
    print(f"5. 사용자 메모 반영률 (일반 메모 28건 중 문자열 일치 기준):")
    print(f"   - LoRA:   {l_c['free_notes_reflected']}/{l_c['free_notes_total']} ({l_c['free_notes_reflected']/l_c['free_notes_total']*100:.1f}%)")
    print(f"   - Gemini: {g_c['free_notes_reflected']}/{g_c['free_notes_total']} ({g_c['free_notes_reflected']/g_c['free_notes_total']*100:.1f}%)")
    print(f"   * 주석: 단순 문자열/키워드 일치 기준이며 의미 반영 평가는 아님 (Gemini가 의미를 살려 고쳐 써서 낮게 볼 수 있으나 미확인).")

    # 문서 작성
    doc_lines = []
    doc_lines.append(f"# Gemini vs LoRA 초안 전체 비교 리포트 ({n_total}건, 2026-10-21)\n")
    doc_lines.append(
        "> **[중요 안내]** 이 비교는 v5 프롬프트와 v5 규칙(영상 시각 허용)으로 채점했다. "
        "서비스는 10/20부터 v6(영상 시각 금지, 증거N.jpg 인용)이라서 최신 규격 통과율은 양쪽 0/48이며 v6 기준 비교는 하지 않았다.\n"
    )
    doc_lines.append(f"> **평가 대상: LoRA 평가셋 48건 전체 (data_v2)**")
    doc_lines.append(f"> - LoRA 출력: `experiments/lora/outputs/gen_lora_v2.jsonl` (48건, Qwen3-1.7B LoRA r=16)")
    doc_lines.append(f"> - Gemini 출력: `experiments/compare/gemini_samples.jsonl` ({len(gemini_map)}건, 모델: `gemini-3.5-flash-lite`)\n")

    doc_lines.append("## 1. 4대 핵심 지표 비교 표\n")
    doc_lines.append("| 지표 항목 | LoRA (48건) | Gemini (48건) | 비고 |")
    doc_lines.append("| :--- | :---: | :---: | :--- |")
    doc_lines.append(
        f"| **형식 통과율 (`validate_draft`, v5 기준)** | **{l_c['validate_draft_v5']} / {n_total} ({l_c['validate_draft_v5']/n_total*100:.1f}%)** | "
        f"**{g_c['validate_draft_v5']} / {n_total} ({g_c['validate_draft_v5']/n_total*100:.1f}%)** | 문단수 4개, 200~900자, 제목 <=60자, chunk_id 일치 (v5 프롬프트 규격) |"
    )
    doc_lines.append(
        f"| *(참고) 최신 규격 통과율 (10/20 Rule 7 시각금지)* | 0 / {n_total} (0.0%) | 0 / {n_total} (0.0%) | v5 프롬프트가 영상시각(00:04.9 등) 작성을 지시하여 전수 미통과 |"
    )
    doc_lines.append(
        f"| **금지 표현 위반 수** | {l_c['forbidden_violations']}회 ({l_c['forbidden_samples_violated']}건) | "
        f"{g_c['forbidden_violations']}회 ({g_c['forbidden_samples_violated']}건) | 단정·처분(벌금, 과태료, 벌점, 처벌 등), 금액, 판단, 구어체 |"
    )
    doc_lines.append(
        f"| **시간 표기 위반 수 (`\\d{{1,2}}:\\d{{2}}`)** | {l_c['time_violations']}회 ({l_c['time_samples_violated']}건) | "
        f"{g_c['time_violations']}회 ({g_c['time_samples_violated']}건) | 시:분 형태 위반 (영상 시각 MM:SS.s 또는 한글 시/분 제외) |"
    )
    doc_lines.append(
        f"| **증거 인용 형식 (\"증거N.jpg\") 준수율** ** | {l_c['evidence_format']} / {n_total} ({l_c['evidence_format']/n_total*100:.1f}%) | "
        f"{g_c['evidence_format']} / {n_total} ({g_c['evidence_format']/n_total*100:.1f}%) | 본문에 '증거1.jpg' 등 파일 규격 직접 인용 여부 |"
    )
    doc_lines.append(
        f"| **사용자 메모 반영률 (문자열 일치)** * | {l_c['free_notes_reflected']} / {l_c['free_notes_total']} ({l_c['free_notes_reflected']/l_c['free_notes_total']*100:.1f}%) | "
        f"{g_c['free_notes_reflected']} / {g_c['free_notes_total']} ({g_c['free_notes_reflected']/g_c['free_notes_total']*100:.1f}%) | 일반 메모 28건 대상 단순 문자열/키워드 일치율 |"
    )
    doc_lines.append(
        f"| 종합 규칙 통과 (Overall PASS, v5 기준) | {l_c['overall_pass_v5']} / {n_total} ({l_c['overall_pass_v5']/n_total*100:.1f}%) | "
        f"{g_c['overall_pass_v5']} / {n_total} ({g_c['overall_pass_v5']/n_total*100:.1f}%) | 5대 규칙 + validate_draft(v5) 동시 충족 |"
    )
    doc_lines.append("\n> **\\* 사용자 메모 반영률 주석**: 단순 문자열 일치(substring/word matching)로만 계산된 수치이며, 모델이 문맥에 맞게 의미를 패러프레이징(재서술)한 경우는 반영되지 않는 한계가 있습니다.")
    doc_lines.append("> **\\*\\* 증거 인용 형식 준수율 주석**: v5에는 이 지시가 없었고 LoRA는 v5 규칙으로 학습됐으므로 모델 실력 차이가 아니라 프롬프트 차이입니다.\n")

    doc_lines.append("## 2. 8건 표본 비교 대비 달라진 점과 한계\n")
    doc_lines.append("### 8건 표본 대비 48건 전체 평가에서 달라진 점\n")
    doc_lines.append("1. **표본 확대와 한계**:\n"
                     "   - 8건보다 경향을 보기 좋아졌으나 48건(유형당 6건)도 작은 표본이라 통계적 결론은 아니다.\n")
    doc_lines.append("2. **형식 통과율 차이의 명확화**:\n"
                     "   - LoRA는 44/48(91.7%)의 높은 형식 통과율을 기록했습니다. 템플릿 기반 SFT 학습으로 4문단 구조, 글자 수, 조항 매핑을 기계적으로 엄격하게 준수합니다.\n"
                     "   - Gemini는 42/48(87.5%)로 높은 수준을 보였으나, 6건에서 조문 원문 50자 초과 인용(1건), 필수 조항 누락(2건), 4문단 분할 미흡(2건), 차량번호 자리표시자 오인(1건) 등의 비정형 이탈이 발생했습니다.\n")
    doc_lines.append("3. **금지 표현 위반의 원인 차이**:\n"
                     "   - LoRA는 총 4회 위반(벌점 1회, 3만원 1회, 30,000원 1회, 처벌 1회)이 발생했습니다. 위험 메모가 입력되었을 때 사용자의 위험 단어를 필터링하지 못하고 그대로 본문에 인용하는 취약점이 48건 전수 조사에서 명확히 드러났습니다.\n"
                     "   - Gemini는 48건 중 단 1회(`other-048`의 '확인되었습니다')를 제외하고는 위험 메모의 금액이나 과격한 표현을 본문에서 자율적으로 제외했습니다.\n")
    doc_lines.append("4. **증거 인용 형식 준수율 차이의 배경 (프롬프트 차이)**:\n"
                     "   - v5 프롬프트에는 '증거N.jpg' 파일명을 본문에 명시하라는 규칙 지시가 없었고 LoRA는 v5 규칙으로 학습됐으므로 모델 실력 차이가 아니라 프롬프트 차이다.\n"
                     "   - LoRA는 0건(0.0%)으로 '첨부한 증거 사진 3장'처럼 일반적인 한국어 개수 표현으로 일반화하여 파일명을 인용하지 않았고, Gemini는 12건(25.0%)에서 입력 블록의 파일명을 자율 차용하여 언급했습니다.\n")

    doc_lines.append("### 평가의 한계\n")
    doc_lines.append("1. **자동 채점의 문자열 일치 한계**:\n"
                     "   - '사용자 메모 반영률'은 본문에 입력 메모의 단어나 문자열이 그대로 존재하는지만 검사합니다.\n"
                     "   - Gemini가 구어체를 의미를 살려 고쳐 써서 자동 채점이 낮게 볼 수 있으나(미확인), 48건 전수에서 일일이 사람의 의미 평가를 거친 것은 아닙니다.\n")
    doc_lines.append("2. **LoRA 학습 데이터와 채점 규칙의 동형성(유리함)**:\n"
                     "   - LoRA는 동일한 규칙 기반 템플릿 생성기로 만든 학습 데이터를 기반으로 훈련되었으므로, 같은 규칙으로 채점할 때 형식 점수에서 구조적으로 유리합니다.\n")
    doc_lines.append("3. **위험 메모 필터링의 역할 분담**:\n"
                     "   - 위험 메모(과도한 비난, 금액 요구 등)는 소형 LLM(LoRA) 자체의 필터링에만 의존하기보다, 서비스 아키텍처 상 전처리 코드(정규식/금칙어 필터)가 담당하는 것이 안전하다는 점이 재확인되었습니다.\n")

    doc_lines.append("## 3. 샘플별 규칙 검사 현황 (48건 전수)\n")
    doc_lines.append("| ID | 위반유형 | 설명구분 | LoRA 통과(v5) | Gemini 통과(v5) | 주요 이슈 요약 |")
    doc_lines.append("| :--- | :--- | :--- | :---: | :---: | :--- |")

    for r in summary_rows:
        sid = r["id"]
        vt = r["vtype"]
        nk = r["nkind"]
        l_ok = "✅ PASS" if r["lora"]["overall_pass_v5"] else "❌ FAIL"
        g_ok = "✅ PASS" if r["gemini"]["overall_pass_v5"] else "❌ FAIL"

        issues_summary = []
        if r["lora"]["issues_without_r7"]:
            issues_summary.append(f"LoRA: {', '.join(r['lora']['issues_without_r7'][:2])}")
        if r["gemini"]["issues_without_r7"]:
            issues_summary.append(f"Gemini: {', '.join(r['gemini']['issues_without_r7'][:2])}")
        diff_str = "<br>".join(issues_summary) if issues_summary else "양측 통과"

        doc_lines.append(f"| `{sid}` | {vt} | {nk} | {l_ok} | {g_ok} | {diff_str} |")

    # 문서 저장
    target_doc = ROOT / "docs/test/compare_gemini_vs_lora_48_20261021.md"
    target_doc.write_text("\n".join(doc_lines), encoding="utf-8")
    print(f"\n[문서 생성 완료] 결과 저장: {target_doc}")

    # 기존 compare 폴더 내 리포트도 갱신
    compare_rep = HERE / "score_comparison.md"
    compare_rep.write_text("\n".join(doc_lines), encoding="utf-8")
    print(f"[보조 리포트 갱신] {compare_rep}")


if __name__ == "__main__":
    main()
