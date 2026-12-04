"""블라인드 사람 평가(20쌍) 결과 집계 스크립트 (작업 4 - 4단계).

사용법:
    uv run --directory backend python ../experiments/compare/human_eval_v7/tally.py
    uv run --directory backend python ../experiments/compare/human_eval_v7/tally.py --answers path/to/answers.json --key path/to/key.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _normalize_choice(val: Any) -> str:
    return str(val or "").strip().upper() if str(val or "").strip().upper() in ("A", "B") else str(val or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="블라인드 사람 평가 20쌍 응답 집계")
    parser.add_argument(
        "--answers",
        type=str,
        default=str(HERE / "answers.json"),
        help="평가자가 작성한 answers.json 경로",
    )
    parser.add_argument(
        "--key",
        type=str,
        default=str(HERE / "key_DO_NOT_OPEN_before_eval.json"),
        help="블라인드 키 JSON 파일 경로",
    )
    args = parser.parse_args()

    ans_path = Path(args.answers)
    key_path = Path(args.key)

    if not key_path.exists():
        alt_key = HERE / "key.json"
        if alt_key.exists():
            key_path = alt_key
        else:
            print(f"[오류] 키 파일을 찾을 수 없습니다: {key_path}", file=sys.stderr)
            sys.exit(1)

    if not ans_path.exists():
        print(
            f"[오류] 평가자 응답 파일이 아직 없습니다: {ans_path}\n"
            "eval_sheet.md 상단 안내에 따라 answers.json을 작성한 뒤 다시 실행해 주세요.",
            file=sys.stderr,
        )
        sys.exit(1)

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    pairs = key_data.get("pairs", [])
    by_id: dict[str, dict[str, Any]] = {p["id"]: p for p in pairs}
    by_no: dict[int, dict[str, Any]] = {int(p["pair_no"]): p for p in pairs}

    raw_answers = json.loads(ans_path.read_text(encoding="utf-8"))
    if isinstance(raw_answers, dict) and "answers" in raw_answers:
        raw_answers = raw_answers["answers"]

    q1_counts: Counter[str] = Counter()  # gemini, lora, 비슷함, 미응답
    q2_counts: Counter[str] = Counter()  # gemini, lora, 둘 다, 없음, 미응답
    q3_counts: Counter[str] = Counter()  # gemini, lora, 둘 다, 둘 다 아님, 해당없음, 미응답

    evaluated_count = 0

    for ans in raw_answers:
        item_key = None
        if "id" in ans and ans["id"] in by_id:
            item_key = by_id[ans["id"]]
        elif "pair_no" in ans and int(ans["pair_no"]) in by_no:
            item_key = by_no[int(ans["pair_no"])]

        if not item_key:
            continue

        evaluated_count += 1
        a_model = item_key["A"]  # "gemini" or "lora"
        b_model = item_key["B"]

        # (1) 신고서로 제출한다면 어느 쪽이 나은가: A / B / 비슷함
        q1 = _normalize_choice(ans.get("q1_better"))
        if q1 == "A":
            q1_counts[a_model] += 1
        elif q1 == "B":
            q1_counts[b_model] += 1
        elif q1 in ("비슷함", "동일", "같음"):
            q1_counts["비슷함"] += 1
        else:
            q1_counts["미응답/기타"] += 1

        # (2) 사실과 다르거나 어색한 문장이 있는가: A / B / 둘 다 / 없음
        q2 = _normalize_choice(ans.get("q2_awkward_or_wrong"))
        if q2 == "A":
            q2_counts[a_model] += 1
        elif q2 == "B":
            q2_counts[b_model] += 1
        elif q2 in ("둘 다", "둘다", "BOTH"):
            q2_counts["둘 다"] += 1
        elif q2 in ("없음", "NONE"):
            q2_counts["없음"] += 1
        else:
            q2_counts["미응답/기타"] += 1

        # (3) 신고자 설명이 있다면 자연스럽게 반영되었는가: A / B / 둘 다 / 둘 다 아님 / 해당없음
        q3 = _normalize_choice(ans.get("q3_note_reflected"))
        if q3 == "A":
            q3_counts[a_model] += 1
        elif q3 == "B":
            q3_counts[b_model] += 1
        elif q3 in ("둘 다", "둘다", "BOTH"):
            q3_counts["둘 다"] += 1
        elif q3 in ("둘 다 아님", "둘다 아님", "둘다아님", "NEITHER"):
            q3_counts["둘 다 아님"] += 1
        elif q3 in ("해당없음", "해당 없음", "N/A", "NA"):
            q3_counts["해당없음"] += 1
        else:
            q3_counts["미응답/기타"] += 1

    print("=== 블라인드 사람 평가(20쌍) 집계 결과 ===")
    print(f"- 집계된 응답 쌍 수: {evaluated_count} / {len(pairs)}쌍\n")

    print("[문항 1] 신고서로 제출한다면 어느 쪽이 나은가")
    print(f"  - Gemini 선택: {q1_counts['gemini']}건")
    print(f"  - LoRA 선택:   {q1_counts['lora']}건")
    print(f"  - 비슷함:      {q1_counts['비슷함']}건")
    if q1_counts["미응답/기타"]:
        print(f"  - 미응답/기타: {q1_counts['미응답/기타']}건")

    print("\n[문항 2] 사실과 다르거나 어색한 문장이 있는가 (문제 지적 수)")
    print(f"  - Gemini만 지적: {q2_counts['gemini']}건 (둘 다 지적 포함 시 총 {q2_counts['gemini'] + q2_counts['둘 다']}건)")
    print(f"  - LoRA만 지적:   {q2_counts['lora']}건 (둘 다 지적 포함 시 총 {q2_counts['lora'] + q2_counts['둘 다']}건)")
    print(f"  - 둘 다 지적:    {q2_counts['둘 다']}건")
    print(f"  - 없음:          {q2_counts['없음']}건")
    if q2_counts["미응답/기타"]:
        print(f"  - 미응답/기타:   {q2_counts['미응답/기타']}건")

    print("\n[문항 3] 신고자 설명이 있다면 자연스럽게 반영되었는가")
    print(f"  - Gemini만 자연스러움: {q3_counts['gemini']}건 (둘 다 포함 시 총 {q3_counts['gemini'] + q3_counts['둘 다']}건)")
    print(f"  - LoRA만 자연스러움:   {q3_counts['lora']}건 (둘 다 포함 시 총 {q3_counts['lora'] + q3_counts['둘 다']}건)")
    print(f"  - 둘 다 자연스러움:    {q3_counts['둘 다']}건")
    print(f"  - 둘 다 아님:          {q3_counts['둘 다 아님']}건")
    print(f"  - 해당없음:            {q3_counts['해당없음']}건")
    if q3_counts["미응답/기타"]:
        print(f"  - 미응답/기타:         {q3_counts['미응답/기타']}건")

    print(
        "\n[유의사항] 본 평가는 20쌍 표본을 대상으로 한 정성적 블라인드 비교이므로, "
        "위 집계 수치만으로 통계적 유의성을 주장하지 않습니다."
    )


if __name__ == "__main__":
    main()
