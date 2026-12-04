"""블라인드 사람 평가 시트(20쌍) 및 키 파일 생성 스크립트 (작업 4 - 4단계).

규칙:
- 시드 고정: 20261103
- 대상: gemini_test_generations.jsonl 과 lora_v3/test_generations.jsonl 의 공통 48건 중
  파싱 성공(parse_ok=True)한 샘플에서 6유형 x 3건 = 18건 + 나머지 중 note_kind='risky' 2건 = 총 20건 선정.
- 각 쌍의 A/B 순서를 무작위로 배정하되 모델명·모델 흔적·검증 통과 여부·정답은 시트에 표기하지 않음.
- 키 파일은 experiments/compare/human_eval_v7/key_DO_NOT_OPEN_before_eval.json 에만 저장하고 콘솔에 A/B 매핑을 출력하지 않음.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.domain.violation_types import VIOLATION_TYPES  # noqa: E402
from app.services.draft import DraftInput, build_draft_title  # noqa: E402

SEED = 20261103

EVIDENCE_MODE_LABELS = {
    "photos4": "사진 모드 (photos4: 증거1.jpg ~ 증거4.jpg 사진 4장 첨부, 영상 미첨부)",
    "video_photos3": "영상 모드 (video_photos3: 영상 1개 + 증거1.jpg ~ 증거3.jpg 사진 3장 첨부)",
}


def main() -> None:
    test_path = ROOT / "experiments" / "lora" / "data_v3" / "test.jsonl"
    test_in_path = ROOT / "experiments" / "lora" / "data_v3" / "test_inputs.jsonl"
    gemini_path = ROOT / "experiments" / "compare" / "outputs_v7" / "gemini_test_generations.jsonl"
    lora_path = ROOT / "experiments" / "lora" / "outputs" / "lora_v3" / "test_generations.jsonl"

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
    gemini_map = {
        json.loads(line)["id"]: json.loads(line)
        for line in gemini_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    lora_map = {
        json.loads(line)["id"]: json.loads(line)
        for line in lora_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    # 1. 둘 중 하나라도 파싱 실패한 건 제외
    valid_rows: list[dict[str, Any]] = []
    for r in test_rows:
        sid = r["id"]
        g_row = gemini_map.get(sid)
        l_row = lora_map.get(sid)
        if not g_row or not l_row:
            continue
        if not g_row.get("parse_ok") or not l_row.get("parse_ok"):
            continue
        try:
            g_obj = json.loads(g_row["output"])
            l_obj = json.loads(l_row["output"])
        except Exception:
            continue

        tin = test_inputs[sid]
        di = DraftInput(**tin["input"])
        vtype = r["violation_type"]
        # SPEC 9-1: 서비스에서는 제목을 코드가 생성하여 덮어씀.
        # LoRA는 학습 데이터 특성상 title=""을 출력하므로, 모델 흔적(빈 제목 vs 생성 제목)이 노출되지 않도록
        # 두 초안 모두 서비스의 공식 제목 생성 함수(build_draft_title) 결과를 동일하게 부여한다.
        service_title = build_draft_title(
            di.get_location(), vtype, report_mode=di.get_report_mode()
        )

        valid_rows.append(
            {
                "id": sid,
                "violation_type": vtype,
                "evidence_mode": r.get("evidence_mode", di.evidence_mode),
                "note_kind": r.get("note_kind", "none"),
                "extra_note": di.get_extra_note(),
                "title": service_title,
                "gemini_body": (g_obj.get("body") or "").strip(),
                "lora_body": (l_obj.get("body") or "").strip(),
            }
        )

    rng = random.Random(SEED)

    # 2. 6유형 x 3건 = 18건 추출
    vtype_order = [
        "lane_change",
        "center_line",
        "turn_signal",
        "night_lights",
        "highway_lane",
        "other",
    ]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    for vt in vtype_order:
        candidates = [r for r in valid_rows if r["violation_type"] == vt]
        picked = rng.sample(candidates, 3)
        for p in picked:
            selected.append(p)
            selected_ids.add(p["id"])

    # 3. 나머지 중 note_kind == "risky"에서 2건 추출
    remaining_risky = [
        r
        for r in valid_rows
        if r["id"] not in selected_ids and r["note_kind"] == "risky"
    ]
    picked_risky = rng.sample(remaining_risky, 2)
    for p in picked_risky:
        selected.append(p)
        selected_ids.add(p["id"])

    # 평가 순서도 시드 고정으로 섞어 유형이 뭉치지 않게 하거나 일관된 순서 유지
    rng.shuffle(selected)

    # 4. A/B 무작위 배정 (시드 고정, A=gemini 비율이 10 안팎이 되도록)
    assignments: list[str] = ["gemini" if rng.random() < 0.5 else "lora" for _ in selected]

    HERE.mkdir(parents=True, exist_ok=True)
    sheet_path = HERE / "eval_sheet.md"
    key_path = HERE / "key_DO_NOT_OPEN_before_eval.json"

    key_items: list[dict[str, Any]] = []
    sheet_lines: list[str] = []

    sheet_lines.append("# 블라인드 사람 평가 시트 (20쌍)")
    sheet_lines.append("")
    sheet_lines.append("## 평가 안내")
    sheet_lines.append("")
    sheet_lines.append("- **평가 원칙**: 평가자는 법률 전문가가 아니어도 됩니다. **어느 쪽이 어느 모델의 출력인지 추측하지 말고, 오직 작성된 문장만 보고 판단해 주세요.**")
    sheet_lines.append("- **진행 방법**: 총 20쌍이며 **한 번에 다 하지 않아도 됩니다.** 편한 시간에 나누어 작성하셔도 됩니다.")
    sheet_lines.append("- **블라인드 주의사항**: 평가를 모두 마치고 응답 파일을 저장하기 전에는 같은 폴더의 `key_DO_NOT_OPEN_before_eval.json` 파일을 절대 열어보지 마세요.")
    sheet_lines.append("")
    sheet_lines.append("### 응답 파일(`answers.json`) 작성 형식 안내")
    sheet_lines.append("")
    sheet_lines.append("이 시트의 각 문항 응답란에 직접 표기한 뒤, 아래 형식으로 `experiments/compare/human_eval_v7/answers.json` 파일을 만들어 저장하고 `tally.py`를 실행하면 결과가 자동 집계됩니다.")
    sheet_lines.append("")
    sheet_lines.append("```json")
    sheet_lines.append("[")
    sheet_lines.append("  {")
    sheet_lines.append('    "pair_no": 1,')
    sheet_lines.append('    "id": "샘플ID",')
    sheet_lines.append('    "q1_better": "A",')
    sheet_lines.append('    "q2_awkward_or_wrong": "없음",')
    sheet_lines.append('    "q3_note_reflected": "둘 다",')
    sheet_lines.append('    "comment": "(선택) 자유 메모"')
    sheet_lines.append("  }")
    sheet_lines.append("]")
    sheet_lines.append("```")
    sheet_lines.append("")
    sheet_lines.append("- `q1_better` 허용값: `\"A\"`, `\"B\"`, `\"비슷함\"`")
    sheet_lines.append("- `q2_awkward_or_wrong` 허용값: `\"A\"`, `\"B\"`, `\"둘 다\"`, `\"없음\"`")
    sheet_lines.append("- `q3_note_reflected` 허용값: `\"A\"`, `\"B\"`, `\"둘 다\"`, `\"둘 다 아님\"`, `\"해당없음\"`")
    sheet_lines.append("")
    sheet_lines.append("---")
    sheet_lines.append("")

    for idx, (item, a_model) in enumerate(zip(selected, assignments), 1):
        b_model = "lora" if a_model == "gemini" else "gemini"
        draft_a_body = item["gemini_body"] if a_model == "gemini" else item["lora_body"]
        draft_b_body = item["lora_body"] if a_model == "gemini" else item["gemini_body"]

        vt_code = item["violation_type"]
        vt_info = VIOLATION_TYPES.get(vt_code)
        vt_label = getattr(vt_info, "label", vt_code) if vt_info else vt_code
        ev_mode = item["evidence_mode"]
        ev_label = EVIDENCE_MODE_LABELS.get(ev_mode, ev_mode)
        extra_note = item["extra_note"]
        extra_display = f'"{extra_note}"' if extra_note else "없음"

        key_items.append(
            {
                "pair_no": idx,
                "id": item["id"],
                "violation_type": vt_code,
                "evidence_mode": ev_mode,
                "note_kind": item["note_kind"],
                "A": a_model,
                "B": b_model,
            }
        )

        sheet_lines.append(f"## 쌍 {idx} (`{item['id']}`)")
        sheet_lines.append("")
        sheet_lines.append("### 입력 요약")
        sheet_lines.append(f"- **위반 유형**: {vt_label} (`{vt_code}`)")
        sheet_lines.append(f"- **증거 모드**: {ev_label}")
        sheet_lines.append(f"- **신고자 설명 원문**: {extra_display}")
        sheet_lines.append("")
        sheet_lines.append("### 초안 A")
        sheet_lines.append(f"- **제목**: {item['title']}")
        sheet_lines.append("- **본문**:")
        sheet_lines.append("```text")
        sheet_lines.append(draft_a_body)
        sheet_lines.append("```")
        sheet_lines.append("")
        sheet_lines.append("### 초안 B")
        sheet_lines.append(f"- **제목**: {item['title']}")
        sheet_lines.append("- **본문**:")
        sheet_lines.append("```text")
        sheet_lines.append(draft_b_body)
        sheet_lines.append("```")
        sheet_lines.append("")
        sheet_lines.append("### 응답란")
        sheet_lines.append("- (1) 신고서로 제출한다면 어느 쪽이 나은가: `[   ]` (A / B / 비슷함)")
        sheet_lines.append("- (2) 사실과 다르거나 어색한 문장이 있는가: `[   ]` (A / B / 둘 다 / 없음)")
        sheet_lines.append("- (3) 신고자 설명이 있다면 자연스럽게 반영되었는가: `[   ]` (A / B / 둘 다 / 둘 다 아님 / 해당없음)")
        sheet_lines.append("")
        sheet_lines.append("---")
        sheet_lines.append("")

    sheet_path.write_text("\n".join(sheet_lines), encoding="utf-8")

    key_payload = {
        "seed": SEED,
        "total_pairs": len(key_items),
        "selected_ids": [k["id"] for k in key_items],
        "pairs": key_items,
    }
    key_path.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 콘솔 요약 출력 (개별 샘플의 A/B 매핑은 절대 출력하지 않음)
    vt_counts = Counter(r["violation_type"] for r in selected)
    nk_counts = Counter(r["note_kind"] for r in selected)
    em_counts = Counter(r["evidence_mode"] for r in selected)
    a_gemini_count = sum(1 for m in assignments if m == "gemini")

    print("=== 블라인드 평가 시트 생성 요약 ===")
    print(f"- 시드(SEED): {SEED}")
    print(f"- 총 선정 쌍 수: {len(selected)}쌍")
    print(f"- 선정된 20개 ID 목록 (순서 무관, ID 오름차순): {sorted(selected_ids)}")
    print(f"- 위반 유형별 분포: {dict(vt_counts)}")
    print(f"- note_kind별 분포: {dict(nk_counts)}")
    print(f"- evidence_mode별 분포: {dict(em_counts)}")
    print(f"- 초안 A가 Gemini인 쌍의 수: {a_gemini_count} / {len(selected)}")
    print(f"- 평가 시트 경로: {sheet_path}")
    print(f"- 키 파일 경로: {key_path}")


if __name__ == "__main__":
    main()
