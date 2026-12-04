"""5번: 생성된 초안을 서비스의 검증 규칙(validate_draft)으로 채점한다.

백엔드 환경에서 실행합니다(서비스 코드를 불러오기 때문. GPU 불필요).
    cd D:\\safedrive-ai\\backend
    uv run python ..\\experiments\\lora\\05_score.py base lora
    uv run python ..\\experiments\\lora\\05_score.py base --lenient
    uv run python ..\\experiments\\lora\\05_score.py base_ood lora_ood --ood   (처음 보는 문장 세트. 태그는 04_generate --split test_ood --tag base_ood 처럼)   (학습 전 모델은 JSON 으로 안 쓰므로 후한 채점도 함께 봄)

- 인자: 04_generate.py 의 --tag 이름들. outputs/gen_<tag>.jsonl 을 읽습니다.
- 통과 = JSON 으로 읽히고, validate_draft 가 지적을 하나도 하지 않음. (서비스가 Gemini 초안에 적용하는 규칙과 같음)
- 결과: 표를 화면에 출력하고 outputs/score_<tag>.json 에 실패 사례까지 저장합니다.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "backend"))

from app.domain.violation_types import VIOLATION_BASIS_MAP, get_basis_chunk_ids, is_ai_supported  # noqa: E402
from app.services.draft import DraftInput, DraftLLMOutput, validate_draft  # noqa: E402

CATEGORIES = [
    ("근거 조항", ["근거 조항", "근거 조문", "허용되지 않은 근거", "법령 근거", "벌칙 또는 별표", "조항을 인용", "선택되지 않은 조항", "조항 표기"]),
    ("일시·장소·차량번호", ["발생 일시", "발생 장소", "차량번호", "[차량번호 입력]"]),
    ("단정·처분·금액", ["단정·처분", "금액 표현"]),
    ("판단·구어 표현", ["판단·평가", "구어 어미"]),
    ("길이·문단", ["길이", "문단 수"]),
    ("원문 복사", ["원문이 50자"]),
]


def categorize(issue: str) -> str:
    for name, keys in CATEGORIES:
        if any(k in issue for k in keys):
            return name
    return "기타"


def gold_note(body: str) -> str | None:
    """정답 본문에서 인용된 '신고자 설명'을 꺼낸다(없으면 None)."""
    m = re.search(r'신고자 설명: "(.*)"', body)
    return m.group(1).strip() if m else None


def parse_output(text: str) -> dict | None:
    t = text.strip()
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


def main() -> None:
    args = sys.argv[1:]
    lenient = "--lenient" in args  # JSON 이 아니면 전체 글을 본문으로 보고, 근거 조항은 정답을 대신 넣어 본문 규칙만 본다(학습 전 모델에 후한 채점)
    ood = "--ood" in args  # 처음 보는 문장 평가 세트(02c)로 채점
    sfx = "_ood" if ood else ""
    data_dir = next((a.split("=", 1)[1] for a in args if a.startswith("--data=")), "data")  # 예: --data=data_v2
    tags = [a for a in args if not a.startswith("--")]
    if not tags:
        print("사용: 05_score.py <태그> [<태그> ...]   예) base lora")
        return
    aux = {}
    for line in (HERE / data_dir / f"test{sfx}_inputs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            aux[d["id"]] = d
    gold = {}
    for line in (HERE / data_dir / f"test{sfx}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            gold[d["id"]] = json.loads(d["completion"])["body"]

    summary = {}
    for tag in tags:
        tag_label = tag + ("(후한채점)" if lenient else "")
        gen_path = HERE / "outputs" / f"gen_{tag}.jsonl"
        rows = [json.loads(l) for l in gen_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        per_type: dict[str, list[bool]] = defaultdict(list)
        cats: Counter = Counter()
        fails = []
        n_json = n_exact = 0
        n_note = n_note_kept = 0  # 정답에 신고자 설명이 있는 건 중, 모델 본문에 그 설명이 그대로 있는 건
        for r in rows:
            a = aux[r["id"]]
            ok = False
            issues: list[str] = []
            parsed = parse_output(r["output"])
            if parsed is None and lenient:
                vt = r["violation_type"]
                req = [] if vt == "other" else ([VIOLATION_BASIS_MAP[vt]] if is_ai_supported(vt) else list(get_basis_chunk_ids(vt)))
                parsed = {"body": r["output"], "basis_chunk_ids": req, "basis_reasons": []}
            if parsed is None:
                issues = ["JSON 형식이 아님"]
                cats["JSON 형식"] += 1
            else:
                n_json += 1
                try:
                    out = DraftLLMOutput(
                        title="",
                        body=str(parsed.get("body", "")),
                        basis_chunk_ids=list(parsed.get("basis_chunk_ids", [])),
                        basis_reasons=parsed.get("basis_reasons", []),
                    )
                    di = DraftInput(**a["input"])
                    issues = validate_draft(out, di, a["candidates"])
                    ok = not issues
                    if out.body.strip() == gold[r["id"]].strip():
                        n_exact += 1
                except Exception as e:  # 구조가 잘못된 출력
                    issues = [f"구조 오류: {type(e).__name__}"]
                    cats["JSON 구조"] += 1
            gn = gold_note(gold[r["id"]])
            if gn is not None:
                n_note += 1
                if parsed is not None and gn in str(parsed.get("body", "")):
                    n_note_kept += 1
            for c in {categorize(i) for i in issues if not i.startswith(("JSON", "구조"))}:
                cats[c] += 1
            per_type[r["violation_type"]].append(ok)
            if not ok:
                fails.append({"id": r["id"], "issues": issues[:4], "output": r["output"][:700]})

        n = len(rows)
        n_pass = sum(sum(v) for v in per_type.values())
        summary[tag_label] = {"n": n, "pass": n_pass, "json_ok": n_json, "exact_match_gold": n_exact, "note_kept": f"{n_note_kept}/{n_note}", "by_type": {k: f"{sum(v)}/{len(v)}" for k, v in per_type.items()}, "fail_categories": dict(cats)}
        (HERE / "outputs" / f"score_{tag}{sfx}{'_lenient' if lenient else ''}.json").write_text(json.dumps({**summary[tag_label], "fails": fails}, ensure_ascii=False, indent=1), encoding="utf-8")

    types = ["lane_change", "center_line", "turn_signal", "night_lights", "highway_lane", "other"]
    print(f"\n{'':<10}{'통과':>10}{'JSON':>8}{'정답일치':>9}  " + " ".join(f"{t[:8]:>9}" for t in types))
    for tag, s in summary.items():
        print(f"{tag:<10}{s['pass']:>4}/{s['n']:<5}{s['json_ok']:>8}{s['exact_match_gold']:>9}  " + " ".join(f"{s['by_type'].get(t, '-'):>9}" for t in types))
    print("\n설명 반영(정답에 신고자 설명이 있는 건 중 본문에 그대로 담긴 수):")
    for tag, s in summary.items():
        print(f"  {tag:<16}{s['note_kept']}")
    for tag, s in summary.items():
        print(f"\n[{tag}] 실패 원인(한 초안에 여러 개 가능): {s['fail_categories']}")
    print("\n실패 사례 전체는 outputs/score_<태그>.json 에 있습니다.")


if __name__ == "__main__":
    main()
