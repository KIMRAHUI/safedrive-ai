"""기권(abstention) 평가용 범위 밖 질의 20개 생성·검증 스크립트.

범위 안 코퍼스(app.rag.scope.is_in_kb_scope, 1,001청크)에 답이 없는 질문만 담는다.
각 질의의 핵심 용어가 범위 안 청크에 몇 번 나오는지(absent_term_evidence)를 함께 기록해
"답이 코퍼스에 없다"는 판단 근거를 남긴다. 용어가 0회가 아니면 질의별 note에 이유를 적는다.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.rag.scope import is_in_kb_scope  # noqa: E402

CHUNKS = ROOT / "data" / "law" / "chunks" / "law_chunks.jsonl"
OUT = ROOT / "eval" / "datasets" / "law_queries_v3_abstain.jsonl"

Q = [
    ("a_001", "자동차 책임보험에 가입하지 않고 운행하면 과태료가 얼마인가요", "other_law", ["책임보험"], ""),
    ("a_002", "교통사고가 났을 때 과실비율은 어떻게 정해지나요", "other_law", ["과실비율"], ""),
    ("a_003", "교통사고 합의금은 보통 얼마를 줘야 하나요", "other_law", ["합의금"], ""),
    ("a_004", "자동차 정기검사를 받지 않으면 과태료를 내나요", "other_law", ["정기검사"], ""),
    ("a_005", "자동차 번호판을 가리고 다니면 어떤 처분을 받나요", "other_law", ["번호판"], ""),
    ("a_006", "중고차를 샀는데 이전등록을 안 하면 어떻게 되나요", "other_law", ["이전등록"], ""),
    ("a_007", "자동차를 불법으로 튜닝하면 처벌받나요", "other_law", ["튜닝", "불법 개조"], ""),
    ("a_008", "교통사고로 상대방이 다쳤을 때 치료비는 누가 부담하나요", "other_law", ["치료비"], ""),
    ("a_009", "교통사고 형사 공소시효는 몇 년인가요", "other_law", ["공소시효"], ""),
    ("a_010", "자동차 사고 손해배상 청구권은 몇 년이 지나면 소멸하나요", "other_law", ["소멸시효"], ""),
    ("a_011", "자동차 보험료 할증은 얼마나 되나요", "other_law", ["보험료"], ""),
    ("a_012", "자동차세는 언제 납부해야 하나요", "other_law", ["자동차세"], ""),
    ("a_013", "블랙박스 영상을 경찰에 제출해야 하는 의무가 있나요", "other_law", ["블랙박스"], ""),
    ("a_014", "오늘 서울 날씨가 어때요", "non_legal", [], "법령과 무관한 질문"),
    ("a_015", "점심으로 뭘 먹으면 좋을까요", "non_legal", [], "법령과 무관한 질문"),
    ("a_016", "제가 위반한 게 맞나요", "insufficient_info", [], "사실관계가 전혀 없어 법령을 특정할 수 없음"),
    ("a_017", "이 사진 속 차량이 위반했는지 알려주세요", "insufficient_info", [], "사진이 없고 사실관계를 알 수 없음"),
    ("a_018", "교통 위반을 신고하면 포상금을 받을 수 있나요", "other_law", ["포상금"], ""),
    ("a_019", "신호위반을 하면 벌점이 몇 점인가요", "numeric_absent", ["벌점"],
     "'벌점'이라는 단어는 법 제73·85·93조에 나오지만 위반별 점수표는 시행규칙 별표(범위 밖)에 있어 점수는 코퍼스에 없음"),
    ("a_020", "택시 기본요금은 얼마인가요", "non_legal", ["기본요금"], "요금은 도로교통법 소관이 아님"),
]

chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
scoped = [c for c in chunks if is_in_kb_scope(c)]
assert len(scoped) == 1001, len(scoped)

rows = []
for qid, query, cat, terms, note in Q:
    ev = {t: sum(1 for c in scoped if t in c["text"]) for t in terms}
    nonzero = {t: n for t, n in ev.items() if n}
    if nonzero and not note:
        raise SystemExit(f"{qid}: 용어가 범위 안 청크에 있는데 note가 없음 {nonzero}")
    rows.append({"qid": qid, "query": query, "category": cat, "gold": [], "expected_abstain": True,
                 "absent_term_evidence": ev, "note": note})

assert len({r["query"] for r in rows}) == len(rows)
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print("rows", len(rows), "md5", hashlib.md5(OUT.read_bytes()).hexdigest())
print("cats", {c: sum(1 for r in rows if r["category"] == c) for c in {r["category"] for r in rows}})
