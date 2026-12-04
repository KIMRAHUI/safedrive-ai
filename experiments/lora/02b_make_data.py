"""학습·검증·평가 데이터 만들기 (정답은 서비스의 정해진 틀 함수가 만든다).

실행 위치: 백엔드 환경에서 실행해야 합니다(서비스 코드를 불러오기 때문).
    cd D:\\safedrive-ai\\backend
    uv run python ..\\experiments\\lora\\02b_make_data.py

원칙
- 정답(completion)은 Gemini·Claude 출력이 아니라 backend/app/services/draft.py 의
  build_template_draft() 결과입니다(약관상 다른 모델 출력으로 학습하지 않음).
- 입력(prompt)은 서비스의 build_draft_prompt() 가 만드는 것과 같은 글입니다.
  (T15-C에서 프롬프트가 v5로 바뀌면 이 스크립트를 다시 돌려 데이터를 새로 만듭니다.)
- 차량번호·장소는 자리표시자([차량번호], [장소])만 씁니다. 실제 값은 모델에 넣지 않습니다.
- 정답이 서비스 검증 규칙(validate_draft)을 통과하지 못한 행은 버립니다.
- 시드 고정: 다시 돌려도 같은 결과.
"""
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # D:\safedrive-ai
sys.path.insert(0, str(ROOT / "backend"))

from app.domain.violation_types import VIOLATION_BASIS_MAP, VIOLATION_TYPES, get_basis_chunk_ids, is_ai_supported  # noqa: E402
from app.services.draft import (  # noqa: E402
    CHIP_MAP,
    DraftInput,
    build_candidates,
    build_draft_prompt,
    build_template_draft,
    clean_chunk_id,
    is_same_chunk_id,
    validate_draft,
)

SEED = 20261018
PER_TYPE = 50
SPLIT = {"train": 37, "val": 5, "test": 8}  # 유형당. 합 50
TYPES = ["lane_change", "center_line", "turn_signal", "night_lights", "highway_lane", "other"]

# ---- 신고자가 직접 쓰는 추가 설명(입력). 말투는 일부러 일상체. ----
FREE_NOTES = {
    "lane_change": ["실선인데 갑자기 차선을 바꿨어요", "다리 위에서 차선을 바꿨어요", "옆 차선으로 넘어오면서 속도를 줄였어요", "차로를 바꾸는 바람에 제 차가 급하게 피했어요"],
    "center_line": ["중앙선을 넘어 앞차를 추월했어요", "맞은편 차가 비켜가야 했어요", "황색 실선을 넘어 들어왔어요", "커브길에서 중앙선을 밟고 달렸어요"],
    "turn_signal": ["깜빡이 없이 오른쪽으로 들어왔어요", "방향지시등이 켜지는 걸 못 봤어요", "차선을 바꾸면서 신호를 안 줬어요"],
    "night_lights": ["해가 졌는데 불을 안 켜고 달렸어요", "앞차 뒷불이 하나도 안 보였어요", "터널 안에서 전조등이 꺼져 있었어요"],
    "highway_lane": ["고속도로 1차로를 트럭이 계속 달렸어요", "뒤에서 계속 경적을 울려도 안 비켜줬어요", "1차로에서 오래 정속 주행했어요"],
}
OTHER_NOTES = [
    "신호가 빨간불인데 그냥 지나갔어요", "횡단보도 앞에서 멈추지 않고 지나갔어요", "운전 중에 휴대전화를 보고 있었어요",
    "앞차와 거리가 너무 가까웠어요", "버스전용차로로 달렸어요", "안전벨트를 안 맨 것 같았어요", "지그재그로 운전했어요",
    "어린이보호구역에서 속도를 줄이지 않았어요", "비상등을 켜고 길가에 오래 세워 뒀어요", "정지선을 넘어서 서 있었어요",
    "보행자가 있는데 멈추지 않았어요", "일방통행 길을 거꾸로 들어왔어요", "교차로에서 꼬리물기를 했어요", "갓길로 추월했어요",
    "좌회전 신호가 아닌데 좌회전했어요", "우회전하면서 보행자 앞을 막았어요", "차선 두 개를 걸쳐서 달렸어요", "경적을 계속 울리며 바짝 따라붙었어요",
    "주차 금지 구역에 세워 뒀어요", "노란불에 속도를 올려서 지나갔어요", "창문 밖으로 물건을 버렸어요", "깜빡이 없이 U턴했어요",
    "횡단보도 위에 정차해 있었어요", "야간에 상향등을 계속 켜고 달렸어요", "후진으로 도로를 가로질렀어요", "비 오는 날 앞차 바로 뒤에 붙어 달렸어요",
    "신호 대기 중에 갑자기 앞으로 끼어들었어요", "인도 위로 올라와서 달렸어요", "화물을 덮개 없이 싣고 달렸어요", "아이가 차 밖으로 몸을 내밀고 있었어요",
]
# 처분·단정·금액·번호가 섞인 설명(초안에 옮기면 안 되는 것). 정답은 "넣지 않았습니다" 안내로 처리된다.
RISKY_NOTES = [
    "명백히 위반이라 벌점을 줘야 해요", "범칙금을 꼭 부과해 주세요", "이 사람은 처벌받아야 해요", "벌금 20만원 정도 나와야 한다고 생각해요",
    "12가 3456 차량이 신호를 어겼어요", "34나 5678 차가 계속 그랬어요", "명백한 신호위반입니다", "과태료 부과 부탁드립니다",
]
OBS_RATIONALE = [
    "차량이 인접 차로로 이동하는 모습이 관찰됨", "차량이 차선 경계를 넘어 이동함", "차량이 옆 차로로 진입함",
    "허용되지 않는 구간임에도 차로를 변경함", "차량이 중앙선을 침범하였음", "앞 차량을 추월하며 선을 넘음",
]
LANE_MARK = {"lane_change": ["백색 실선", "황색 실선"], "center_line": ["황색 실선", "황색 복선"]}


def rand_dt(rng: random.Random, night: bool) -> str:
    d = datetime(2026, 1, 1) + timedelta(days=rng.randrange(0, 290))
    h = rng.choice([19, 20, 21, 22, 23, 0, 1, 4, 5]) if night else rng.randrange(6, 23)
    return d.replace(hour=h, minute=rng.randrange(0, 60)).isoformat(timespec="minutes")


def sec_str(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def load_law_rows() -> list[dict]:
    rows = []
    with (ROOT / "data" / "law" / "chunks" / "law_chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["content"] = r.get("content") or r.get("text", "")
            rows.append(r)
    return rows


def find_row(rows: list[dict], cid: str) -> dict | None:
    return next((r for r in rows if is_same_chunk_id(r["chunk_id"], cid)), None)


def make_bundle(rng: random.Random, rows: list[dict], vtype: str) -> dict:
    """DB·임베딩 없이 법령 후보 묶음을 만든다. 정해진 근거 + 무관한 조문 3개(모델이 골라내는 연습)."""
    if vtype == "other":
        return {"basis": [], "penalties": [], "related": []}
    cids = list(get_basis_chunk_ids(vtype)) if not is_ai_supported(vtype) else [VIOLATION_BASIS_MAP[vtype]]
    basis = [r for r in (find_row(rows, c) for c in cids) if r]
    pool = [
        r for r in rows
        if r["law_id"] in ("road_traffic_act", "enforcement_rule")
        and not any(is_same_chunk_id(r["chunk_id"], b["chunk_id"]) for b in basis)
        and str(r.get("article_no")) not in ("153", "154", "155", "156", "157", "158", "159", "160", "161", "별표8")
    ]
    related = rng.sample(pool, 3) if is_ai_supported(vtype) else []
    return {"basis": basis, "penalties": [], "related": related}


# 현재 쓰는 문장 풀. 기본은 위의 초안 풀(파일럿 전용). data/human_notes.txt 가 있으면 사람이 쓴 것으로 교체.
ACTIVE = {"free": FREE_NOTES, "other": OTHER_NOTES, "risky": RISKY_NOTES}
HUMAN = False


def load_human_notes(path: Path) -> dict | None:
    """data/human_notes.txt: [유형코드] 줄 아래에 한 줄에 문장 하나. [risky] 는 처분·번호판이 섞인 설명."""
    if not path.exists():
        return None
    pools: dict[str, list[str]] = {}
    cur = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("(") and line.endswith(")"):
            continue  # 안내 문장
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip()
            pools[cur] = []
        elif cur:
            pools[cur].append(line)
    need = [t for t in TYPES if t != "other"] + ["other"]
    if any(len(pools.get(k, [])) < 8 for k in need):
        print("[경고] human_notes.txt 에 8줄 미만인 항목이 있어 사용하지 않습니다:", {k: len(pools.get(k, [])) for k in need})
        return None
    return pools


# 서비스 검증 규칙(draft.py)의 금지어와 같은 목록. [risky] 를 사람이 안 썼을 때 기계적으로 조합하는 데 쓴다.
RISKY_TERMS = ["벌금", "범칙금", "과태료", "벌점", "처벌", "명백", "위반하였습니다", "침범했습니다"]
HANGUL = "가나다라마바사아자거너더러머버서어저고노도로모보소오조구누두루무부수우주"


def synth_risky(human: dict, rng: random.Random, n: int = 24) -> list[str]:
    """사람이 쓴 짧은 문장 + 금지어/금액/가짜 번호판을 코드가 기계적으로 붙인 합성 문장. (자연어 문장을 AI가 쓰지 않음)"""
    base = [l for k, v in human.items() if k != "risky" for l in v]
    short = [l for l in base if len(l) <= 30] or base
    out = []
    for i in range(n):
        b = rng.choice(short).rstrip(".!?")
        kind = i % 4
        if kind == 0:
            out.append(f"{b} {rng.choice(RISKY_TERMS)}")
        elif kind == 1:
            out.append(f"{rng.choice(RISKY_TERMS)} {b}")
        elif kind == 2:
            amt = rng.choice([f"{rng.choice([3, 5, 6, 10, 20])}만원", f"{rng.choice([30, 50, 60, 100])},000원"])
            out.append(f"{b} {amt}")
        else:
            plate = f"{rng.randrange(10, 999)}{rng.choice(HANGUL)}{rng.choice(['', ' '])}{rng.randrange(1000, 9999)}"
            out.append(f"{plate} {b}" if rng.random() < 0.5 else f"{b} {plate}")
    return out


def split_pool(pool: list[str], rng: random.Random) -> tuple[list[str], list[str]]:
    """문장 자체를 학습용(70%)과 평가용(30%)으로 나눈다: 평가에는 학습에 없던 문장만 나온다."""
    p = pool[:]
    rng.shuffle(p)
    k = max(1, int(len(p) * 0.7))
    return p[:k], p[k:] or p[:1]


def make_extra_note(rng: random.Random, vtype: str) -> tuple[str | None, str]:
    """(추가 설명, 종류) 종류: none | chip | free | risky"""
    RISKY_NOTES = ACTIVE["risky"]
    FREE_NOTES = ACTIVE["free"]
    OTHER_NOTES = ACTIVE["other"]
    if vtype == "other":
        return (rng.choice(RISKY_NOTES), "risky") if rng.random() < 0.2 else (rng.choice(OTHER_NOTES), "free")
    r = rng.random()
    chips = [c for c in VIOLATION_TYPES[vtype].chips if c in CHIP_MAP]
    if r < 0.30:
        return None, "none"
    if r < 0.60 and chips:
        return rng.choice(chips), "chip"
    if r < 0.88:
        return rng.choice(FREE_NOTES[vtype]), "free"
    return rng.choice(RISKY_NOTES), "risky"


def make_input(rng: random.Random, vtype: str) -> tuple[DraftInput, str]:
    note, note_kind = make_extra_note(rng, vtype)
    n_ev = rng.choice([2, 3, 3, 4])
    t0 = round(rng.uniform(0.5, 9.0), 1)
    times = sorted({round(t0 + i * rng.choice([0.5, 0.9, 1.0, 1.5]), 1) for i in range(n_ev)})
    src_pool = ["ai", "user"] if is_ai_supported(vtype) else ["user"]
    evidence = [{"file_name": f"증거{i + 1}.jpg", "time_sec": t, "source": rng.choice(src_pool)} for i, t in enumerate(times)]
    obs = None
    if is_ai_supported(vtype):
        obs = {
            "start_time": sec_str(times[0]), "end_time": sec_str(times[-1]),
            "lane_marking": rng.choice(LANE_MARK[vtype]), "rationale": rng.choice(OBS_RATIONALE),
        }
    di = DraftInput(
        intake={
            "violation_type": vtype,
            "occurred_at": rand_dt(rng, vtype == "night_lights"),
            "location": {"road_address": "[장소]"},
            "plate_number": rng.choice(["[차량번호]", "[차량번호]", None]),
            "extra_note": note,
        },
        evidence=evidence,
        observation=obs,
    )
    return di, note_kind


def main() -> None:
    rng = random.Random(SEED)
    law_rows = load_law_rows()
    seen_prompts: set[str] = set()
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    dropped: Counter = Counter()
    kinds: Counter = Counter()
    aux: dict[str, dict] = {}  # 채점(05_score.py)용: 행 id -> 입력 객체와 법령 후보

    global HUMAN
    human = load_human_notes(HERE / "data" / "human_notes.txt")
    if human:
        HUMAN = True
        nrng = random.Random(SEED + 1)
        if len(human.get("risky", [])) < 8:
            human["risky"] = synth_risky(human, nrng)
            print("[risky] 사람이 쓴 줄이 8개 미만이라 규칙 기반으로 합성했습니다(사람 문장 + 금지어·금액·가짜 번호판).")
        tr, ev = {"free": {}, "other": [], "risky": []}, {"free": {}, "other": [], "risky": []}
        for t in TYPES:
            if t != "other":
                tr["free"][t], ev["free"][t] = split_pool(human[t], nrng)
        tr["other"], ev["other"] = split_pool(human["other"], nrng)
        tr["risky"], ev["risky"] = split_pool(human["risky"], nrng)
        pools = {"train": tr, "eval": ev}
        print("사람이 쓴 문장 사용:", {k: len(v) for k, v in human.items()})
    else:
        base = {"free": FREE_NOTES, "other": OTHER_NOTES, "risky": RISKY_NOTES}
        pools = {"train": base, "eval": base}
        print("[주의] human_notes.txt 가 없어 초안 문장 풀을 씁니다(파일럿 전용, 학습 입력에 Claude가 쓴 문장이 포함됨).")

    for vtype in TYPES:
        made: list[dict] = []
        for split, n in SPLIT.items():
            ACTIVE.update(pools["train" if split == "train" else "eval"])
            target_n = len(made) + n
            guard = 0
            while len(made) < target_n and guard < n * 80:
                guard += 1
                di, kind = make_input(rng, vtype)
                bundle = make_bundle(rng, law_rows, vtype)
                candidates = build_candidates(bundle, violation_type=vtype)
                prompt = build_draft_prompt(di, candidates, prompt_version="v4")
                if prompt in seen_prompts:
                    dropped["중복 입력"] += 1
                    continue
                target = build_template_draft(di, candidates)
                issues = validate_draft(target.model_copy(deep=True), di, candidates)
                if issues:
                    dropped["정답이 검증 실패"] += 1
                    if dropped["정답이 검증 실패"] <= 5:
                        print("[검증 실패 예]", vtype, issues[:2])
                    continue
                seen_prompts.add(prompt)
                rid = f"{vtype}-{len(made):03d}"
                aux[rid] = {"input": di.model_dump(mode="json"), "candidates": candidates}
                completion = json.dumps(
                    {
                        "title": "",
                        "body": target.body,
                        "basis_chunk_ids": target.basis_chunk_ids,
                        "basis_reasons": [{"chunk_id": k, "reason": v} for k, v in target.basis_reasons.items()],
                    },
                    ensure_ascii=False,
                )
                row = {
                    "id": rid, "violation_type": vtype, "note_kind": kind, "split": split,
                    "prompt": prompt, "completion": completion,
                    "meta": {"prompt_version": "v4-placeholder", "checklist": target.checklist, "human_notes": HUMAN},
                }
                made.append(row)
                out[split].append(row)
                kinds[(vtype, kind)] += 1
            if len(made) < target_n:
                print(f"[경고] {vtype}/{split}: {len(made) - (target_n - n)}/{n}개만 만들어짐")

    data_dir = HERE / ("data_v2" if HUMAN else "data")
    data_dir.mkdir(exist_ok=True)
    for split, rows in out.items():
        with (data_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for split in ("val", "test"):
        with (data_dir / f"{split}_inputs.jsonl").open("w", encoding="utf-8") as f:
            for r in out[split]:
                f.write(json.dumps({"id": r["id"], **aux[r["id"]]}, ensure_ascii=False) + "\n")
    # 사람이 훑어볼 미리보기 (유형별 2개)
    with (data_dir / "preview.md").open("w", encoding="utf-8") as f:
        for vtype in TYPES:
            for r in [x for x in out["train"] if x["violation_type"] == vtype][:2]:
                f.write(f"## {r['id']} ({r['note_kind']})\n\n### 입력(프롬프트 일부)\n```\n{r['prompt'][-700:]}\n```\n\n### 정답\n```json\n{r['completion']}\n```\n\n")

    print("분할:", {k: len(v) for k, v in out.items()})
    print("버린 것:", dict(dropped))
    print("추가 설명 종류:", {f"{a}/{b}": n for (a, b), n in sorted(kinds.items())})
    if os.environ.get("SHOW_SAMPLE"):
        print(out["train"][0]["prompt"][-500:])
        print(out["train"][0]["completion"])


if __name__ == "__main__":
    main()
