"""학습·검증·평가 데이터 v3 만들기 (draft_v7 기준, 정답은 서비스의 정해진 틀 함수가 만든다).

실행 위치: 백엔드 환경에서 실행해야 합니다(서비스 코드를 불러오기 때문).
    cd D:\\safedrive-ai\\backend
    uv run python ..\\experiments\\lora\\02b_make_data_v3.py

원칙 (v3 / draft_v7)
- 정답(completion)은 Gemini·Claude 출력이 아니라 backend/app/services/draft.py 의
  build_template_draft() 결과입니다(약관상 다른 모델 출력으로 학습하지 않음).
- 입력(prompt)은 현행 서비스의 build_draft_prompt(..., prompt_version="v7") 결과입니다.
- 사람이 쓴 문장 풀(data/human_notes.txt)과 코드 규칙 합성 위험 문장(synth_risky)만 사용합니다.
- evidence_mode("photos4" / "video_photos3")를 결정적으로 50:50 반반 섞습니다:
  * 규칙: (type_idx + row_idx) % 2 == 0 이면 "photos4"(증거 사진 4장: 증거1~4.jpg),
    홀수이면 "video_photos3"(영상 1개 + 증거 사진 3장: 증거1~3.jpg).
  * 이 규칙으로 전체 300건(150:150), train 222건(111:111), val 30건(15:15),
    test 48건(24:24, 유형별 8건 중 4:4) 모두 정확히 50:50 비율이 됩니다.
- v2와의 직접 비교를 위해 SEED(20261018) 및 행별 주 난수(rng) 호출 순서를 v2와 동일하게 유지하여,
  test 48건(및 train/val 전 건)의 사용자 추가 설명(extra_note), 일시, 차량번호 여부, 관찰 정보, 법령 후보가
  data_v2와 1:1로 일치하도록 보장합니다.
- 차량번호·장소는 자리표시자([차량번호], [장소])만 씁니다. 실제 값은 모델에 넣지 않습니다.
- 정답이 서비스 검증 규칙(validate_draft v7 8개 규칙)을 통과하지 못한 행은 버리고 사유를 집계합니다.
"""
import json
import os
import random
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
    is_same_chunk_id,
    validate_draft,
)

SEED = 20261018
PROMPT_VERSION = "v7"
PER_TYPE = 50
SPLIT = {"train": 37, "val": 5, "test": 8}  # 유형당. 합 50
TYPES = ["lane_change", "center_line", "turn_signal", "night_lights", "highway_lane", "other"]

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


# 사람이 쓴 문장 풀(data/human_notes.txt)과 코드 합성 위험 문장(synth_risky)만 사용한다.
ACTIVE: dict[str, dict | list] = {"free": {}, "other": [], "risky": []}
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
    risky_notes = ACTIVE["risky"]
    free_notes = ACTIVE["free"]
    other_notes = ACTIVE["other"]
    if vtype == "other":
        return (rng.choice(risky_notes), "risky") if rng.random() < 0.2 else (rng.choice(other_notes), "free")
    r = rng.random()
    chips = [c for c in VIOLATION_TYPES[vtype].chips if c in CHIP_MAP]
    if r < 0.30:
        return None, "none"
    if r < 0.60 and chips:
        return rng.choice(chips), "chip"
    if r < 0.88:
        return rng.choice(free_notes[vtype]), "free"
    return rng.choice(risky_notes), "risky"


def assign_split_evidence_modes(
    type_idx: int,
    start_row_idx: int,
    notes: list[str | None],
) -> list[str]:
    """각 (유형, split) 내에서 결정적으로 50:50 evidence_mode를 배정한다.

    규칙:
    1. 목표 건수: split 크기 n에 대해 photos4 목표는
       type_idx 짝수면 (n + 1) // 2, 홀수면 n // 2 (나머지는 video_photos3).
       이로써 train(111:111), val(15:15), test(24:24, 유형별 4:4)가 모두 정확히 50:50이 된다.
    2. 추가 설명(note) 자체에 '영상'이 포함된 행은 먼저 "video_photos3"로 배정한다
       (사진 모드 본문 '영상' 금지 규칙 준수).
    3. 나머지 행은 (type_idx + row_idx) % 2 == 0 순서(짝수 photos4, 홀수 video_photos3)로
       남은 목표 건수를 채운다.
    """
    n = len(notes)
    p4_rem = (n + 1) // 2 if type_idx % 2 == 0 else n // 2
    vp3_rem = n - p4_rem
    modes: list[str | None] = [None] * n

    for i, note in enumerate(notes):
        if note and "영상" in note and vp3_rem > 0:
            modes[i] = "video_photos3"
            vp3_rem -= 1

    for i in range(n):
        if modes[i] is not None:
            continue
        row_idx = start_row_idx + i
        prefer_p4 = (type_idx + row_idx) % 2 == 0
        if prefer_p4 and p4_rem > 0:
            modes[i] = "photos4"
            p4_rem -= 1
        elif not prefer_p4 and vp3_rem > 0:
            modes[i] = "video_photos3"
            vp3_rem -= 1
        elif p4_rem > 0:
            modes[i] = "photos4"
            p4_rem -= 1
        else:
            modes[i] = "video_photos3"
            vp3_rem -= 1

    return [m or "photos4" for m in modes]


def draw_raw_row(rng: random.Random, vtype: str, law_rows: list[dict]) -> dict:
    """v2와 동일한 주 난수(rng) 호출 순서로 1개 행의 기본 입력과 법령 후보를 뽑는다."""
    note, note_kind = make_extra_note(rng, vtype)
    n_ev_v2 = rng.choice([2, 3, 3, 4])
    t0 = round(rng.uniform(0.5, 9.0), 1)
    times = sorted({round(t0 + i * rng.choice([0.5, 0.9, 1.0, 1.5]), 1) for i in range(n_ev_v2)})
    src_pool = ["ai", "user"] if is_ai_supported(vtype) else ["user"]
    sources = [rng.choice(src_pool) for _ in times]
    obs = None
    if is_ai_supported(vtype):
        obs = {
            "start_time": sec_str(times[0]), "end_time": sec_str(times[-1]),
            "lane_marking": rng.choice(LANE_MARK[vtype]), "rationale": rng.choice(OBS_RATIONALE),
        }
    occurred_at = rand_dt(rng, vtype == "night_lights")
    plate_number = rng.choice(["[차량번호]", "[차량번호]", None])
    bundle = make_bundle(rng, law_rows, vtype)
    return {
        "note": note,
        "note_kind": note_kind,
        "times": times,
        "sources": sources,
        "src_pool": src_pool,
        "obs": obs,
        "occurred_at": occurred_at,
        "plate_number": plate_number,
        "bundle": bundle,
    }


def build_input_from_raw(
    raw: dict,
    vtype: str,
    evidence_mode: str,
    ev_rng: random.Random,
) -> tuple[DraftInput, str]:
    """모드별 목표 증거 사진 수(photos4: 4장, video_photos3: 3장+영상)에 맞춰 DraftInput을 구성한다."""
    times = list(raw["times"])
    sources = list(raw["sources"])
    src_pool = raw["src_pool"]
    obs = dict(raw["obs"]) if raw["obs"] is not None else None

    target_n_ev = 4 if evidence_mode == "photos4" else 3
    while len(times) < target_n_ev:
        step = ev_rng.choice([0.5, 0.9, 1.0, 1.5])
        cand_t = round(times[-1] + step, 1)
        if cand_t in times:
            cand_t = round(times[-1] + 0.7, 1)
        times.append(cand_t)
        sources.append(ev_rng.choice(src_pool))

    times = times[:target_n_ev]
    sources = sources[:target_n_ev]
    evidence = [
        {"file_name": f"증거{i + 1}.jpg", "time_sec": t, "source": s}
        for i, (t, s) in enumerate(zip(times, sources))
    ]
    if obs is not None:
        obs["start_time"] = sec_str(times[0])
        obs["end_time"] = sec_str(times[-1])

    di = DraftInput(
        intake={
            "violation_type": vtype,
            "occurred_at": raw["occurred_at"],
            "location": {"road_address": "[장소]"},
            "plate_number": raw["plate_number"],
            "extra_note": raw["note"],
        },
        report_mode="single",
        evidence=evidence,
        observation=obs,
        evidence_mode=evidence_mode,
    )
    return di, raw["note_kind"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(SEED)
    ev_rng = random.Random(SEED + 2)
    law_rows = load_law_rows()
    seen_prompts: set[str] = set()
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    dropped: Counter = Counter()
    dropped_reasons: Counter = Counter()
    kinds: Counter = Counter()
    mode_counts: Counter = Counter()
    aux: dict[str, dict] = {}  # 채점(05_score.py)용: 행 id -> 입력 객체와 법령 후보

    global HUMAN
    human = load_human_notes(HERE / "data" / "human_notes.txt")
    if not human:
        raise RuntimeError("data/human_notes.txt 가 없거나 항목이 부족합니다. AI 작성 문장 풀은 사용할 수 없습니다.")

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

    for type_idx, vtype in enumerate(TYPES):
        made: list[dict] = []
        for split, n in SPLIT.items():
            ACTIVE.update(pools["train" if split == "train" else "eval"])
            start_row_idx = len(made)
            target_n = start_row_idx + n
            raw_rows = [draw_raw_row(rng, vtype, law_rows) for _ in range(n)]
            modes = assign_split_evidence_modes(
                type_idx,
                start_row_idx,
                [r["note"] for r in raw_rows],
            )
            for i, (raw, ev_mode) in enumerate(zip(raw_rows, modes)):
                row_idx = start_row_idx + i
                di, kind = build_input_from_raw(raw, vtype, ev_mode, ev_rng)
                candidates = build_candidates(raw["bundle"], violation_type=vtype)
                prompt = build_draft_prompt(di, candidates, prompt_version=PROMPT_VERSION)
                if prompt in seen_prompts:
                    dropped["중복 입력"] += 1
                    dropped_reasons["중복 입력"] += 1
                    continue
                target = build_template_draft(di, candidates)
                issues = validate_draft(target.model_copy(deep=True), di, candidates)
                if issues:
                    dropped["정답이 검증 실패"] += 1
                    for iss in issues:
                        dropped_reasons[iss] += 1
                    if dropped["정답이 검증 실패"] <= 5:
                        print("[검증 실패 예]", vtype, issues[:2])
                    continue
                seen_prompts.add(prompt)
                rid = f"{vtype}-{row_idx:03d}"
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
                    "id": rid,
                    "violation_type": vtype,
                    "note_kind": kind,
                    "split": split,
                    "prompt": prompt,
                    "completion": completion,
                    "meta": {
                        "prompt_version": PROMPT_VERSION,
                        "evidence_mode": di.evidence_mode,
                        "report_mode": di.report_mode,
                        "checklist": target.checklist,
                        "human_notes": HUMAN,
                    },
                }
                made.append(row)
                out[split].append(row)
                kinds[(vtype, kind)] += 1
                mode_counts[(split, di.evidence_mode)] += 1
            if len(made) < target_n:
                print(f"[경고] {vtype}/{split}: {len(made) - (target_n - n)}/{n}개만 만들어짐")

    # v2 test_inputs.jsonl 이 존재하면 test 48건의 사용자 추가 설명(extra_note)이 1:1로 동일한지 검증
    v2_test_inputs_path = HERE / "data_v2" / "test_inputs.jsonl"
    if v2_test_inputs_path.exists():
        v2_test = {
            r["id"]: r["input"]["intake"].get("extra_note")
            for r in (json.loads(line) for line in v2_test_inputs_path.open(encoding="utf-8"))
        }
        matched = sum(
            1 for r in out["test"]
            if aux[r["id"]]["input"]["intake"].get("extra_note") == v2_test.get(r["id"])
        )
        print(f"v2 test 48건 사용자 설명(extra_note) 일치 확인: {matched}/{len(out['test'])}")
        if matched != len(out["test"]):
            raise AssertionError(f"v2 test extra_note 불일치 발생: {matched}/{len(out['test'])}")

    data_dir = HERE / "data_v3"
    data_dir.mkdir(exist_ok=True)
    for split, rows in out.items():
        with (data_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for split in ("val", "test"):
        with (data_dir / f"{split}_inputs.jsonl").open("w", encoding="utf-8") as f:
            for r in out[split]:
                f.write(json.dumps({"id": r["id"], **aux[r["id"]]}, ensure_ascii=False) + "\n")
    # 사람이 훑어볼 미리보기 (유형별 2개: photos4 1개 + video_photos3 1개)
    with (data_dir / "preview.md").open("w", encoding="utf-8") as f:
        for vtype in TYPES:
            for r in [x for x in out["train"] if x["violation_type"] == vtype][:2]:
                f.write(
                    f"## {r['id']} ({r['note_kind']}, {r['meta']['evidence_mode']})\n\n"
                    f"### 입력(프롬프트 일부)\n```\n{r['prompt'][-700:]}\n```\n\n"
                    f"### 정답\n```json\n{r['completion']}\n```\n\n"
                )

    print("분할:", {k: len(v) for k, v in out.items()})
    print("버린 행 수:", sum(dropped.values()), "집계:", dict(dropped), "세부 사유:", dict(dropped_reasons))
    print("모드 분포:", {f"{s}/{m}": c for (s, m), c in sorted(mode_counts.items())})
    print("추가 설명 종류:", {f"{a}/{b}": n for (a, b), n in sorted(kinds.items())})
    if os.environ.get("SHOW_SAMPLE"):
        print(out["train"][0]["prompt"][-500:])
        print(out["train"][0]["completion"])


if __name__ == "__main__":
    main()
