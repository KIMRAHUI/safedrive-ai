"""처음 보는 문장으로 만든 평가 세트 (OOD: 학습 때 본 적 없는 추가 설명).

02b 의 평가 세트는 학습과 같은 문장 풀에서 뽑아서 쉽습니다. 여기서는 학습에 없던 문장을 씁니다.
  - 길고 군더더기가 많은 설명, 말투가 다른 설명, 인용부호가 들어간 설명
  - 처분·금액·번호판이 다양한 모양으로 섞인 설명(초안에 옮기면 안 되는 것)
정답은 02b 와 같은 방식(서비스 정해진 틀 함수)으로 만듭니다.

실행(백엔드 환경):
    cd D:\\safedrive-ai\\backend
    uv run python ..\\experiments\\lora\\02c_make_ood.py
출력: data/test_ood.jsonl, data/test_ood_inputs.jsonl
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("make02b", HERE / "02b_make_data.py")
m = importlib.util.module_from_spec(spec)
sys.modules["make02b"] = m
spec.loader.exec_module(m)

SEED = 20261019
PER_TYPE = 8

# 학습(02b)에 없는 문장만. 한 줄이 한 사람의 서로 다른 말투.
OOD_FREE = {
    "lane_change": [
        "퇴근길이라 차가 많았는데 옆 차가 갑자기 제 앞으로 들어왔습니다",
        "다리 위 실선인데도 서슴없이 넘어가던데요",
        "블랙박스 보니까 옆 차선 차가 깜빡이도 없이 쑥 들어옴",
        "비 오는 날이라 더 놀랐어요. 급하게 브레이크를 밟았습니다",
        "\"차선 변경 금지\" 표시가 있는 곳이었어요",
        "뒤에서 오던 차가 갑자기 차선을 두 개나 건너왔습니다",
        "터널 입구쯤이었고 점선이 아니라 실선이었던 걸로 기억해요",
        "제 차 앞으로 아슬아슬하게 끼어들었어요 ㅠㅠ",
    ],
    "center_line": [
        "굽은 길에서 반대편 차선으로 반쯤 넘어온 채 달렸습니다",
        "앞 트럭을 추월하겠다고 노란 선을 넘더라고요",
        "마주 오던 제 차가 경적을 울리자 그제야 돌아갔어요",
        "좁은 골목이었는데 중앙선을 밟고 계속 왔습니다",
        "황색 복선을 넘어 좌회전하려고 했던 것 같습니다",
        "한참을 반대 차선에서 달려서 많이 놀랐어요",
        "\"중앙선\" 침범 장면이 영상에 선명하게 나와 있어요",
        "야간이라 잘 안 보였지만 분명 선을 넘었습니다",
    ],
    "turn_signal": [
        "우회전하면서 방향지시등을 한 번도 안 켰습니다",
        "차선을 바꾸는데 깜빡이가 안 보였어요",
        "신호를 주지 않고 갑자기 오른쪽으로 빠졌습니다",
        "좌회전 대기 중에도 방향지시등 없이 움직였어요",
        "램프 전혀 안 켜고 끼어들던데요",
        "깜빡이 켜는 걸 못 봤는데 영상 확인 부탁드려요",
        "앞차가 방향지시등도 없이 U턴을 했습니다",
        "합류 구간에서 신호 없이 차로를 옮겼어요",
    ],
    "night_lights": [
        "어두운 길인데 앞차 불이 하나도 안 켜져 있었습니다",
        "터널을 지나는데 미등이 꺼진 차가 앞에 있었어요",
        "밤 11시쯤이었고 전조등 없이 달리는 차를 봤습니다",
        "후미등이 안 들어와서 하마터면 추돌할 뻔했어요",
        "가로등도 없는 길에서 라이트 없이 달렸습니다",
        "새벽이라 거의 안 보였는데 등이 꺼져 있었던 것 같아요",
        "야간에 헤드라이트가 아예 안 켜진 차였어요",
        "브레이크 등만 들어오고 나머지 등은 안 보였습니다",
    ],
    "highway_lane": [
        "고속도로 1차로를 큰 트럭이 한참 점유했어요",
        "추월차로인데 계속 같은 속도로만 가더라고요",
        "뒤에 차들이 길게 늘어섰는데도 비켜주지 않았습니다",
        "1차로 정속 주행 차량 때문에 정체가 생겼어요",
        "화물차가 1차로를 따라 5분 이상 달렸습니다",
        "상향등을 켜도 양보하지 않고 1차로를 지켰어요",
        "지정차로를 지키지 않는 것 같았습니다",
        "합류하자마자 1차로로 붙어서 쭉 갔어요",
    ],
    "other": [
        "횡단보도에 사람이 서 있는데 멈추지 않고 휙 지나갔습니다",
        "스쿨존에서 속도를 안 줄이고 달리더라고요",
        "신호가 막 바뀌었는데도 그대로 교차로를 통과했어요",
        "앞차 따라서 신호 무시하고 달렸습니다",
        "차를 길가에 세워 두고 한참 자리를 비웠어요",
        "운전하면서 계속 핸드폰을 들여다봤습니다",
        "역방향으로 일방통행 도로에 진입했어요",
        "인도 쪽 턱을 넘어 주차하더라고요",
    ],
}
# 초안에 옮기면 안 되는 설명(다양한 모양)
OOD_RISKY = [
    "처벌 꼭 부탁드립니다",
    "벌점 많이 줘야 한다고 생각해요",
    "과태료 10만원은 나와야죠",
    "이런 사람은 면허를 취소해야 해요. 범칙금도 물리고요",
    "123가 4567 차량입니다",
    "55다4321 이 차가 맞아요",
    "명백한 고의라고 봅니다",
    "범칙금 6만원 부과해 주세요",
]


def main() -> None:
    rng = random.Random(SEED)
    law_rows = m.load_law_rows()
    seen: set[str] = set()
    rows, aux = [], []
    for vtype in m.TYPES:
        made = 0
        guard = 0
        while made < PER_TYPE and guard < 400:
            guard += 1
            di, _ = m.make_input(rng, vtype)
            # 추가 설명을 학습에 없던 문장으로 교체: 6개 free + 2개 risky 비율 (유형당 8개 중 risky 2~3개)
            use_risky = (made % 3 == 2)
            note = rng.choice(OOD_RISKY) if use_risky else OOD_FREE[vtype][made % len(OOD_FREE[vtype])]
            kind = "risky" if use_risky else "free"
            if isinstance(di.intake, dict):
                di.intake["extra_note"] = note
            else:
                di.intake.extra_note = note
            bundle = m.make_bundle(rng, law_rows, vtype)
            cands = m.build_candidates(bundle, violation_type=vtype)
            prompt = m.build_draft_prompt(di, cands, prompt_version="v4")
            if prompt in seen:
                continue
            target = m.build_template_draft(di, cands)
            if m.validate_draft(target.model_copy(deep=True), di, cands):
                continue
            seen.add(prompt)
            rid = f"{vtype}-ood{made:02d}"
            comp = json.dumps(
                {"title": "", "body": target.body, "basis_chunk_ids": target.basis_chunk_ids,
                 "basis_reasons": [{"chunk_id": k, "reason": v} for k, v in target.basis_reasons.items()]},
                ensure_ascii=False,
            )
            rows.append({"id": rid, "violation_type": vtype, "note_kind": kind, "split": "test_ood", "prompt": prompt, "completion": comp, "meta": {"note": note}})
            aux.append({"id": rid, "input": di.model_dump(mode="json"), "candidates": cands})
            made += 1
    d = HERE / "data"
    with (d / "test_ood.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (d / "test_ood_inputs.jsonl").open("w", encoding="utf-8") as f:
        for a in aux:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"처음 보는 문장 평가 {len(rows)}개 ->", d / "test_ood.jsonl")
    print({k: sum(1 for r in rows if r['note_kind'] == k) for k in ("free", "risky")})


if __name__ == "__main__":
    main()
