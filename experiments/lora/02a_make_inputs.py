"""문진 답(입력) 조합을 만듭니다. 초안(정답)은 02b에서 백엔드 정해진 틀 함수로 붙입니다.

- 값은 서비스의 정해진 선택지(유형 6개, 예시 칩)와 무작위 날짜·시각 조합뿐입니다.
- 차량번호·장소는 자리표시로만 둡니다(개인정보 최소화).
- 시드 고정이라 다시 돌려도 같은 결과가 나옵니다.
"""
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(20261018)
HERE = Path(__file__).parent

# 유형과 예시 칩(화면 문구) - SPEC 14-6, 14-6-1 기준. 02b에서 백엔드 domain과 대조합니다.
TYPES = {
    "lane_change": ["방향지시등을 켜지 않았어요", "터널 안 실선 구간이었어요", "교차로 앞 실선 구간이었어요", "갑자기 끼어들어 급제동했어요"],
    "center_line": ["앞차를 추월하려고 넘어왔어요", "중앙선을 넘어 유턴했어요", "중앙선을 넘어 좌회전했어요", "마주 오던 차와 부딪힐 뻔했어요"],
    "turn_signal": ["방향지시등을 켜지 않고 차로를 바꿨어요", "방향지시등 없이 끼어들었어요"],
    "night_lights": ["밤인데 등을 모두 끈 채 달렸어요", "미등이 꺼져 있어 잘 보이지 않았어요"],
    "highway_lane": ["화물차가 1차로로 계속 달렸어요", "1차로에서 비켜 주지 않고 계속 달렸어요"],
    "other": [],  # other는 사용자가 직접 쓴 설명이 필수. 02b에서 사람이 쓴 문장을 채웁니다.
}
PER_TYPE = 50
START = datetime(2026, 1, 1)


def rand_time(night: bool) -> datetime:
    d = START + timedelta(days=random.randrange(0, 290))
    h = random.choice([19, 20, 21, 22, 23, 0, 1, 4, 5]) if night else random.randrange(6, 23)
    return d.replace(hour=h, minute=random.randrange(0, 60))


rows = []
for vtype, chips in TYPES.items():
    for i in range(PER_TYPE):
        if chips:
            k = random.choice([0, 0, 1, 1, 2])  # 칩 0~2개
            extra = random.sample(chips, k=min(k, len(chips)))
        else:
            extra = ["__HUMAN_WRITTEN__"]
        rows.append({
            "id": f"{vtype}-{i:03d}",
            "violation_type": vtype,
            "occurred_at": rand_time(vtype == "night_lights").isoformat(timespec="minutes"),
            "location": "[장소]",
            "plate_number": random.choice(["[차량번호]", "[차량번호]", None]),
            "extra_chips": extra,
        })

out = HERE / "data" / "inputs.jsonl"
out.parent.mkdir(exist_ok=True)
with out.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "개 ->", out)
