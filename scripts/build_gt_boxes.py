#!/usr/bin/env python3
"""평가셋 양성 클립의 프레임별 위반 차량 박스를 별도 파일로 만든다.

eval/datasets/video_v1.jsonl은 건드리지 않는다. 출력은 eval/datasets/video_v1_gt_boxes.json이며,
박스는 영상 크기로 정규화한 [ymin, xmin, ymax, xmax] (0~1000)이다. 프레임 번호 i는 시각 i / fps초에 해당한다.
영상 판정의 박스 일치 채점(예측 구간 안의 프레임별 정답 박스와 예측 박스의 IoU)에 쓴다.
"""

import json
import re
import sys
from pathlib import Path

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_LABEL_BASE = ROOT_DIR / "data" / "raw" / "02.라벨링데이터"
DATASET_PATH = ROOT_DIR / "eval" / "datasets" / "video_v1.jsonl"
OUTPUT_PATH = ROOT_DIR / "eval" / "datasets" / "video_v1_gt_boxes.json"
EVAL_FRAME_RATE = 5

VIOLATION_VEHICLE_NAMES = (
    "진로변경 위반 차량(이륜차 포함)",
    "중앙선침범 위반 차량(이륜차 포함)",
)


def extract_frame_num(filename: str) -> int:
    match = re.search(r"_(\d+)\.json$", filename, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def frame_boxes(label_path: Path, width: int, height: int) -> list[list[float]]:
    """한 프레임의 위반 차량 박스를 0~1000 정규화 [ymin, xmin, ymax, xmax]로 돌려준다."""
    with open(label_path, encoding="utf-8") as f:
        data = json.load(f)
    boxes: list[list[float]] = []
    for ann in data["Annotation"]["annotations"]:
        if ann.get("Annotation Type") != "Bbox" or ann.get("Object Name") not in VIOLATION_VEHICLE_NAMES:
            continue
        x1, y1, x2, y2 = ann["Bbox Cordinate"]
        if (x2 - x1) * (y2 - y1) <= 0:
            continue
        boxes.append(
            [
                round(y1 / height * 1000, 1),
                round(x1 / width * 1000, 1),
                round(y2 / height * 1000, 1),
                round(x2 / width * 1000, 1),
            ]
        )
    return boxes


def build() -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    with open(DATASET_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        if row["gt_type"] == "none":
            continue
        clip_id = row["clip_id"]
        label_dirs = [p for p in RAW_LABEL_BASE.rglob(row.get("source_clip_id") or clip_id) if p.is_dir()]
        if len(label_dirs) != 1:
            raise RuntimeError(f"label dir not unique for {clip_id}: {label_dirs}")
        label_files = sorted(label_dirs[0].glob("*.json"), key=lambda p: extract_frame_num(p.name))
        if len(label_files) != row["n_frames"]:
            raise RuntimeError(f"frame count mismatch for {clip_id}: {len(label_files)} != {row['n_frames']}")
        frames = [frame_boxes(p, row["width"], row["height"]) for p in label_files]
        result[clip_id] = {"fps": EVAL_FRAME_RATE, "n_frames": len(frames), "frames": frames}
    return result


def main() -> None:
    result = build()
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(f"clips: {len(result)}  output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
