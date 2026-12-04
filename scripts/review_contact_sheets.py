import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Set backend in sys.path to import existing services
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.services.evidence import _open_video_capture, get_font_path, get_video_meta


def load_dataset(dataset_path: Path):
    target_clips = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("split") == "dev" and item.get("gt_type") == "lane_change":
                target_clips.append(item)
    return target_clips


def load_gt_boxes(gt_boxes_path: Path):
    with open(gt_boxes_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_flash38_results(report_path: Path):
    if not report_path.exists():
        return {}
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    results = {}
    for c in rep.get("clips", []):
        results[c.get("clip_id")] = c.get("decision", "UNKNOWN")
    return results


def make_contact_sheet(
    clip_info: dict,
    gt_clip_info: dict,
    decision: str,
    out_dir: Path,
    font_path: Path,
):
    clip_id = clip_info["clip_id"]
    video_path_rel = clip_info["video_path"]
    video_path = ROOT_DIR / video_path_rel
    gt_start = float(clip_info.get("gt_start", 0.0))
    gt_end = float(clip_info.get("gt_end", 0.0))

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    duration_sec, fps, orig_w, orig_h, n_frames = get_video_meta(video_path)
    if n_frames <= 0 or duration_sec <= 0:
        raise RuntimeError(f"Invalid video metadata: frames={n_frames}, duration={duration_sec}")

    # Interval: 0.25s if duration <= 4.0s else 0.5s
    step_sec = 0.25 if duration_sec <= 4.0 else 0.5

    # Timestamps from 0 to duration_sec
    timestamps = []
    t = 0.0
    while t <= duration_sec + 1e-5:
        timestamps.append(round(t, 3))
        t += step_sec

    # Open video capture once
    cap, tmp_dir = _open_video_capture(video_path)
    processed_tiles = []
    box_drawn_count = 0

    target_w = 480
    target_h = int(round(orig_h * (target_w / float(orig_w))))

    gt_fps = float(gt_clip_info.get("fps", 5.0))
    gt_frames = gt_clip_info.get("frames", [])

    try:
        for t_sec in timestamps:
            frame_idx = min(n_frames - 1, max(0, round(t_sec * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                # Fallback blank frame if read fails
                tile = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            else:
                tile = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

            # 3. Ground truth box matching
            has_box = False
            if gt_frames:
                # Find closest frame in gt_frames
                best_k = min(range(len(gt_frames)), key=lambda idx: abs(idx / gt_fps - t_sec))
                boxes = gt_frames[best_k]
                if boxes:
                    has_box = True
                    for box in boxes:
                        ymin, xmin, ymax, xmax = box
                        x1 = int(round(xmin * target_w / 1000.0))
                        y1 = int(round(ymin * target_h / 1000.0))
                        x2 = int(round(xmax * target_w / 1000.0))
                        y2 = int(round(ymax * target_h / 1000.0))
                        x1 = max(0, min(target_w - 1, x1))
                        y1 = max(0, min(target_h - 1, y1))
                        x2 = max(0, min(target_w - 1, x2))
                        y2 = max(0, min(target_h - 1, y2))
                        # Red box
                        cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    box_drawn_count += 1

            # 4. Yellow border if frame is within gt_start ~ gt_end
            if (gt_start - 0.05) <= t_sec <= (gt_end + 0.05):
                cv2.rectangle(tile, (0, 0), (target_w - 1, target_h - 1), (0, 255, 255), 4)

            # 2. Draw timestamp in top-left
            time_text = f"{t_sec:05.2f}s"
            # Background box for readability
            cv2.rectangle(tile, (6, 6), (135, 42), (0, 0, 0), -1)
            cv2.putText(
                tile,
                time_text,
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            processed_tiles.append(tile)
    finally:
        cap.release()
        if tmp_dir:
            tmp_dir.cleanup()

    # 5. Grid composition: 4 columns
    cols = 4
    rows = math.ceil(len(processed_tiles) / cols)
    total_slots = rows * cols
    while len(processed_tiles) < total_slots:
        processed_tiles.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))

    row_imgs = []
    for r in range(rows):
        row_slice = processed_tiles[r * cols : (r + 1) * cols]
        row_imgs.append(np.hstack(row_slice))
    grid_img = np.vstack(row_imgs)
    grid_w = grid_img.shape[1]

    # Header banner
    header_h = 64
    header_bgr = np.full((header_h, grid_w, 3), 32, dtype=np.uint8)

    header_text = (
        f"{clip_id} | 영상 길이: {duration_sec:.2f}초 | fps: {fps:.1f} | "
        f"해상도: {orig_w}x{orig_h} | 정답 구간: {gt_start:.1f}s ~ {gt_end:.1f}s | "
        f"3.8-flash 결과: {decision}"
    )

    pil_header = Image.fromarray(cv2.cvtColor(header_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_header)
    font = ImageFont.truetype(str(font_path), size=26)
    bbox = draw.textbbox((0, 0), header_text, font=font)
    text_h = bbox[3] - bbox[1]
    y_pos = max(5, (header_h - text_h) // 2)
    draw.text((20, y_pos), header_text, fill=(255, 255, 255), font=font)
    header_bgr = cv2.cvtColor(np.array(pil_header), cv2.COLOR_RGB2BGR)

    final_sheet = np.vstack([header_bgr, grid_img])

    # 6. Save image
    out_dir.mkdir(parents=True, exist_ok=True)
    out_filename = f"{clip_id}.jpg"
    out_file = out_dir / out_filename
    success, enc = cv2.imencode(".jpg", final_sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not success:
        raise RuntimeError(f"Failed to encode JPEG for {clip_id}")
    out_file.write_bytes(enc.tobytes())

    # Count of ground truth frames that have boxes in gt_boxes.json
    gt_box_frames_total = sum(1 for f in gt_frames if f)

    return {
        "clip_id": clip_id,
        "duration": duration_sec,
        "fps": fps,
        "resolution": f"{orig_w}x{orig_h}",
        "gt_interval": f"{gt_start:.1f}s ~ {gt_end:.1f}s",
        "gt_box_frames": gt_box_frames_total,
        "sheet_box_frames": box_drawn_count,
        "filename": out_filename,
    }


def main():
    dataset_path = ROOT_DIR / "eval" / "datasets" / "video_v1.jsonl"
    gt_boxes_path = ROOT_DIR / "eval" / "datasets" / "video_v1_gt_boxes.json"
    report_path = ROOT_DIR / "eval" / "reports" / "e1b_flash38_v2_high_hint_dev_20261012_002833.json"
    out_dir = ROOT_DIR / "data" / "eval" / "review" / "lane_change_20261012"

    font_path = get_font_path()

    clips = load_dataset(dataset_path)
    gt_boxes = load_gt_boxes(gt_boxes_path)
    flash38_results = load_flash38_results(report_path)

    print(f"Loaded {len(clips)} target clips.")
    summary_rows = []
    failures = []

    for clip in clips:
        cid = clip["clip_id"]
        gt_info = gt_boxes.get(cid, {})
        decision = flash38_results.get(cid, "UNKNOWN")
        try:
            row = make_contact_sheet(clip, gt_info, decision, out_dir, font_path)
            summary_rows.append(row)
            print(f"[OK] {cid} -> {row['filename']}")
        except Exception as e:
            print(f"[FAILED] {cid}: {e}", file=sys.stderr)
            failures.append((cid, str(e)))

    print("\n=== SUMMARY TABLE ===")
    print("클립 이름 | 영상 길이(초) | fps | 해상도 | 정답 구간 | 정답 박스 프레임 수 | 만든 이미지 파일명")
    for r in summary_rows:
        print(
            f"{r['clip_id']} | {r['duration']:.2f} | {r['fps']:.1f} | "
            f"{r['resolution']} | {r['gt_interval']} | {r['gt_box_frames']} | {r['filename']}"
        )

    if failures:
        print("\n=== FAILURES ===")
        for cid, err in failures:
            print(f"{cid}: {err}")
    else:
        print("\nAll clips processed successfully without error.")


if __name__ == "__main__":
    main()
