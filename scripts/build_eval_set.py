#!/usr/bin/env python3
"""
Task T02: AI Hub 71555 교통법규 위반 라벨 파싱 및 평가 데이터셋 구축 스크립트
SPEC 10-1, 10-2, 23-3 및 docs/decisions/eval_data_audit_20261007.md 규약 준수.
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows console encoding safeguard
if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_LABEL_BASE = ROOT_DIR / "data" / "raw" / "02.라벨링데이터"
RAW_IMAGE_BASE = ROOT_DIR / "data" / "raw" / "01.원천데이터"
EVAL_DIR = ROOT_DIR / "data" / "eval"
EVAL_VIDEOS_DIR = EVAL_DIR / "videos"
DATASETS_DIR = ROOT_DIR / "eval" / "datasets"

EVAL_FRAME_RATE = int(os.environ.get("EVAL_FRAME_RATE", "5"))

VIOLATION_VEHICLE_NAMES = {
    "진로변경위반": "진로변경 위반 차량(이륜차 포함)",
    "중앙선침범": "중앙선침범 위반 차량(이륜차 포함)",
}

CATEGORY_GT_TYPE = {
    "진로변경위반": "lane_change",
    "중앙선침범": "center_line",
}


def extract_frame_num(filename: str) -> int:
    """Extract integer index from frame filename (e.g., _001.json or _01.jpg)."""
    match = re.search(r"_(\d+)\.(json|jpg|jpeg|png)$", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0


def compute_gt_interval(v_indices: list[int], fps: int = EVAL_FRAME_RATE) -> tuple[float, float]:
    """Compute (gt_start, gt_end) in seconds from violation frame indices."""
    if not v_indices:
        return (0.0, 0.0)
    gt_start = round(v_indices[0] / float(fps), 3)
    gt_end = round((v_indices[-1] + 1) / float(fps), 3)
    return (gt_start, gt_end)


def compute_gt_segments(v_indices: list[int], fps: int = EVAL_FRAME_RATE) -> list[list[float]]:
    """Group contiguous violation frame indices into time segments [seg_start, seg_end]."""
    if not v_indices:
        return []
    segments = []
    curr_seg = [v_indices[0]]
    for idx in v_indices[1:]:
        if idx == curr_seg[-1] + 1:
            curr_seg.append(idx)
        else:
            seg_start = round(curr_seg[0] / float(fps), 3)
            seg_end = round((curr_seg[-1] + 1) / float(fps), 3)
            segments.append([seg_start, seg_end])
            curr_seg = [idx]
    seg_start = round(curr_seg[0] / float(fps), 3)
    seg_end = round((curr_seg[-1] + 1) / float(fps), 3)
    segments.append([seg_start, seg_end])
    return segments


def find_longest_non_viol_run(f_records: list[dict], min_frames: int = 10) -> list[int] | None:
    """Find the single longest contiguous run of non-violation frame indices (>= min_frames)."""
    non_viol_runs = []
    curr_run = []
    for f_rec in f_records:
        if len(f_rec.get("viol_boxes", [])) == 0:
            curr_run.append(f_rec["frame_idx"])
        else:
            if len(curr_run) >= min_frames:
                non_viol_runs.append(curr_run)
            curr_run = []
    if len(curr_run) >= min_frames:
        non_viol_runs.append(curr_run)

    if not non_viol_runs:
        return None
    return max(non_viol_runs, key=len)


def select_midpoint_box(viol_frames: list[dict], midpoint_idx: int) -> list[int]:
    """Select the violation vehicle box with the largest area at frame closest to midpoint_idx."""
    if not viol_frames:
        raise ValueError("viol_frames list is empty")
    mid_rec = min(viol_frames, key=lambda r: abs(r["frame_idx"] - midpoint_idx))
    best_box = max(mid_rec["viol_boxes"], key=lambda b: b["area"])["box"]
    return best_box


def assign_stratified_splits(
    standalone_items: list[dict],
    same_scene_negatives: list[dict],
    seed: int = 42,
) -> tuple[list[dict], dict[str, str]]:
    """Assign 6:4 stratified splits by source_subtype and inherit splits for same-scene negatives."""
    random.seed(seed)

    by_subtype: dict[str, list[dict]] = {}
    for item in standalone_items:
        by_subtype.setdefault(item["source_subtype"], []).append(item)

    parent_split_map = {}
    for sub_items in by_subtype.values():
        sub_items.sort(key=lambda x: x["clip_id"])
        random.shuffle(sub_items)
        split_idx = int(len(sub_items) * 0.6)
        for idx, item in enumerate(sub_items):
            assigned_split = "dev" if idx < split_idx else "test"
            item["split"] = assigned_split
            parent_split_map[item["clip_id"]] = assigned_split

    all_final_items = list(standalone_items)
    for s_neg in same_scene_negatives:
        neg_item = s_neg["item"]
        parent_id = s_neg["parent_clip_id"]
        neg_item["split"] = parent_split_map[parent_id]
        all_final_items.append(neg_item)

    all_final_items.sort(key=lambda x: (x.get("split", ""), x.get("gt_type", ""), x.get("clip_id", "")))
    return all_final_items, parent_split_map


def find_matching_image_dir(category: str, sub_type: str, clip_id: str) -> Path:
    """Locate corresponding raw image frame folder in data/raw/01.원천데이터."""
    exact_path = RAW_IMAGE_BASE / category / sub_type / clip_id
    if exact_path.exists():
        return exact_path
    candidates = list(RAW_IMAGE_BASE.rglob(clip_id))
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.jpg")):
            return cand
    raise FileNotFoundError(f"Raw image directory not found for {category}/{sub_type}/{clip_id}")


def verify_video_with_ffprobe(video_path: Path, expected_frames: int, expected_width: int, expected_height: int) -> bool:
    """Verify generated MP4 file frame count and resolution using ffprobe (with OpenCV fallback)."""
    if not video_path.exists() or video_path.stat().st_size < 500:
        return False

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, check=False, encoding="utf-8", errors="replace")
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            if streams:
                w = int(streams[0].get("width", 0))
                h = int(streams[0].get("height", 0))
                nb_f = int(streams[0].get("nb_frames", 0))
                if w == expected_width and h == expected_height and nb_f == expected_frames:
                    return True
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nb_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return w == expected_width and h == expected_height and nb_f == expected_frames
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False


def build_mp4_from_jpgs(
    jpg_files: list[Path],
    output_mp4: Path,
    expected_width: int,
    expected_height: int,
    fps: int = EVAL_FRAME_RATE,
) -> bool:
    """Encode sequential JPG frames into MP4 using ffmpeg (libx264, yuv420p)."""
    expected_frames = len(jpg_files)
    if verify_video_with_ffprobe(output_mp4, expected_frames, expected_width, expected_height):
        return True

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        temp_mp4 = temp_dir / "temp_encode.mp4"

        for idx, jpg_file in enumerate(jpg_files, start=1):
            shutil.copy2(jpg_file, temp_dir / f"frame_{idx:04d}.jpg")

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(temp_dir / "frame_%04d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(temp_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            print(f"[FFmpeg Error] Command failed for {output_mp4.name}:\n{res.stderr}", file=sys.stderr)
            sys.exit(1)

        if not verify_video_with_ffprobe(temp_mp4, expected_frames, expected_width, expected_height):
            print(f"[Verification Error] Output MP4 {temp_mp4} failed ffprobe verification!", file=sys.stderr)
            sys.exit(1)

        shutil.move(str(temp_mp4), str(output_mp4))
        return True


def parse_clip_labels(clip_label_dir: Path, target_violation_name: str | None):
    """Parse JSON frame files in clip directory without using default fallbacks."""
    json_files = sorted(clip_label_dir.glob("*.json"), key=lambda p: extract_frame_num(p.name))
    total_frames = len(json_files)
    if total_frames == 0:
        raise ValueError(f"No JSON label files found in {clip_label_dir}")

    frames_records = []
    road_types = set()
    widths = set()
    heights = set()

    for frame_idx, jpath in enumerate(json_files):
        with open(jpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        r_type = data.get("condition", {}).get("roadType")
        if not r_type:
            raise ValueError(f"Missing roadType in {jpath}")
        road_types.add(r_type)

        w_val = data.get("Meta", {}).get("Width MAGNITUDE") or data.get(
            "Annotation", {}).get("Image information", {}).get("Image File Width")
        h_val = data.get("Meta", {}).get("Height MAGNITUDE") or data.get(
            "Annotation", {}).get("Image information", {}).get("Image File Height")

        if not w_val or not h_val:
            raise ValueError(f"Missing image resolution in {jpath}")

        width = int(w_val)
        height = int(h_val)
        widths.add(width)
        heights.add(height)

        viol_boxes = []
        if target_violation_name:
            annos = data.get("Annotation", {}).get("annotations", [])
            for ann in annos:
                if ann.get("Annotation Type") == "Bbox" and ann.get("Object Name") == target_violation_name:
                    box = ann.get("Bbox Cordinate", [])
                    if len(box) == 4:
                        x1, y1, x2, y2 = box
                        area_px = (x2 - x1) * (y2 - y1)
                        if area_px > 0:
                            ymin = max(0, min(1000, round(y1 / height * 1000)))
                            xmin = max(0, min(1000, round(x1 / width * 1000)))
                            ymax = max(0, min(1000, round(y2 / height * 1000)))
                            xmax = max(0, min(1000, round(x2 / width * 1000)))
                            norm_area = (xmax - xmin) * (ymax - ymin)
                            viol_boxes.append({
                                "box": [ymin, xmin, ymax, xmax],
                                "area": norm_area,
                            })

        frames_records.append({
            "frame_idx": frame_idx,
            "viol_boxes": viol_boxes,
        })

    if len(road_types) > 1:
        raise ValueError(f"Inconsistent roadType values in {clip_label_dir}: {road_types}")
    if len(widths) > 1 or len(heights) > 1:
        raise ValueError(f"Inconsistent resolution in {clip_label_dir}: widths={widths}, heights={heights}")

    return {
        "total_frames": total_frames,
        "road_type": road_types.pop(),
        "width": widths.pop(),
        "height": heights.pop(),
        "frames_records": frames_records,
    }


def generate_eval_dataset():
    legacy_dataset_dir = ROOT_DIR / "data" / "eval" / "datasets"
    if legacy_dataset_dir.exists():
        shutil.rmtree(legacy_dataset_dir, ignore_errors=True)

    EVAL_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    fps = EVAL_FRAME_RATE
    standalone_items = []
    same_scene_negatives = []

    target_categories = ["진로변경위반", "중앙선침범"]

    for category in target_categories:
        category_dir = RAW_LABEL_BASE / category
        if not category_dir.exists():
            continue

        gt_type = CATEGORY_GT_TYPE[category]
        violation_name = VIOLATION_VEHICLE_NAMES[category]

        clip_dirs = [p for p in category_dir.rglob("*") if p.is_dir() and any(p.glob("*.json"))]
        clip_dirs.sort(key=lambda p: p.name)

        for clip_label_dir in clip_dirs:
            clip_id = clip_label_dir.name
            sub_type = clip_label_dir.parent.name
            image_dir = find_matching_image_dir(category, sub_type, clip_id)

            jpg_files = sorted(image_dir.glob("*.jpg"), key=lambda p: extract_frame_num(p.name))
            if not jpg_files:
                raise ValueError(f"No JPG files in {image_dir}")

            label_data = parse_clip_labels(clip_label_dir, violation_name)
            width = label_data["width"]
            height = label_data["height"]
            road_type = label_data["road_type"]
            f_records = label_data["frames_records"]

            viol_frames = [r for r in f_records if len(r["viol_boxes"]) > 0]

            if viol_frames:
                out_mp4 = EVAL_VIDEOS_DIR / f"{clip_id}.mp4"
                build_mp4_from_jpgs(jpg_files, out_mp4, width, height, fps=fps)

                v_indices = [r["frame_idx"] for r in viol_frames]
                gt_start, gt_end = compute_gt_interval(v_indices, fps=fps)
                segments = compute_gt_segments(v_indices, fps=fps)

                midpoint_idx = (v_indices[0] + v_indices[-1]) // 2
                best_box = select_midpoint_box(viol_frames, midpoint_idx)

                item = {
                    "clip_id": clip_id,
                    "source_clip_id": clip_id,
                    "video_path": f"data/eval/videos/{clip_id}.mp4",
                    "gt_type": gt_type,
                    "gt_start": gt_start,
                    "gt_end": gt_end,
                    "gt_vehicle_box": best_box,
                    "gt_segments": segments,
                    "width": width,
                    "height": height,
                    "n_frames": len(jpg_files),
                    "source_subtype": sub_type,
                    "negative_kind": None,
                    "conditions": {
                        "road_type": road_type,
                        "weather": None,
                        "day_night": None,
                    },
                }
                standalone_items.append(item)

                longest_run = find_longest_non_viol_run(f_records, min_frames=10)
                if longest_run:
                    neg_clip_id = f"{clip_id}__neg"
                    neg_jpgs = jpg_files[longest_run[0] : longest_run[-1] + 1]
                    neg_mp4 = EVAL_VIDEOS_DIR / f"{neg_clip_id}.mp4"
                    build_mp4_from_jpgs(neg_jpgs, neg_mp4, width, height, fps=fps)

                    same_scene_negatives.append({
                        "parent_clip_id": clip_id,
                        "item": {
                            "clip_id": neg_clip_id,
                            "source_clip_id": clip_id,
                            "video_path": f"data/eval/videos/{neg_clip_id}.mp4",
                            "gt_type": "none",
                            "gt_start": 0.0,
                            "gt_end": 0.0,
                            "gt_vehicle_box": None,
                            "gt_segments": [],
                            "width": width,
                            "height": height,
                            "n_frames": len(neg_jpgs),
                            "source_subtype": sub_type,
                            "negative_kind": "same_scene",
                            "conditions": {
                                "road_type": road_type,
                                "weather": None,
                                "day_night": None,
                            },
                        },
                    })
            else:
                out_mp4 = EVAL_VIDEOS_DIR / f"{clip_id}.mp4"
                build_mp4_from_jpgs(jpg_files, out_mp4, width, height, fps=fps)

                standalone_items.append({
                    "clip_id": clip_id,
                    "source_clip_id": clip_id,
                    "video_path": f"data/eval/videos/{clip_id}.mp4",
                    "gt_type": "none",
                    "gt_start": 0.0,
                    "gt_end": 0.0,
                    "gt_vehicle_box": None,
                    "gt_segments": [],
                    "width": width,
                    "height": height,
                    "n_frames": len(jpg_files),
                    "source_subtype": sub_type,
                    "negative_kind": "natural",
                    "conditions": {
                        "road_type": road_type,
                        "weather": None,
                        "day_night": None,
                    },
                })

    signal_dir = RAW_LABEL_BASE / "신호위반"
    if signal_dir.exists():
        signal_clip_dirs = [p for p in signal_dir.rglob("*") if p.is_dir() and any(p.glob("*.json"))]
        signal_clip_dirs.sort(key=lambda p: p.name)

        for s_clip_dir in signal_clip_dirs:
            clip_id = s_clip_dir.name
            sub_type = s_clip_dir.parent.name
            image_dir = find_matching_image_dir("신호위반", sub_type, clip_id)

            jpg_files = sorted(image_dir.glob("*.jpg"), key=lambda p: extract_frame_num(p.name))
            if not jpg_files:
                raise ValueError(f"No JPG files in {image_dir}")

            label_data = parse_clip_labels(s_clip_dir, None)
            width = label_data["width"]
            height = label_data["height"]

            out_mp4 = EVAL_VIDEOS_DIR / f"{clip_id}.mp4"
            build_mp4_from_jpgs(jpg_files, out_mp4, width, height, fps=fps)

            standalone_items.append({
                "clip_id": clip_id,
                "source_clip_id": clip_id,
                "video_path": f"data/eval/videos/{clip_id}.mp4",
                "gt_type": "none",
                "gt_start": 0.0,
                "gt_end": 0.0,
                "gt_vehicle_box": None,
                "gt_segments": [],
                "width": width,
                "height": height,
                "n_frames": len(jpg_files),
                "source_subtype": sub_type,
                "negative_kind": "other_category",
                "conditions": {
                    "road_type": label_data["road_type"],
                    "weather": None,
                    "day_night": None,
                },
            })

    all_final_items, _ = assign_stratified_splits(standalone_items, same_scene_negatives, seed=42)

    output_jsonl = DATASETS_DIR / "video_v1.jsonl"
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for item in all_final_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    verified_count = 0
    for item in all_final_items:
        v_path = ROOT_DIR / item["video_path"]
        if verify_video_with_ffprobe(v_path, item["n_frames"], item["width"], item["height"]):
            verified_count += 1
        else:
            print(f"[Verification Fail] {v_path} failed ffprobe verification!", file=sys.stderr)

    dev_items = [it for it in all_final_items if it["split"] == "dev"]
    test_items = [it for it in all_final_items if it["split"] == "test"]

    print("\n==================================================")
    print("SafeDrive AI - Task T02 Dataset Built Successfully")
    print("==================================================")
    print(f"Dataset JSONL: {output_jsonl}")
    print(f"Total Rows in Dataset: {len(all_final_items)} (Dev: {len(dev_items)} / Test: {len(test_items)})")
    print(f"FFprobe Verified MP4 Videos: {verified_count} / {len(all_final_items)}\n")

    print("Distribution by gt_type:")
    for gt_type in ["lane_change", "center_line", "none"]:
        total_c = sum(1 for it in all_final_items if it["gt_type"] == gt_type)
        dev_c = sum(1 for it in all_final_items if it["gt_type"] == gt_type and it["split"] == "dev")
        test_c = sum(1 for it in all_final_items if it["gt_type"] == gt_type and it["split"] == "test")
        print(f"  - {gt_type:12s}: Total {total_c:2d} (Dev {dev_c:2d} / Test {test_c:2d})")

    print("\nBreakdown of negative_kind:")
    for n_kind in ["natural", "same_scene", "other_category"]:
        cnt = sum(1 for it in all_final_items if it.get("negative_kind") == n_kind)
        print(f"  - {n_kind:15s}: {cnt:2d} clips")

    print("\nDistribution Matrix (gt_type x source_subtype x split):")
    subtypes = sorted({it["source_subtype"] for it in all_final_items})
    print(f"{'source_subtype':25s} | {'gt_type':12s} | {'Total':5s} | {'Dev':4s} | {'Test':4s}")
    print("-" * 60)
    for st in subtypes:
        st_items = [it for it in all_final_items if it["source_subtype"] == st]
        gtypes = sorted({it["gt_type"] for it in st_items})
        for gt in gtypes:
            sub_gt_items = [it for it in st_items if it["gt_type"] == gt]
            tot = len(sub_gt_items)
            dev_c = sum(1 for it in sub_gt_items if it["split"] == "dev")
            test_c = sum(1 for it in sub_gt_items if it["split"] == "test")
            print(f"{st:25s} | {gt:12s} | {tot:5d} | {dev_c:4d} | {test_c:4d}")
    print("==================================================\n")


if __name__ == "__main__":
    generate_eval_dataset()
