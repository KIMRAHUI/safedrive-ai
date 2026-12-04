import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\safedrive-ai")
DATASET_PATH = ROOT / "eval" / "datasets" / "video_v1.jsonl"
E1B_REPORT_PATH = ROOT / "eval" / "reports" / "e1b_flash38_v2_high_hint_dev_20261012_002833.json"
LABEL_ROOT = ROOT / "data" / "raw" / "02.라벨링데이터"
WEIGHTS_PATH = ROOT / "eval" / "yolo_feasibility" / "yolo11s.pt"
OUT_DIR = ROOT / "docs" / "experiments" / "yolo_feasibility_20261130"

VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck
THRESHOLDS = [0.1, 0.25, 0.4]
GT_VIOLATION_NAMES = {
    "중앙선침범 위반 차량(이륜차 포함)",
    "진로변경 위반 차량(이륜차 포함)",
}


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def classify_clip_group(rec: dict[str, Any]) -> str:
    gt_type = rec.get("gt_type")
    subtype = rec.get("source_subtype") or ""
    road = (rec.get("conditions") or {}).get("road_type") or ""
    if gt_type == "center_line":
        return "중앙선"
    if gt_type == "lane_change":
        if road == "터널" or "터널" in subtype:
            return "터널 진로변경"
        return "일반도로 진로변경"
    if rec["clip_id"].endswith("__neg"):
        return "음성(__neg)"
    return "음성(기타위반)"


def height_bin(h: float) -> str:
    if h < 40.0:
        return "<40px"
    if h <= 100.0:
        return "40~100px"
    return ">100px"


def pct_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.array(vals, dtype=float)
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rep = json.loads(E1B_REPORT_PATH.read_text(encoding="utf-8"))
    fn_set = {c["clip_id"] for c in rep["clips"] if c.get("decision_strict") in ("FN", "FN_FP")}

    ds_lines = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_clips = [r for r in ds_lines if r.get("split") == "dev"]

    label_dirs = {p.name: p for p in LABEL_ROOT.rglob("*") if p.is_dir() and p.name.startswith("2023")}

    model = YOLO(str(WEIGHTS_PATH))

    label_inventory: dict[str, dict[str, int]] = defaultdict(lambda: {"clips": 0, "labeled_clips": 0, "label_frames": 0, "gt_viol_frames": 0})
    frame_mismatches: list[dict[str, Any]] = []

    # Per-threshold accumulators
    det_heights_by_th: dict[float, list[float]] = {th: [] for th in THRESHOLDS}
    total_dets_by_th: dict[float, int] = {th: 0 for th in THRESHOLDS}
    total_frames_all = 0

    # GT matching records: list of dicts per GT violation box frame
    gt_records: list[dict[str, Any]] = []
    fn_clip_stats: dict[str, dict[str, Any]] = {}

    for idx, rec in enumerate(dev_clips, 1):
        cid = rec["clip_id"]
        group = classify_clip_group(rec)
        is_fn = cid in fn_set
        is_pos = rec.get("gt_type") != "none"

        label_inventory[group]["clips"] += 1
        ldir = label_dirs.get(cid)
        label_files = sorted(ldir.glob("*.json")) if ldir else []
        if ldir:
            label_inventory[group]["labeled_clips"] += 1
            label_inventory[group]["label_frames"] += len(label_files)

        # Read video frames at 5fps (videos in data/eval/videos are already 5fps)
        vpath = ROOT / rec["video_path"]
        cap = cv2.VideoCapture(str(vpath))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

        total_frames_all += len(frames)

        if ldir and len(frames) != len(label_files):
            frame_mismatches.append({"clip_id": cid, "video_frames": len(frames), "label_files": len(label_files)})

        # Run YOLO batch inference on GPU at lowest threshold 0.1
        results = model.predict(
            frames,
            conf=0.1,
            classes=VEHICLE_CLASS_IDS,
            device=0,
            verbose=False,
            batch=16,
        )

        # Parse per-frame detections
        frame_dets: list[list[tuple[list[float], float]]] = []
        for res in results:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0, 4))
            confs = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0,))
            dets_f: list[tuple[list[float], float]] = []
            for b, c in zip(boxes_xyxy, confs):
                b_list = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                c_val = float(c)
                dets_f.append((b_list, c_val))
                h_px = b_list[3] - b_list[1]
                for th in THRESHOLDS:
                    if c_val >= th:
                        total_dets_by_th[th] += 1
                        det_heights_by_th[th].append(h_px)
            frame_dets.append(dets_f)

        # Match against AI Hub GT violation vehicle boxes
        if ldir and is_pos:
            n_check = min(len(frames), len(label_files))
            clip_gt_frames = 0
            clip_matched_025 = 0
            clip_heights: list[float] = []

            for f_idx in range(n_check):
                jdata = json.loads(label_files[f_idx].read_text(encoding="utf-8"))
                anns = jdata.get("Annotation", {}).get("annotations", [])
                gt_boxes = [
                    [float(x) for x in ann["Bbox Cordinate"]]
                    for ann in anns
                    if ann.get("Object Name") in GT_VIOLATION_NAMES and len(ann.get("Bbox Cordinate", [])) == 4
                ]
                if not gt_boxes:
                    continue

                label_inventory[group]["gt_viol_frames"] += 1
                clip_gt_frames += 1

                # Usually 1 GT violation vehicle per frame; if multiple, check max IoU across GT boxes or per-frame match
                # Use primary (largest or any GT box in frame): record per GT box
                dets_f = frame_dets[f_idx]
                for gb in gt_boxes:
                    gh = gb[3] - gb[1]
                    clip_heights.append(gh)
                    matched_by_th = {}
                    for th in THRESHOLDS:
                        best_iou = 0.0
                        for db, dc in dets_f:
                            if dc >= th:
                                iou = compute_iou(gb, db)
                                if iou > best_iou:
                                    best_iou = iou
                        matched_by_th[th] = best_iou >= 0.5
                    if matched_by_th[0.25]:
                        clip_matched_025 += 1
                    gt_records.append({
                        "clip_id": cid,
                        "group": group,
                        "is_fn": is_fn,
                        "gt_height": gh,
                        "height_bin": height_bin(gh),
                        "matched": matched_by_th,
                    })

            if is_fn:
                fn_clip_stats[cid] = {
                    "group": group,
                    "gt_frames": clip_gt_frames,
                    "matched_025": clip_matched_025,
                    "recall_025": round(clip_matched_025 / clip_gt_frames, 4) if clip_gt_frames else None,
                    "mean_gt_height_px": round(float(np.mean(clip_heights)), 1) if clip_heights else None,
                }

        if idx % 14 == 0:
            print(f"Processed {idx}/{len(dev_clips)} clips...")

    def summarize_gt(subset: list[dict[str, Any]], th: float) -> dict[str, Any]:
        tot = len(subset)
        hit = sum(1 for r in subset if r["matched"][th])
        return {
            "gt_boxes": tot,
            "matched": hit,
            "recall": round(hit / tot, 4) if tot else None,
        }

    metrics_by_th: dict[str, Any] = {}
    for th in THRESHOLDS:
        fn_recs = [r for r in gt_records if r["is_fn"]]
        tp_recs = [r for r in gt_records if not r["is_fn"]]
        by_bin = {hb: summarize_gt([r for r in gt_records if r["height_bin"] == hb], th) for hb in ["<40px", "40~100px", ">100px"]}
        by_grp = {grp: summarize_gt([r for r in gt_records if r["group"] == grp], th) for grp in ["중앙선", "일반도로 진로변경", "터널 진로변경"]}
        metrics_by_th[str(th)] = {
            "all_dev_total_frames": total_frames_all,
            "all_dev_total_vehicle_dets": total_dets_by_th[th],
            "all_dev_dets_per_frame": round(total_dets_by_th[th] / total_frames_all, 3) if total_frames_all else 0.0,
            "det_box_height_px": pct_stats(det_heights_by_th[th]),
            "gt_recall_overall": summarize_gt(gt_records, th),
            "gt_recall_fn16": summarize_gt(fn_recs, th),
            "gt_recall_other_pos11": summarize_gt(tp_recs, th),
            "gt_recall_by_height_bin": by_bin,
            "gt_recall_by_group": by_grp,
        }

    fn_recall_025 = metrics_by_th["0.25"]["gt_recall_fn16"]["recall"]
    if fn_recall_025 is None:
        verdict = "판정 불가"
    elif fn_recall_025 >= 0.70:
        verdict = "B단계(크롭 확대 후 Gemini 입력) 진행 가능"
    elif fn_recall_025 >= 0.40:
        verdict = "부분적"
    else:
        verdict = "이 방식은 부적합"

    summary = {
        "weights": "yolo11s.pt",
        "fn16_clips": sorted(fn_set),
        "fn16_unlabeled_count": 16 - len(fn_clip_stats),
        "label_inventory": dict(label_inventory),
        "frame_mismatches": frame_mismatches,
        "metrics_by_threshold": metrics_by_th,
        "fn16_per_clip_025": fn_clip_stats,
        "acceptance_verdict_at_025": {
            "fn16_recall_025": fn_recall_025,
            "verdict": verdict,
        },
    }
    out_file = OUT_DIR / "yolo_eval_summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE! Verdict at conf=0.25:", summary["acceptance_verdict_at_025"])
    print("Overall recall @0.25:", metrics_by_th["0.25"]["gt_recall_overall"])
    print("FN16 recall @0.1/0.25/0.4:", [metrics_by_th[str(t)]["gt_recall_fn16"] for t in THRESHOLDS])


if __name__ == "__main__":
    main()
