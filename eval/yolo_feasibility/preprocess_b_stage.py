import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\safedrive-ai")
DATASET_PATH = ROOT / "eval" / "datasets" / "video_v1.jsonl"
WEIGHTS_PATH = ROOT / "eval" / "yolo_feasibility" / "yolo11s.pt"
B1_DIR = ROOT / "data" / "tmp" / "yolo_b1_crop"
B2_DIR = ROOT / "data" / "tmp" / "yolo_b2_boxes"
OUT_DIR = ROOT / "docs" / "experiments" / "yolo_feasibility_20261130"

VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck
CONF_THRESH = 0.25
MARGIN_RATIO = 0.15


def write_video(frames: list[np.ndarray], out_path: Path, fps: float, w: int, h: int) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for fr in frames:
        writer.write(fr)
    writer.release()


def main() -> None:
    B1_DIR.mkdir(parents=True, exist_ok=True)
    B2_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds_lines = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_clips = [r for r in ds_lines if r.get("split") == "dev"]

    det_model = YOLO(str(WEIGHTS_PATH))

    crop_meta: dict[str, dict[str, Any]] = {}
    b2_meta: dict[str, dict[str, Any]] = {}
    fallback_clips: list[str] = []

    for idx, rec in enumerate(dev_clips, 1):
        cid = rec["clip_id"]
        vpath = ROOT / rec["video_path"]
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

        # --- B1: Union crop (+15% margin) resized back to (w, h) ---
        det_results = det_model.predict(
            frames,
            conf=CONF_THRESH,
            classes=VEHICLE_CLASS_IDS,
            device=0,
            verbose=False,
            batch=16,
        )
        all_boxes: list[list[float]] = []
        for res in det_results:
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes.xyxy.cpu().numpy():
                    all_boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])

        b1_out = B1_DIR / f"{cid}.mp4"
        if not all_boxes:
            shutil.copy2(vpath, b1_out)
            fallback_clips.append(cid)
            crop_meta[cid] = {
                "crop_xyxy": [0, 0, w, h],
                "orig_w": w,
                "orig_h": h,
                "crop_w": w,
                "crop_h": h,
                "det_count": 0,
                "fallback_to_original": True,
            }
        else:
            ux1 = min(b[0] for b in all_boxes)
            uy1 = min(b[1] for b in all_boxes)
            ux2 = max(b[2] for b in all_boxes)
            uy2 = max(b[3] for b in all_boxes)
            uw = ux2 - ux1
            uh = uy2 - uy1
            cx1 = max(0, int(round(ux1 - MARGIN_RATIO * uw)))
            cy1 = max(0, int(round(uy1 - MARGIN_RATIO * uh)))
            cx2 = min(w, int(round(ux2 + MARGIN_RATIO * uw)))
            cy2 = min(h, int(round(uy2 + MARGIN_RATIO * uh)))

            cropped_frames = [
                cv2.resize(fr[cy1:cy2, cx1:cx2], (w, h), interpolation=cv2.INTER_LINEAR)
                for fr in frames
            ]
            write_video(cropped_frames, b1_out, fps, w, h)
            crop_meta[cid] = {
                "crop_xyxy": [cx1, cy1, cx2, cy2],
                "orig_w": w,
                "orig_h": h,
                "crop_w": cx2 - cx1,
                "crop_h": cy2 - cy1,
                "det_count": len(all_boxes),
                "fallback_to_original": False,
            }

        # --- B2: ByteTrack tracked boxes + #ID drawn on original frames ---
        # Create fresh tracker state per clip
        track_model = YOLO(str(WEIGHTS_PATH))
        b2_frames: list[np.ndarray] = []
        unique_ids: set[int] = set()
        total_tracked_boxes = 0
        for fr in frames:
            canvas = fr.copy()
            tr_res = track_model.track(
                fr,
                conf=CONF_THRESH,
                classes=VEHICLE_CLASS_IDS,
                tracker="bytetrack.yaml",
                persist=True,
                device=0,
                verbose=False,
            )[0]
            if tr_res.boxes is not None and len(tr_res.boxes) > 0:
                boxes = tr_res.boxes.xyxy.cpu().numpy()
                ids = tr_res.boxes.id.int().cpu().tolist() if tr_res.boxes.id is not None else list(range(1, len(boxes) + 1))
                for b, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = [int(round(v)) for v in b]
                    unique_ids.add(int(tid))
                    total_tracked_boxes += 1
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"#{tid}"
                    ty = max(18, y1 - 6)
                    cv2.putText(canvas, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            b2_frames.append(canvas)

        b2_out = B2_DIR / f"{cid}.mp4"
        write_video(b2_frames, b2_out, fps, w, h)
        b2_meta[cid] = {
            "frames": len(frames),
            "tracked_boxes": total_tracked_boxes,
            "unique_track_ids": len(unique_ids),
        }

        if idx % 14 == 0:
            print(f"Preprocessed {idx}/{len(dev_clips)} clips...")

    (B1_DIR / "crop_meta.json").write_text(json.dumps(crop_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "b1_dir": str(B1_DIR),
        "b2_dir": str(B2_DIR),
        "total_clips": len(dev_clips),
        "b1_fallback_to_original_clips": fallback_clips,
        "b1_crop_meta": crop_meta,
        "b2_track_meta": b2_meta,
    }
    (OUT_DIR / "preprocess_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PREPROCESS DONE! B1 fallbacks:", len(fallback_clips), fallback_clips)


if __name__ == "__main__":
    main()
