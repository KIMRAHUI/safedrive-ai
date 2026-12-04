import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.domain.violation_types import get_violation_type, is_valid_violation_type
from app.services.gemini import VideoDetection, parse_time_to_seconds

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


def get_font_path() -> Path:
    """Returns verified font path for Pillow rendering or raises FileNotFoundError."""
    if settings.EVIDENCE_FONT_PATH and settings.EVIDENCE_FONT_PATH.strip():
        custom_font = Path(settings.EVIDENCE_FONT_PATH).resolve()
        if custom_font.exists():
            return custom_font
        raise FileNotFoundError(f"Configured EVIDENCE_FONT_PATH does not exist: {custom_font}")

    bundled_font = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "NotoSansKR-Regular.ttf"
    if bundled_font.exists():
        return bundled_font

    raise FileNotFoundError(
        "Font file not found. Ensure NotoSansKR-Regular.ttf exists in backend/app/assets/fonts/ or set EVIDENCE_FONT_PATH."
    )


def _open_video_capture(video_path: str | Path) -> tuple[cv2.VideoCapture, Any]:
    """Safely opens cv2.VideoCapture on Windows even with Korean / non-ASCII file paths."""
    v_path = Path(video_path).resolve()
    if not v_path.exists():
        alt_path = ROOT_DIR / video_path
        if alt_path.exists():
            v_path = alt_path
        else:
            raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(v_path))
    if cap.isOpened():
        return cap, None

    # Fallback for Windows non-ASCII path issue in OpenCV
    tmp_dir = tempfile.TemporaryDirectory()
    tmp_video = Path(tmp_dir.name) / "temp_video.mp4"
    shutil.copy2(v_path, tmp_video)
    cap_tmp = cv2.VideoCapture(str(tmp_video))
    if not cap_tmp.isOpened():
        tmp_dir.cleanup()
        raise RuntimeError(f"Could not open video file: {video_path}")
    return cap_tmp, tmp_dir


def _save_image_bytes(image_path: str | Path, img_bytes: bytes) -> None:
    """Safely writes image bytes to disk, handling Korean directory and file paths."""
    path_obj = Path(image_path).resolve()
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    path_obj.write_bytes(img_bytes)


def get_video_meta(video_path: str | Path) -> tuple[float, float, int, int, int]:
    """Returns (duration_sec, fps, width, height, n_frames)."""
    cap, tmp_dir = _open_video_capture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or settings.VIDEO_FPS
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = (n_frames / fps) if fps > 0 else 0.0
        return duration_sec, fps, width, height, n_frames
    finally:
        cap.release()
        if tmp_dir:
            tmp_dir.cleanup()


def extract_frame(video_path: str | Path, t_sec: float, max_side: int | None = None) -> np.ndarray:
    """Extracts BGR frame at timestamp t_sec, optionally resizing if long side > max_side."""
    duration_sec, fps, width, height, n_frames = get_video_meta(video_path)
    if n_frames <= 0:
        raise RuntimeError("Video has no frames")

    frame_idx = min(n_frames - 1, max(0, round(t_sec * fps)))

    cap, tmp_dir = _open_video_capture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Could not read frame at index {frame_idx} (t_sec={t_sec})")

        h, w = frame.shape[:2]
        if max_side is not None and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            new_w = round(w * scale)
            new_h = round(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return frame
    finally:
        cap.release()
        if tmp_dir:
            tmp_dir.cleanup()


def extract_candidate_frames(
    video_path: str | Path,
    out_dir: str | Path,
    interval_sec: float | None = None,
    max_frames: int | None = None,
    max_side: int | None = None,
) -> list[dict[str, Any]]:
    """Extracts candidate frames spaced by interval_sec and saves them to out_dir as cand_{index:03d}.jpg."""
    duration_sec, fps, width, height, n_frames = get_video_meta(video_path)
    interval = interval_sec if interval_sec is not None else settings.CANDIDATE_INTERVAL_SEC
    max_f = max_frames if max_frames is not None else settings.CANDIDATE_MAX_FRAMES
    m_side = max_side if max_side is not None else settings.CANDIDATE_MAX_SIDE

    times: list[float] = []
    t = 0.0
    while t < duration_sec:
        times.append(t)
        t += interval

    if len(times) > max_f:
        new_interval = duration_sec / float(max_f)
        times = [i * new_interval for i in range(max_f)]

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, t_sec in enumerate(times):
        frame = extract_frame(video_path, t_sec, max_side=m_side)
        success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not success:
            raise RuntimeError(f"Failed to encode frame at t={t_sec}")
        file_name = f"cand_{idx:03d}.jpg"
        file_path = out_path / file_name
        _save_image_bytes(file_path, encoded.tobytes())
        results.append({
            "index": idx,
            "t_sec": round(t_sec, 2),
            "path": str(file_path),
        })
    return results


def recommended_times(
    start_sec: float, end_sec: float, duration_sec: float, fps: float = 5.0
) -> list[float]:
    """Returns list of 1 to 3 unique recommended timestamps [start, mid, end] clamped to [0, duration_sec]."""
    s_clamped = min(duration_sec, max(0.0, float(start_sec)))
    e_clamped = min(duration_sec, max(0.0, float(end_sec)))
    m_clamped = min(duration_sec, max(0.0, (s_clamped + e_clamped) / 2.0))

    candidate_times = [s_clamped, m_clamped, e_clamped]
    unique_times = []
    seen_frame_indices = set()

    for t in candidate_times:
        frame_idx = round(t * fps)
        if frame_idx not in seen_frame_indices:
            seen_frame_indices.add(frame_idx)
            unique_times.append(t)

    return unique_times


def norm_box_to_pixels(box: list[int] | tuple[int, ...], width: int, height: int) -> tuple[int, int, int, int]:
    """Converts 0-1000 normalized box [ymin, xmin, ymax, xmax] to pixel coordinates (x1, y1, x2, y2)."""
    if len(box) != 4:
        raise ValueError(f"Box must contain 4 elements [ymin, xmin, ymax, xmax], got {len(box)}")

    ymin, xmin, ymax, xmax = box
    if ymin >= ymax or xmin >= xmax:
        raise ValueError(f"Invalid box coordinates: ymin ({ymin}) >= ymax ({ymax}) or xmin ({xmin}) >= xmax ({xmax})")

    x1 = round(xmin / 1000.0 * width)
    y1 = round(ymin / 1000.0 * height)
    x2 = round(xmax / 1000.0 * width)
    y2 = round(ymax / 1000.0 * height)

    x1 = min(width, max(0, x1))
    y1 = min(height, max(0, y1))
    x2 = min(width, max(0, x2))
    y2 = min(height, max(0, y2))
    return (x1, y1, x2, y2)


def render_evidence_image(
    frame: np.ndarray,
    violation_type: str,
    t_sec: float,
    vehicle_box: list[int] | None = None,
    occurred_at: str | None = None,
    location: str | None = None,
) -> bytes:
    """Attaches top information banner, draws red vehicle box if provided, and returns JPEG bytes."""
    font_file = get_font_path()
    h, w = frame.shape[:2]

    # Draw red rectangle on frame copy first (if vehicle_box provided)
    frame_copy = frame.copy()
    if vehicle_box is not None:
        x1, y1, x2, y2 = norm_box_to_pixels(vehicle_box, w, h)
        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 0, 255), thickness=3)

    # Format text strings
    mins = int(t_sec // 60)
    secs = t_sec % 60.0
    time_str = f"{mins:02d}:{secs:04.1f}"

    if is_valid_violation_type(violation_type):
        v_name = get_violation_type(violation_type).display_name
    else:
        v_name = violation_type

    line1 = f"{v_name} · 영상 {time_str}"

    line2 = ""
    if occurred_at and location:
        line2 = f"{occurred_at} · {location}"
    elif occurred_at:
        line2 = occurred_at
    elif location:
        line2 = location

    # Font sizes proportional to frame width
    font_size_line1 = max(22, round(w * 0.024))
    font_size_line2 = max(18, round(w * 0.018))

    font_line1 = ImageFont.truetype(str(font_file), font_size_line1)
    font_line1.set_variation_by_axes([600])

    top_pad = 14
    bottom_pad = 14

    if line2:
        font_line2 = ImageFont.truetype(str(font_file), font_size_line2)
        font_line2.set_variation_by_axes([600])
        spacing = 8
        banner_height = top_pad + font_size_line1 + spacing + font_size_line2 + bottom_pad
    else:
        banner_height = top_pad + font_size_line1 + bottom_pad

    banner_bg_color = (15, 23, 42)  # Dark slate/navy (RGB)
    banner_img = Image.new("RGB", (w, banner_height), color=banner_bg_color)
    draw = ImageDraw.Draw(banner_img)

    line1_y = top_pad
    draw.text((20, line1_y), line1, fill=(255, 255, 255), font=font_line1)

    if line2:
        line2_y = top_pad + font_size_line1 + spacing
        draw.text((20, line2_y), line2, fill=(203, 213, 225), font=font_line2)

    # Convert PIL banner (RGB) to OpenCV (BGR)
    banner_bgr = np.array(banner_img)[:, :, ::-1]

    # Stack banner on top of frame
    combined = cv2.vconcat([banner_bgr, frame_copy])

    success, encoded = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise RuntimeError("Failed to encode evidence image to JPEG")
    return encoded.tobytes()


def build_recommended_evidence(
    video_path: str | Path,
    detection: dict[str, Any] | VideoDetection,
    out_dir: str | Path,
    occurred_at: str | None = None,
    location: str | None = None,
) -> list[dict[str, Any]]:
    """Generates recommended evidence images (start, mid, end) for a detection."""
    det_dict = detection.model_dump() if hasattr(detection, "model_dump") else dict(detection)

    violation_type = det_dict.get("violation_type", "lane_change")
    start_sec = parse_time_to_seconds(det_dict.get("start_time", "00:00"))
    end_sec = parse_time_to_seconds(det_dict.get("end_time", "00:00"))

    duration_sec, fps, width, height, n_frames = get_video_meta(video_path)
    rec_times = recommended_times(start_sec, end_sec, duration_sec, fps=fps)

    if len(rec_times) == 3:
        roles = ["start", "mid", "end"]
    elif len(rec_times) == 2:
        roles = ["start", "mid"]
    else:
        roles = ["mid"]

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    results = []
    for role, t_sec in zip(roles, rec_times):
        frame = extract_frame(video_path, t_sec)

        # Draw vehicle box only if EVIDENCE_DRAW_BOX setting is True and role is 'mid'
        box = det_dict.get("vehicle_box") if (settings.EVIDENCE_DRAW_BOX and role == "mid") else None
        has_box = bool(settings.EVIDENCE_DRAW_BOX and role == "mid" and box is not None)

        img_bytes = render_evidence_image(
            frame,
            violation_type=violation_type,
            t_sec=t_sec,
            vehicle_box=box,
            occurred_at=occurred_at,
            location=location,
        )

        file_name = f"evidence_{role}.jpg"
        file_path = out_path / file_name
        _save_image_bytes(file_path, img_bytes)

        results.append({
            "role": role,
            "t_sec": round(t_sec, 2),
            "path": str(file_path),
            "has_box": has_box,
        })
    return results


def build_user_evidence(
    video_path: str | Path,
    times: list[float],
    violation_type: str,
    out_dir: str | Path,
    occurred_at: str | None = None,
    location: str | None = None,
) -> list[dict[str, Any]]:
    """Generates user-selected evidence images without bounding boxes."""
    if not (1 <= len(times) <= settings.MAX_EVIDENCE_IMAGES):
        raise ValueError(f"times count must be between 1 and {settings.MAX_EVIDENCE_IMAGES}, got {len(times)}")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, t_sec in enumerate(times):
        frame = extract_frame(video_path, t_sec)
        img_bytes = render_evidence_image(
            frame,
            violation_type=violation_type,
            t_sec=t_sec,
            vehicle_box=None,
            occurred_at=occurred_at,
            location=location,
        )
        file_name = f"user_evidence_{idx + 1:02d}.jpg"
        file_path = out_path / file_name
        _save_image_bytes(file_path, img_bytes)

        results.append({
            "index": idx + 1,
            "t_sec": round(t_sec, 2),
            "path": str(file_path),
        })
    return results


def format_candidate_frames(raw_frames: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """후보 프레임 목록을 클라이언트 노출용 {frame_no: int, time: float} 규격으로 변환합니다 (path 등 내부 경로 제외)."""
    if not raw_frames:
        return []
    res = []
    for idx, f in enumerate(raw_frames, start=1):
        if not isinstance(f, dict):
            continue
        f_no = f.get("frame_no") if f.get("frame_no") is not None else f.get("index", idx)
        t_sec = f.get("time") if f.get("time") is not None else f.get("t_sec", 0.0)
        try:
            res.append({
                "frame_no": int(f_no),
                "time": round(float(t_sec), 2),
            })
        except (ValueError, TypeError):
            continue
    return res

