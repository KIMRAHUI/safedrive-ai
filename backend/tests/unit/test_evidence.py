import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.services.evidence import (
    build_recommended_evidence,
    build_user_evidence,
    extract_candidate_frames,
    extract_frame,
    get_video_meta,
    norm_box_to_pixels,
    recommended_times,
    render_evidence_image,
)
from app.services.gemini import VideoDetection


@pytest.fixture
def dummy_video(tmp_path):
    """Creates a 4-second dummy video (5fps, 20 frames, 320x240) in a clean temp path."""
    video_file = tmp_path / "dummy_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, 5.0, (320, 240))
    for i in range(20):
        # Create a solid color frame with changing intensity so frames differ slightly
        frame = np.full((240, 320, 3), fill_value=10 + i * 5, dtype=np.uint8)
        out.write(frame)
    out.release()
    return video_file


@pytest.fixture
def dummy_korean_video(tmp_path):
    """Creates a dummy video inside a folder path with Korean characters."""
    korean_dir = tmp_path / "한글 폴더"
    korean_dir.mkdir(parents=True, exist_ok=True)
    video_file = korean_dir / "테스트영상.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, 5.0, (320, 240))
    for i in range(20):
        frame = np.full((240, 320, 3), fill_value=20 + i * 5, dtype=np.uint8)
        out.write(frame)
    out.release()
    return video_file


def test_norm_box_to_pixels_valid():
    # Test requirement a: norm_box_to_pixels([259, 481, 445, 655], 1920, 1080) == (924, 280, 1258, 481)
    res = norm_box_to_pixels([259, 481, 445, 655], 1920, 1080)
    assert res == (924, 280, 1258, 481)


def test_norm_box_to_pixels_invalid():
    # Test requirement b: invalid box (length 3, ymin >= ymax) raises ValueError
    with pytest.raises(ValueError):
        norm_box_to_pixels([259, 481, 445], 1920, 1080)  # Length 3

    with pytest.raises(ValueError):
        norm_box_to_pixels([500, 100, 200, 400], 1920, 1080)  # ymin (500) >= ymax (200)

    with pytest.raises(ValueError):
        norm_box_to_pixels([100, 500, 300, 400], 1920, 1080)  # xmin (500) >= xmax (400)


def test_extract_candidate_frames(dummy_video, tmp_path):
    # Test requirement c: 4 sec video, 0.5s interval -> candidate frames = 8. max_frames=5 -> <= 5 frames.
    out_dir = tmp_path / "cand_test_1"
    cands = extract_candidate_frames(dummy_video, out_dir, interval_sec=0.5, max_frames=120)
    assert len(cands) == 8
    assert (out_dir / "cand_000.jpg").exists()
    assert (out_dir / "cand_007.jpg").exists()

    out_dir_max = tmp_path / "cand_test_max"
    cands_max = extract_candidate_frames(dummy_video, out_dir_max, interval_sec=0.5, max_frames=5)
    assert len(cands_max) <= 5


def test_recommended_times():
    # Test requirement d: recommended_times(1.0, 3.0, 4.0) == [1.0, 2.0, 3.0]
    rec1 = recommended_times(1.0, 3.0, 4.0, fps=5.0)
    assert rec1 == [1.0, 2.0, 3.0]

    # recommended_times(3.9, 9.0, 4.0) clamped within duration and deduplicated
    rec2 = recommended_times(3.9, 9.0, 4.0, fps=5.0)
    assert all(0.0 <= t <= 4.0 for t in rec2)
    assert len(rec2) < 3  # Deduplicated because 3.9, 3.95, 4.0 produce the same frame index at 5fps


def test_render_evidence_image(dummy_video):
    # Test requirement e: output height = frame height + banner height.
    # Red box test: pixels on red box border are red, without box those pixels are not red.
    frame = extract_frame(dummy_video, 1.0)
    h, w = frame.shape[:2]

    img_no_box_bytes = render_evidence_image(frame, "center_line", 1.0, vehicle_box=None)
    img_no_box = cv2.imdecode(np.frombuffer(img_no_box_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert img_no_box.shape[1] == w
    assert img_no_box.shape[0] > h  # Height = frame height + banner height

    banner_height = img_no_box.shape[0] - h

    box = [200, 200, 600, 600]
    img_box_bytes = render_evidence_image(frame, "center_line", 1.0, vehicle_box=box)
    img_box = cv2.imdecode(np.frombuffer(img_box_bytes, np.uint8), cv2.IMREAD_COLOR)

    # Calculate pixel coords of box top border on frame
    x1, y1, x2, y2 = norm_box_to_pixels(box, w, h)
    box_pixel_y = banner_height + y1
    box_pixel_x = x1

    # In img_box, the box border should be red (BGR: high B=0, G=0, R=255 -> high red component)
    pixel_box = img_box[box_pixel_y, box_pixel_x]
    pixel_no_box = img_no_box[box_pixel_y, box_pixel_x]

    assert pixel_box[2] > 200 and pixel_box[0] < 50  # BGR Red component is high
    assert not (pixel_no_box[2] > 200 and pixel_no_box[0] < 50)


def test_korean_font_rendering(dummy_video):
    # Test requirement f: Korean text is actually drawn (banner region is NOT a single solid color)
    frame = extract_frame(dummy_video, 1.0)
    h, w = frame.shape[:2]

    img_bytes = render_evidence_image(frame, "center_line", 1.0, occurred_at="2026-10-08 10:00", location="서울시 강남구")
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

    banner_height = img.shape[0] - h
    banner_region = img[0:banner_height, :]

    # Banner region should have variation due to white text rendered over dark background
    unique_colors = len(np.unique(banner_region.reshape(-1, 3), axis=0))
    assert unique_colors > 10  # Text rendering creates multiple color values/anti-aliasing


def test_build_recommended_evidence_box_toggle(dummy_video, tmp_path, monkeypatch):
    # Test requirement [수정 2]: True일 때 mid만 has_box True, False일 때 모두 False
    det = VideoDetection(
        violation_type="center_line",
        start_time="00:01.0",
        end_time="00:03.0",
        confidence=0.9,
        vehicle_box=[200, 200, 600, 600],
        plate_boxes=[],
        lane_marking="yellow_center",
        rationale="중앙선 침범 테스트",
    )

    # When EVIDENCE_DRAW_BOX is False
    monkeypatch.setattr(settings, "EVIDENCE_DRAW_BOX", False)
    out_dir_false = tmp_path / "rec_ev_false"
    evs_false = build_recommended_evidence(dummy_video, det, out_dir_false)
    for item in evs_false:
        assert item["has_box"] is False

    # When EVIDENCE_DRAW_BOX is True
    monkeypatch.setattr(settings, "EVIDENCE_DRAW_BOX", True)
    out_dir_true = tmp_path / "rec_ev_true"
    evs_true = build_recommended_evidence(dummy_video, det, out_dir_true)
    for item in evs_true:
        if item["role"] == "mid":
            assert item["has_box"] is True
        else:
            assert item["has_box"] is False


def test_build_user_evidence_max_limit(dummy_video, tmp_path):
    # Test requirement h: build_user_evidence: times with 5 elements (exceeding MAX_EVIDENCE_IMAGES=4) raises ValueError
    out_dir = tmp_path / "user_ev_test"
    with pytest.raises(ValueError):
        build_user_evidence(dummy_video, [0.5, 1.0, 1.5, 2.0, 2.5], "center_line", out_dir)

    # Valid times (2 elements) works
    res = build_user_evidence(dummy_video, [0.5, 1.5], "center_line", out_dir)
    assert len(res) == 2


def test_korean_path_compatibility(dummy_korean_video, tmp_path):
    # Test requirement i: functions work properly even when video file or output directory contains Korean characters
    out_dir = tmp_path / "한글 출력 폴더"

    duration_sec, fps, width, height, n_frames = get_video_meta(dummy_korean_video)
    assert duration_sec == 4.0
    assert fps == 5.0

    cands = extract_candidate_frames(dummy_korean_video, out_dir / "candidates", interval_sec=1.0)
    assert len(cands) == 4
    assert Path(cands[0]["path"]).exists()

    user_evs = build_user_evidence(dummy_korean_video, [0.4, 1.6], "center_line", out_dir / "evidence")
    assert len(user_evs) == 2
    assert Path(user_evs[0]["path"]).exists()
