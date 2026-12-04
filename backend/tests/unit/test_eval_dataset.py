import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.build_eval_set import (
    assign_stratified_splits,
    compute_gt_interval,
    compute_gt_segments,
    extract_frame_num,
    find_longest_non_viol_run,
    parse_clip_labels,
    select_midpoint_box,
)

DATASET_PATH = ROOT_DIR / "eval" / "datasets" / "video_v1.jsonl"
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_extract_frame_num():
    assert extract_frame_num("frame_01.json") == 1
    assert extract_frame_num("frame_001.json") == 1
    assert extract_frame_num("frame_099.jpg") == 99
    assert extract_frame_num("frame_100.jpg") == 100


def test_compute_gt_interval():
    # 5 frames from index 5 to 9 at 5fps -> start = 5/5 = 1.0, end = (9+1)/5 = 2.0
    assert compute_gt_interval([5, 6, 7, 8, 9], fps=5) == (1.0, 2.0)
    assert compute_gt_interval([], fps=5) == (0.0, 0.0)


def test_compute_gt_segments_disconnected():
    # Two disconnected segments: [5..7] and [15..17] at 5fps
    indices = [5, 6, 7, 15, 16, 17]
    segs = compute_gt_segments(indices, fps=5)
    assert len(segs) == 2
    assert segs[0] == [1.0, 1.6]
    assert segs[1] == [3.0, 3.6]


def test_find_longest_non_viol_run_threshold():
    # 8 consecutive non-violation frames (< 10) -> returns None
    short_records = [{"frame_idx": i, "viol_boxes": []} for i in range(8)]
    assert find_longest_non_viol_run(short_records, min_frames=10) is None

    # 15 consecutive non-violation frames (>= 10) -> returns list of indices
    long_records = [{"frame_idx": i, "viol_boxes": []} for i in range(15)]
    run = find_longest_non_viol_run(long_records, min_frames=10)
    assert run is not None
    assert len(run) == 15
    assert run[0] == 0
    assert run[-1] == 14


def test_select_midpoint_box_largest_area():
    # Two boxes in midpoint frame: Box A area = 100*100 = 10000, Box B area = 200*200 = 40000
    viol_frames = [
        {
            "frame_idx": 10,
            "viol_boxes": [
                {"box": [100, 100, 200, 200], "area": 10000},
                {"box": [300, 300, 500, 500], "area": 40000},
            ],
        }
    ]
    chosen = select_midpoint_box(viol_frames, midpoint_idx=10)
    # Must pick Box B (area 40000)
    assert chosen == [300, 300, 500, 500]


def test_assign_stratified_splits_same_scene_inherit():
    standalone = [
        {"clip_id": "clip_001", "source_subtype": "typeA", "gt_type": "lane_change"},
        {"clip_id": "clip_002", "source_subtype": "typeA", "gt_type": "lane_change"},
    ]
    same_scene_negs = [
        {
            "parent_clip_id": "clip_001",
            "item": {"clip_id": "clip_001__neg", "source_subtype": "typeA", "gt_type": "none"},
        }
    ]

    all_items, parent_map = assign_stratified_splits(standalone, same_scene_negs, seed=42)

    parent_split = parent_map["clip_001"]
    neg_item = next(it for it in all_items if it["clip_id"] == "clip_001__neg")
    assert neg_item["split"] == parent_split


def test_parse_clip_labels_with_fixture(tmp_path):
    clip_dir = tmp_path / "sample_clip"
    clip_dir.mkdir(parents=True, exist_ok=True)

    fixture_json = FIXTURES_DIR / "sample_label_lane_change.json"
    assert fixture_json.exists(), f"Test fixture does not exist at {fixture_json}"

    target_json = clip_dir / "sample_001.json"
    target_json.write_text(fixture_json.read_text(encoding="utf-8"), encoding="utf-8")

    res = parse_clip_labels(clip_dir, "진로변경 위반 차량(이륜차 포함)")

    assert res["total_frames"] == 1
    assert res["road_type"] == "일반도로"
    assert res["width"] == 1280
    assert res["height"] == 720
    assert len(res["frames_records"]) == 1

    f_rec = res["frames_records"][0]
    assert f_rec["frame_idx"] == 0
    assert len(f_rec["viol_boxes"]) == 1
    assert f_rec["viol_boxes"][0]["box"] == [300, 300, 600, 600]


def test_eval_dataset_schema():
    assert DATASET_PATH.exists(), f"Evaluation dataset does not exist at {DATASET_PATH}"

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 91, f"Expected 91 rows in dataset, got {len(lines)}"

    dev_count = 0
    test_count = 0
    gt_counts = {"lane_change": 0, "center_line": 0, "none": 0}
    neg_kinds = {"natural": 0, "same_scene": 0, "other_category": 0}

    for line in lines:
        data = json.loads(line)
        assert "clip_id" in data
        assert "source_clip_id" in data
        assert "video_path" in data
        assert "gt_type" in data
        assert data["gt_type"] in ["lane_change", "center_line", "none"]
        assert "gt_start" in data
        assert "gt_end" in data
        assert "gt_vehicle_box" in data
        assert "gt_segments" in data
        assert "width" in data
        assert "height" in data
        assert "n_frames" in data
        assert "source_subtype" in data
        assert "negative_kind" in data
        assert "split" in data
        assert data["split"] in ["dev", "test"]
        assert "conditions" in data
        assert "road_type" in data["conditions"]
        assert data["conditions"]["weather"] is None
        assert data["conditions"]["day_night"] is None

        gt_counts[data["gt_type"]] += 1

        if data["gt_type"] == "none":
            assert data["negative_kind"] in ["natural", "same_scene", "other_category"]
            neg_kinds[data["negative_kind"]] += 1
            assert data["gt_vehicle_box"] is None
            assert data["gt_segments"] == []
        else:
            assert data["negative_kind"] is None
            assert isinstance(data["gt_vehicle_box"], list)
            assert len(data["gt_vehicle_box"]) == 4

        if data["split"] == "dev":
            dev_count += 1
        elif data["split"] == "test":
            test_count += 1

    assert gt_counts["lane_change"] == 25
    assert gt_counts["center_line"] == 19
    assert gt_counts["none"] == 47

    assert neg_kinds["natural"] == 1
    assert neg_kinds["same_scene"] == 16
    assert neg_kinds["other_category"] == 30

    assert dev_count == 56
    assert test_count == 35
