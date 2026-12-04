import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
if str(root / "backend") not in sys.path:
    sys.path.insert(0, str(root / "backend"))

import json
from unittest.mock import MagicMock, patch

import pytest
from eval.metrics import (
    compute_1s_rounded_iou_upper_bound,
    compute_aggregated_metrics,
    compute_temporal_iou,
    evaluate_clip_decision,
    select_primary_detection,
)
from eval.run import run_evaluation


def test_temporal_iou_and_1s_rounded_upper_bound():
    # Exact overlap: (0.0, 5.0) and (2.5, 7.5) -> intersection=2.5, union=7.5 -> IoU=1/3
    assert abs(compute_temporal_iou((0.0, 5.0), (2.5, 7.5)) - (1 / 3)) < 1e-4

    # No overlap
    assert compute_temporal_iou((0.0, 2.0), (3.0, 5.0)) == 0.0

    # 1s rounded upper bound for (3.4, 7.8) -> rounded (3.0, 8.0)
    # intersection = 7.8 - 3.4 = 4.4, union = 8.0 - 3.0 = 5.0 -> IoU = 4.4 / 5.0 = 0.88
    ub = compute_1s_rounded_iou_upper_bound(3.4, 7.8)
    assert abs(ub - 0.88) < 1e-4


def test_decision_rules_all_cases():
    # 1. TP: Positive GT, matching type, IoU >= 0.1
    primary_tp = {"violation_type": "lane_change", "confidence": 0.9, "start_time": "00:03.0", "end_time": "00:07.0"}
    res_tp = evaluate_clip_decision(primary_tp, "lane_change", 2.0, 6.0)
    assert res_tp["decision"] == "TP"
    assert res_tp["is_tp"] is True

    # 2. FN: Positive GT, primary is None
    res_fn = evaluate_clip_decision(None, "lane_change", 2.0, 6.0)
    assert res_fn["decision"] == "FN"
    assert res_fn["is_fn"] is True

    # 3. FN_FP: Positive GT, wrong type
    primary_wrong = {"violation_type": "center_line", "confidence": 0.9, "start_time": "00:03.0", "end_time": "00:07.0"}
    res_wrong = evaluate_clip_decision(primary_wrong, "lane_change", 2.0, 6.0)
    assert res_wrong["decision"] == "FN_FP"
    assert res_wrong["is_fn"] is True
    assert res_wrong["is_fp"] is True

    # 4. FN_FP: Positive GT, matching type but IoU < 0.1
    primary_low_iou = {"violation_type": "lane_change", "confidence": 0.9, "start_time": "00:10.0", "end_time": "00:12.0"}
    res_low = evaluate_clip_decision(primary_low_iou, "lane_change", 0.0, 4.0)
    assert res_low["decision"] == "FN_FP"
    assert res_low["is_fn"] is True
    assert res_low["is_fp"] is True

    # 5. TN: Negative GT, primary is None
    res_tn = evaluate_clip_decision(None, "none", 0.0, 0.0)
    assert res_tn["decision"] == "TN"
    assert res_tn["is_tn"] is True

    # 6. FP: Negative GT, primary present
    res_fp = evaluate_clip_decision(primary_tp, "none", 0.0, 0.0)
    assert res_fp["decision"] == "FP"
    assert res_fp["is_fp"] is True


def test_select_primary_detection():
    detections = [
        {"violation_type": "none", "confidence": 0.99},
        {"violation_type": "lane_change", "confidence": 0.4},  # Below 0.5 threshold
        {"violation_type": "center_line", "confidence": 0.8},
        {"violation_type": "lane_change", "confidence": 0.95},  # Winner
    ]
    primary = select_primary_detection(detections, confidence_threshold=0.5)
    assert primary is not None
    assert primary["violation_type"] == "lane_change"
    assert primary["confidence"] == 0.95


def test_fpr_by_negative_subtype():
    evaluated = [
        {"gt_type": "none", "source_subtype": "same_scene", "is_fp": True, "is_tp": False, "is_fn": False, "is_tn": False, "iou": 0.0},
        {"gt_type": "none", "source_subtype": "same_scene", "is_fp": False, "is_tp": False, "is_fn": False, "is_tn": True, "iou": 0.0},
        {"gt_type": "none", "source_subtype": "natural", "is_fp": False, "is_tp": False, "is_fn": False, "is_tn": True, "iou": 0.0},
    ]
    metrics = compute_aggregated_metrics(evaluated)
    assert metrics["fpr_by_subtype"]["same_scene"] == 0.5
    assert metrics["fpr_by_subtype"]["natural"] == 0.0
    assert metrics["fpr_by_subtype"]["other_category"] is None


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_cache_hit_skips_api_call(mock_model, mock_key, tmp_path):
    # Setup test config and dataset
    cfg_file = tmp_path / "test_config.yaml"
    cfg_file.write_text(
        "experiment: test_cache\nfps: 5.0\nmedia_resolution: low\nprompt_version: v1\nsplit: dev\nclip_ids:\n  - test_clip_1\n",
        encoding="utf-8",
    )

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    dataset_file.write_text(
        json.dumps({
            "clip_id": "test_clip_1",
            "video_path": "data/eval/videos/test1.mp4",
            "gt_type": "lane_change",
            "gt_start": 1.0,
            "gt_end": 4.0,
            "split": "dev",
            "road_type": "일반도로",
            "source_subtype": "일반도로",
        }) + "\n",
        encoding="utf-8",
    )

    # Pre-create cache file
    cache_dir = tmp_path / "data" / "eval" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Match config hash logic
    raw_str = "gemini-3.8-flash_5.0_low_v1"
    config_hash = __import__("hashlib").md5(raw_str.encode("utf-8")).hexdigest()[:12]
    hash_dir = cache_dir / config_hash
    hash_dir.mkdir(parents=True, exist_ok=True)

    cache_file = hash_dir / "test_clip_1.json"
    cache_file.write_text(
        json.dumps({
            "clip_id": "test_clip_1",
            "analysis": {
                "detections": [
                    {
                        "violation_type": "lane_change",
                        "start_time": "00:01.0",
                        "end_time": "00:04.0",
                        "confidence": 0.9,
                        "vehicle_box": [1, 2, 3, 4],
                        "plate_boxes": [],
                        "lane_marking": "white_solid",
                        "rationale": "Cached rationale",
                    }
                ],
                "video_quality_note": "정상",
            },
            "usage": {"prompt_token_count": 100, "candidates_token_count": 20, "total_token_count": 120},
            "latency": 0.5,
        }),
        encoding="utf-8",
    )

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video") as mock_analyze:
        _md_path, json_path, is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert mock_analyze.call_count == 0  # Cache hit skips API call!
    assert count == 1
    assert total == 1
    assert is_partial is False

    json_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_report["clips"][0]["cached"] is True
    assert json_report["aggregated_metrics"]["f1"] == 1.0


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_max_requests_cap_stops_execution(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_max.yaml"
    cfg_file.write_text(
        "experiment: test_max\nfps: 5.0\nmedia_resolution: low\nprompt_version: v1\nsplit: dev\nmax_requests: 1\n",
        encoding="utf-8",
    )

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "center_line", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", return_value=(mock_analysis, {}, 1, 1, {"200": 1})) as mock_analyze:
        _md_path, _json_path, is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert mock_analyze.call_count == 1  # Stopped at max_requests=1
    assert count == 1
    assert total == 2
    assert is_partial is True


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_daily_rate_limit_429_partial_report(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_429.yaml"
    cfg_file.write_text(
        "experiment: test_429\nfps: 5.0\nmedia_resolution: low\nprompt_version: v1\nsplit: dev\n",
        encoding="utf-8",
    )

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}
    err_429 = RuntimeError("Rate limit exceeded per day")

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", side_effect=[(mock_analysis, {}, 1, 1, {"200": 1}), err_429]):
        md_path, _json_path, is_partial, count, total, log_path = run_evaluation(str(cfg_file))

    assert count == 1
    assert total == 2
    assert is_partial is True

    md_content = md_path.read_text(encoding="utf-8")
    assert md_content.startswith("부분 결과: 1/2 클립")
    assert log_path.exists()


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_clip_error_continues_to_next_clip(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_err_cont.yaml"
    cfg_file.write_text("experiment: test_err_cont\nfps: 5.0\nsplit: dev\n", encoding="utf-8")

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}
    non_daily_err = ValueError("Some parsing or transient error")

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", side_effect=[non_daily_err, (mock_analysis, {}, 1, 1, {"200": 1})]):
        _md_path, json_path, _is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert count == 2
    assert total == 2
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_data["clips"][0]["decision"] == "ERROR"
    assert json_data["clips"][1]["decision"] == "TN"


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_clip_ids_order_respected(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_order.yaml"
    cfg_file.write_text(
        "experiment: test_order\nfps: 5.0\nsplit: dev\nclip_ids:\n  - clip_2\n  - clip_1\n",
        encoding="utf-8",
    )

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", return_value=(mock_analysis, {}, 1, 1, {"200": 1})):
        _, json_path, _, _, _, _ = run_evaluation(str(cfg_file))

    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    order = json_data["actual_processing_order"]
    assert order == ["clip_2", "clip_1"]


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_max_requests_counts_retries(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_retries_max.yaml"
    cfg_file.write_text("experiment: test_retries_max\nfps: 5.0\nsplit: dev\nmax_requests: 2\n", encoding="utf-8")

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", return_value=(mock_analysis, {}, 2, 2, {"200": 2})):
        _, json_path, is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert count == 1
    assert total == 2
    assert is_partial is True
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_data["total_api_calls"] == 2
    assert json_data["stop_reason"] == "max_requests cap (2) reached"


@patch("time.sleep")
@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_pm_429_waits_65s_and_retries(mock_model, mock_key, mock_sleep, tmp_path):
    from app.services.gemini import analyze_video

    mock_client = MagicMock()
    mock_file = MagicMock()
    mock_file.name = "files/test"
    mock_file.state = "ACTIVE"
    mock_file.mime_type = "video/mp4"
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value = mock_file

    class Mock429Error(Exception):
        status_code = 429

        def __str__(self):
            return "Rate limit exceeded. Resource exhausted."

    err_429 = Mock429Error()

    mock_response = MagicMock(output_text=json.dumps({"detections": [], "video_quality_note": "ok"}))
    mock_response.usage = None

    # First call returns 429, second call succeeds
    mock_client.interactions.create.side_effect = [err_429, mock_response]

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"dummy video content")

    _analysis, _usage, attempts, _reqs, _codes = analyze_video(str(dummy_video), client=mock_client)
    assert attempts == 2
    # Verify time.sleep was called with 65.0
    mock_sleep.assert_any_call(65.0)


@patch("time.time")
@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_clip_total_time_limit(mock_model, mock_key, mock_time, tmp_path):
    from app.services.gemini import analyze_video

    mock_client = MagicMock()
    # Simulate clip_start_time = 1000, then current time = 1400 (> 360s elapsed)
    mock_time.side_effect = [1000.0, 1400.0]

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"dummy video content")

    with pytest.raises(TimeoutError, match="6 minutes limit"):
        analyze_video(str(dummy_video), client=mock_client)


def test_f1_none_when_no_positive_gt():
    evaluated = [
        {"gt_type": "none", "road_type": "일반도로", "negative_kind": "same_scene", "is_fp": False, "is_tp": False, "is_fn": False, "is_tn": True, "iou": 0.0},
    ]
    metrics = compute_aggregated_metrics(evaluated)
    assert metrics["f1_by_road_type"]["일반도로"] is None
    assert metrics["f1_by_subtype"]["same_scene"] is None


def test_fpr_by_negative_kind_same_scene():
    evaluated = [
        {"gt_type": "none", "road_type": "터널", "negative_kind": "same_scene", "is_fp": False, "is_tp": False, "is_fn": False, "is_tn": True, "iou": 0.0},
    ]
    metrics = compute_aggregated_metrics(evaluated)
    assert metrics["fpr_by_subtype"]["same_scene"] == 0.0


def test_error_clip_excluded_from_recall_and_iou():
    evaluated = [
        {
            "clip_id": "err_clip",
            "gt_type": "lane_change",
            "decision": "ERROR",
            "is_tp": False,
            "is_tn": False,
            "is_fn": False,
            "is_fp": False,
            "iou": 0.0,
            "iou_upper_bound": 0.0,
        },
        {
            "clip_id": "tp_clip",
            "gt_type": "lane_change",
            "decision": "TP",
            "is_tp": True,
            "is_tn": False,
            "is_fn": False,
            "is_fp": False,
            "iou": 0.8,
            "iou_upper_bound": 0.9,
            "start_error": 0.5,
            "end_error": -0.5,
        },
    ]
    metrics = compute_aggregated_metrics(evaluated)
    assert metrics["valid_clips_count"] == 1
    assert metrics["error_clips_count"] == 1
    assert metrics["error_clip_ids"] == ["err_clip"]
    assert metrics["recall"] == 1.0  # Error clip excluded, 1 TP / (1 TP + 0 FN) = 1.0
    assert metrics["iou_all_pos_avg"] == 0.8  # 0.8 / 1 pos valid clip = 0.8 (error clip 0.0 excluded)


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_503_failures_then_success_tracker_counts(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_503_counts.yaml"
    cfg_file.write_text("experiment: test_503_counts\nfps: 5.0\nsplit: dev\n", encoding="utf-8")

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    mock_analysis = MagicMock()
    mock_analysis.model_dump.return_value = {"detections": [], "video_quality_note": "ok"}
    err_503 = RuntimeError("503 Service Unavailable")

    # Clip 1 fails 3 times (3x 503), Clip 2 fails once (1x 503) then succeeds (1x 200)
    def mock_analyze_video(*args, **kwargs):
        video_path = kwargs.get("video_path") or args[0]
        if "v1.mp4" in video_path:
            import logging
            httpx_logger = logging.getLogger("httpx")
            for _ in range(3):
                httpx_logger.info('HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/interactions "HTTP/1.1 503 Service Unavailable"')
            raise err_503
        else:
            import logging
            httpx_logger = logging.getLogger("httpx")
            httpx_logger.info('HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/interactions "HTTP/1.1 503 Service Unavailable"')
            httpx_logger.info('HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/interactions "HTTP/1.1 200 OK"')
            return (mock_analysis, {}, 2, 2, {"503": 1, "200": 1})

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", side_effect=mock_analyze_video):
        _md_path, json_path, _is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert count == 2
    assert total == 2
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    metrics = json_data["aggregated_metrics"]
    assert metrics["total_http_requests"] == 5
    assert metrics["status_code_counts"]["503"] == 4
    assert metrics["status_code_counts"]["200"] == 1


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_max_requests_strictly_enforced_across_attempts(mock_model, mock_key, tmp_path):
    cfg_file = tmp_path / "test_max_strict.yaml"
    cfg_file.write_text("experiment: test_max_strict\nfps: 5.0\nsplit: dev\nmax_requests: 3\n", encoding="utf-8")

    ds_dir = tmp_path / "eval" / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = ds_dir / "video_v1.jsonl"
    lines = [
        json.dumps({"clip_id": "clip_1", "video_path": "v1.mp4", "gt_type": "lane_change", "gt_start": 0.0, "gt_end": 2.0, "split": "dev"}),
        json.dumps({"clip_id": "clip_2", "video_path": "v2.mp4", "gt_type": "none", "gt_start": 0.0, "gt_end": 0.0, "split": "dev"}),
    ]
    dataset_file.write_text("\n".join(lines), encoding="utf-8")

    err_503 = RuntimeError("503 Service Unavailable")

    def mock_analyze_video(*args, **kwargs):
        import logging
        httpx_logger = logging.getLogger("httpx")
        for _ in range(3):
            httpx_logger.info('HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/interactions "HTTP/1.1 503 Service Unavailable"')
        raise err_503

    with patch("eval.run.ROOT_DIR", tmp_path), patch("eval.run.analyze_video", side_effect=mock_analyze_video) as mock_analyze:
        _md_path, json_path, is_partial, count, total, _ = run_evaluation(str(cfg_file))

    assert mock_analyze.call_count == 1  # Clip 2 stopped because max_requests (3) reached
    assert count == 1
    assert total == 2
    assert is_partial is True
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_data["aggregated_metrics"]["total_http_requests"] == 3


def test_box_iou_computation():
    from eval.metrics import compute_box_iou

    # Exact overlap -> 1.0
    box1 = [100, 100, 300, 300]
    assert compute_box_iou(box1, box1) == 1.0

    # Half overlap -> area1=40000, area2=40000, inter=20000, union=60000 -> 1/3
    box2 = [100, 200, 300, 400]
    assert abs(compute_box_iou(box1, box2) - (1 / 3)) < 1e-4

    # No overlap -> 0.0
    box3 = [500, 500, 700, 700]
    assert compute_box_iou(box1, box3) == 0.0


def test_strict_clip_decision_overlap_thresholds():
    from eval.metrics import evaluate_strict_clip_decision

    gt_boxes_info = {
        "fps": 5,
        "n_frames": 25,
        "frames": [
            [[100, 100, 300, 300]] for _ in range(25)
        ],
    }

    # High overlap (>= 0.3) -> decision_strict == "TP"
    primary_high = {"vehicle_box": [100, 100, 300, 300], "start_time": "00:01.0", "end_time": "00:03.0"}
    iou_val, dec_strict = evaluate_strict_clip_decision("TP", primary_high, gt_boxes_info)
    assert iou_val == 1.0
    assert dec_strict == "TP"

    # Low overlap (< 0.3) -> decision_strict == "FN_FP"
    primary_low = {"vehicle_box": [100, 250, 300, 450], "start_time": "00:01.0", "end_time": "00:03.0"}  # IoU is ~0.14
    iou_val, dec_strict = evaluate_strict_clip_decision("TP", primary_low, gt_boxes_info)
    assert iou_val is not None and iou_val < 0.3
    assert dec_strict == "FN_FP"

    # Non-TP decision remains unchanged
    iou_val, dec_strict = evaluate_strict_clip_decision("FN", None, gt_boxes_info)
    assert iou_val is None
    assert dec_strict == "FN"


def test_strict_clip_decision_predicted_frames():
    from eval.metrics import evaluate_strict_clip_decision

    # fps 5, 10 frames total, GT box [100,100,300,300] in frames 0..2 (index 0, 1, 2)
    frames = [[[100, 100, 300, 300]]] * 3 + [[]] * 7
    gt_boxes_info = {"fps": 5, "n_frames": 10, "frames": frames}

    # (a) primary start 00:00.0, end 00:00.4, box [100,100,300,300] -> box_iou 1.0, TP
    primary_a = {"start_time": "00:00.0", "end_time": "00:00.4", "vehicle_box": [100, 100, 300, 300]}
    iou_a, dec_a = evaluate_strict_clip_decision("TP", primary_a, gt_boxes_info)
    assert iou_a == 1.0
    assert dec_a == "TP"

    # (b) primary start 00:01.0, end 00:01.8, same box -> box_iou 0.0, FN_FP
    primary_b = {"start_time": "00:01.0", "end_time": "00:01.8", "vehicle_box": [100, 100, 300, 300]}
    iou_b, dec_b = evaluate_strict_clip_decision("TP", primary_b, gt_boxes_info)
    assert iou_b == 0.0
    assert dec_b == "FN_FP"


def test_strict_decision_missing_gt_boxes():
    from eval.metrics import compute_aggregated_metrics, evaluate_strict_clip_decision

    # Missing gt_boxes_info file -> returns (None, None)
    iou_val, dec_strict = evaluate_strict_clip_decision("TP", {"vehicle_box": [100, 100, 300, 300], "start_time": "00:01.0", "end_time": "00:03.0"}, None, gt_boxes_file_missing=True)
    assert iou_val is None
    assert dec_strict is None

    # Aggregated metrics with missing strict values -> strict block values are all None
    evaluated_clips = [
        {
            "clip_id": "c1",
            "decision": "TP",
            "decision_strict": None,
            "box_iou": None,
            "is_tp": True,
            "is_tn": False,
            "is_fn": False,
            "is_fp": False,
            "gt_type": "lane_change",
            "iou": 0.5,
        }
    ]
    metrics = compute_aggregated_metrics(evaluated_clips)
    assert "strict" in metrics
    assert metrics["strict"]["tp_count"] is None
    assert metrics["strict"]["f1"] is None


def test_compute_config_hash_with_hint():
    from eval.run import compute_config_hash

    assert compute_config_hash("gemini-3.5-flash-lite", 5.0, "high", "v2") == "c0e854a50a19"
    assert compute_config_hash("gemini-3.5-flash-lite", 5.0, "high", "v2", "hint3c5f88b0") == "799e2e6b99e8"



