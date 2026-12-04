from unittest.mock import MagicMock, patch

import pydantic
import pytest

from app.services.gemini import (
    VehicleTrack,
    VideoAnalysis,
    VideoAnalysisV3,
    VideoDetection,
    analyze_video,
    parse_time_to_seconds,
)


def test_parse_time_to_seconds_valid():
    assert parse_time_to_seconds("00:14") == 14.0
    assert parse_time_to_seconds("00:03.4") == 3.4
    assert parse_time_to_seconds("01:30.5") == 90.5
    assert parse_time_to_seconds("01:02:05.2") == 3725.2
    assert parse_time_to_seconds("15.8") == 15.8


def test_parse_time_to_seconds_invalid():
    with pytest.raises(ValueError):
        parse_time_to_seconds("invalid_time")
    with pytest.raises(ValueError):
        parse_time_to_seconds("12:34:56:78")
    with pytest.raises(ValueError):
        parse_time_to_seconds(None)  # type: ignore[arg-type]


def test_load_prompt_template_versions():
    from app.services.gemini import load_prompt_template

    prompt_v1 = load_prompt_template("v1")
    assert isinstance(prompt_v1, str) and len(prompt_v1) > 0

    prompt_v2 = load_prompt_template("v2")
    assert isinstance(prompt_v2, str) and len(prompt_v2) > 0

    with pytest.raises(FileNotFoundError):
        load_prompt_template("non_existent_version_12345")


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_mocked_success(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"
    mock_file.mime_type = "video/mp4"

    mock_response = MagicMock()
    expected_analysis = VideoAnalysis(
        detections=[
            VideoDetection(
                violation_type="lane_change",
                start_time="00:01.2",
                end_time="00:04.5",
                confidence=0.95,
                vehicle_box=[300, 350, 600, 700],
                plate_boxes=[],
                lane_marking="white_solid",
                rationale="Test rationale",
            )
        ],
        video_quality_note="정상 영상 품질",
    )
    mock_response.output_text = expected_analysis.model_dump_json()

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy mp4 data")

    result, _usage, attempts, _reqs, _codes = analyze_video(str(fake_video), selected_type="lane_change", fps=5.0, client=mock_client)

    assert isinstance(result, VideoAnalysis)
    assert len(result.detections) == 1
    assert result.detections[0].violation_type == "lane_change"
    assert result.detections[0].start_time == "00:01.2"
    assert attempts == 1
    mock_client.files.upload.assert_called_once_with(file=str(fake_video))
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name
    delete_cfg = mock_client.files.delete.call_args.kwargs.get("config")
    assert delete_cfg is not None
    assert delete_cfg.http_options.timeout == 30000

    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["input"][0]["processing"]["fps"] == 5.0
    assert "media_resolution" not in call_kwargs["input"][0]["processing"]


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_media_resolution_formatting(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    mock_response = MagicMock()
    expected_analysis = VideoAnalysis(detections=[], video_quality_note="ok")
    mock_response.output_text = expected_analysis.model_dump_json()

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    # 1. media_resolution specified ("high")
    analyze_video(str(fake_video), media_resolution="high", client=mock_client)
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    video_item = call_kwargs["input"][0]
    assert video_item["resolution"] == "high"
    assert "media_resolution" not in video_item["processing"]

    # 2. media_resolution empty ("")
    analyze_video(str(fake_video), media_resolution="", client=mock_client)
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    video_item = call_kwargs["input"][0]
    assert "resolution" not in video_item
    assert "media_resolution" not in video_item["processing"]


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_retry_then_success(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    err_500 = RuntimeError("500 Internal Server Error")
    err_500.status_code = 500  # type: ignore[attr-defined]

    mock_response = MagicMock()
    expected_analysis = VideoAnalysis(detections=[], video_quality_note="정상")
    mock_response.output_text = expected_analysis.model_dump_json()

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.side_effect = [err_500, mock_response]

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with patch("time.sleep", return_value=None):
        result, _, attempts, _reqs, _codes = analyze_video(str(fake_video), client=mock_client)

    assert result.video_quality_note == "정상"
    assert attempts == 2
    assert mock_client.interactions.create.call_count == 2
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_usage_tokens_extraction(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    mock_response = MagicMock()
    mock_response.output_text = '{"detections": [], "video_quality_note": "ok"}'
    mock_response.usage.total_input_tokens = 4247
    mock_response.usage.total_output_tokens = 150
    mock_response.usage.total_tokens = 4397

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    _res, usage, _attempts, _reqs, _codes = analyze_video(str(fake_video), client=mock_client)
    assert usage["prompt_token_count"] == 4247
    assert usage["candidates_token_count"] == 150
    assert usage["total_token_count"] == 4397


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_503_twice_then_200_retries_and_request_counts(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    err_503_1 = RuntimeError("503 Service Unavailable")
    err_503_1.status_code = 503  # type: ignore[attr-defined]
    err_503_2 = RuntimeError("503 Service Unavailable")
    err_503_2.status_code = 503  # type: ignore[attr-defined]

    mock_response = MagicMock()
    mock_response.output_text = '{"detections": [], "video_quality_note": "ok"}'
    mock_response.usage = None

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.side_effect = [err_503_1, err_503_2, mock_response]

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with patch("time.sleep", return_value=None):
        _res, _usage, attempts, req_count, _status_codes = analyze_video(str(fake_video), client=mock_client)

    assert attempts == 3
    assert req_count == 3
    retries_used = attempts - 1
    assert retries_used == 2


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_file_deletion_failure_flag_and_attempt_on_error(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    mock_response = MagicMock()
    mock_response.output_text = '{"detections": [], "video_quality_note": "ok"}'

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response
    mock_client.files.delete.side_effect = RuntimeError("Deletion timeout")

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    _res, usage, _attempts, _reqs, _codes = analyze_video(str(fake_video), client=mock_client)
    assert usage["deletion_failed"] is True

    # Check deletion is attempted even when API call fails
    err_500 = RuntimeError("500 Internal Server Error")
    err_500.status_code = 500  # type: ignore[attr-defined]
    mock_client.interactions.create.side_effect = err_500

    with patch("time.sleep", return_value=None), pytest.raises(RuntimeError):
        analyze_video(str(fake_video), client=mock_client)

    assert mock_client.files.delete.called


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_retry_exhausted(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    err_503 = RuntimeError("503 Service Unavailable")
    err_503.status_code = 503  # type: ignore[attr-defined]

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.side_effect = err_503

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with patch("time.sleep", return_value=None), pytest.raises(RuntimeError) as exc_info:
        analyze_video(str(fake_video), client=mock_client)

    assert "503 Service Unavailable" in str(exc_info.value)
    assert mock_client.interactions.create.call_count == 3  # Initial + 2 retries (max 3 attempts)
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_4xx_no_retry(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    err_404 = RuntimeError("404 Not Found")
    err_404.status_code = 404  # type: ignore[attr-defined]

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.side_effect = err_404

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with patch("time.sleep", return_value=None), pytest.raises(RuntimeError) as exc_info:
        analyze_video(str(fake_video), client=mock_client)

    assert "404 Not Found" in str(exc_info.value)
    assert mock_client.interactions.create.call_count == 1
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_429_daily_limit_no_retry(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    err_429 = RuntimeError("Rate limit exceeded for model gemini-3.8-flash (limit: 20 requests per day on Free Tier)")
    err_429.status_code = 429  # type: ignore[attr-defined]

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.side_effect = err_429

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with patch("time.sleep", return_value=None), pytest.raises(RuntimeError) as exc_info:
        analyze_video(str(fake_video), client=mock_client)

    assert "per day" in str(exc_info.value)
    assert mock_client.interactions.create.call_count == 1  # Daily 429 must NOT retry
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_file_state_failed(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.name = "files/failed_uri"

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "FAILED"

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with pytest.raises(RuntimeError) as exc_info:
        analyze_video(str(fake_video), client=mock_client)

    assert "File upload failed with state" in str(exc_info.value)
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_file_state_timeout(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.name = "files/processing_uri"

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "PROCESSING"

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    times = [100.0] + [100.0 + i for i in range(70)]
    with patch("time.time", side_effect=times), patch("time.sleep", return_value=None), pytest.raises(TimeoutError) as exc_info:
        analyze_video(str(fake_video), client=mock_client)

    assert "File state did not become ACTIVE within 60s" in str(exc_info.value)
    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_invalid_schema_response(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    mock_response = MagicMock()
    mock_response.output_text = '{"invalid_key": "invalid_value"}'

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    with pytest.raises(pydantic.ValidationError):
        analyze_video(str(fake_video), client=mock_client)

    assert mock_client.files.delete.call_args.kwargs["name"] == mock_file.name


def test_video_analysis_v3_schema_field_order():
    schema = VideoAnalysisV3.model_json_schema()
    props = list(schema["properties"].keys())
    assert props == ["vehicle_tracks", "detections", "video_quality_note"]
    assert props.index("vehicle_tracks") < props.index("detections")
    assert props.index("detections") < props.index("video_quality_note")
    assert schema["properties"]["vehicle_tracks"].get("maxItems") == 5


def test_video_analysis_v3_json_validation_success():
    payload = {
        "vehicle_tracks": [
            {
                "vehicle": "흰색 아반떼",
                "camera_side": "front",
                "nearest_line": "white_solid",
                "side_at_start": "좌측",
                "side_at_end": "우측",
                "crossed": True,
                "in_intersection": False,
                "note": "1차로에서 2차로로 실선을 넘어 진로변경함",
            }
        ],
        "detections": [
            {
                "violation_type": "lane_change",
                "start_time": "00:01.2",
                "end_time": "00:03.4",
                "confidence": 0.9,
                "vehicle_box": [300, 400, 500, 600],
                "plate_boxes": [],
                "lane_marking": "white_solid",
                "rationale": "실선 진로변경",
            }
        ],
        "video_quality_note": "양호",
    }
    import json
    raw_str = json.dumps(payload)
    parsed = VideoAnalysisV3.model_validate_json(raw_str)
    assert len(parsed.vehicle_tracks) == 1
    assert parsed.vehicle_tracks[0].vehicle == "흰색 아반떼"
    assert parsed.vehicle_tracks[0].crossed is True
    assert len(parsed.detections) == 1
    assert parsed.detections[0].violation_type == "lane_change"
    assert parsed.video_quality_note == "양호"


@patch("app.config.Settings.require_gemini_api_key", return_value="fake_api_key")
@patch("app.config.Settings.require_gemini_video_model", return_value="gemini-3.8-flash")
def test_analyze_video_v3_schema_selection(mock_model, mock_key, tmp_path):
    mock_file = MagicMock()
    mock_file.uri = "files/test_uri"
    mock_file.name = "files/test_uri"

    mock_response = MagicMock()
    v3_obj = VideoAnalysisV3(
        vehicle_tracks=[
            VehicleTrack(
                vehicle="검은색 그랜저",
                camera_side="front",
                nearest_line="white_solid",
                side_at_start="좌",
                side_at_end="우",
                crossed=True,
                in_intersection=False,
                note="진로변경",
            )
        ],
        detections=[],
        video_quality_note="v3 test",
    )
    mock_response.output_text = v3_obj.model_dump_json()

    mock_client = MagicMock()
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value.state = "ACTIVE"
    mock_client.interactions.create.return_value = mock_response

    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"dummy")

    # Call with prompt_version="v3"
    result_v3, _, _, _, _ = analyze_video(str(fake_video), client=mock_client, prompt_version="v3")
    assert isinstance(result_v3, VideoAnalysisV3)
    call_args_v3 = mock_client.interactions.create.call_args.kwargs
    schema_v3 = call_args_v3["response_format"]["schema"]
    assert "vehicle_tracks" in schema_v3["properties"]

    # Call with prompt_version="v2" -> must use VideoAnalysis
    v2_obj = VideoAnalysis(detections=[], video_quality_note="v2 test")
    mock_response.output_text = v2_obj.model_dump_json()
    result_v2, _, _, _, _ = analyze_video(str(fake_video), client=mock_client, prompt_version="v2")
    assert isinstance(result_v2, VideoAnalysis)
    assert not isinstance(result_v2, VideoAnalysisV3)
    call_args_v2 = mock_client.interactions.create.call_args.kwargs
    schema_v2 = call_args_v2["response_format"]["schema"]
    assert "vehicle_tracks" not in schema_v2["properties"]
    assert "detections" in schema_v2["properties"]

