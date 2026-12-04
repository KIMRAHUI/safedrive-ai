import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "backend"))

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import yaml
from eval.metrics import (
    compute_1s_rounded_iou_upper_bound,
    compute_aggregated_metrics,
    evaluate_clip_decision,
    evaluate_strict_clip_decision,
    select_primary_detection,
)

from app.config import settings
from app.services.gemini import MaxRequestsReachedError, _is_daily_rate_limit, analyze_video

logger = logging.getLogger(__name__)


def compute_file_md5(file_path: Path) -> str:
    """파일의 MD5 해시값을 계산합니다."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_config_hash(
    model: str,
    fps: float,
    media_res: str,
    prompt_ver: str,
    hint_tag: str | None = None,
    cache_tag: str | None = None,
) -> str:
    """캐시 구분용 설정 해시를 생성합니다."""
    raw_str = f"{model}_{fps}_{media_res}_{prompt_ver}"
    if hint_tag:
        raw_str += f"_{hint_tag}"
    if cache_tag:
        raw_str += f"_{cache_tag}"
    return hashlib.md5(raw_str.encode("utf-8")).hexdigest()[:12]


def load_dataset(dataset_path: Path) -> list[dict]:
    """eval/datasets/video_v1.jsonl 파일을 로드합니다."""
    clips = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                clips.append(json.loads(line))
    return clips


def run_evaluation(config_path: str | Path) -> tuple[Path, Path, bool, int, int, Path]:
    """설정 파일을 읽어 평가를 수행하고 (md_report_path, json_report_path, is_partial, processed_count, total_target_clips, log_file_path)를 반환합니다."""
    c_path = Path(config_path)
    if not c_path.exists():
        c_path = ROOT_DIR / config_path
    if not c_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(c_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    exp_name = config.get("experiment", "exp")
    fps = float(config.get("fps", settings.VIDEO_FPS))
    media_res = config.get("media_resolution", settings.VIDEO_MEDIA_RESOLUTION)
    prompt_ver = config.get("prompt_version", settings.PROMPT_VERSION)
    target_split = config.get("split", "dev")
    conf_thresh = float(config.get("confidence_threshold", 0.5))
    max_requests = config.get("max_requests")
    inter_request_delay = float(config.get("inter_request_delay", 0.0))
    clip_ids_filter = config.get("clip_ids")
    enable_langfuse = config.get("enable_langfuse", False)
    type_hint_file = config.get("type_hint_file")
    cache_tag = config.get("cache_tag")

    type_hint_map: dict[str, str] | None = None
    type_hint_md5: str | None = None
    hint_tag: str | None = None

    if type_hint_file:
        th_path = Path(type_hint_file)
        if not th_path.is_absolute():
            th_path = ROOT_DIR / type_hint_file
        if not th_path.exists():
            raise FileNotFoundError(f"Type hint file not found: {type_hint_file}")

        type_hint_md5 = compute_file_md5(th_path)
        hint_tag = f"hint{type_hint_md5[:8]}"
        type_hint_map = json.loads(th_path.read_text(encoding="utf-8"))

    timestamp_str = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT_DIR / "docs" / "agent" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / f"{exp_name}_{timestamp_str}.log"

    file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler.setFormatter(file_formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)

    model_name = config.get("model")
    if not model_name:
        model_name = settings.require_gemini_video_model()
    video_dir_override = config.get("video_dir_override")

    if enable_langfuse and (not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY):
        logger.warning("Langfuse enabled in config but LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing in environment!")

    dataset_path = ROOT_DIR / "eval" / "datasets" / "video_v1.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    gt_boxes_path = ROOT_DIR / "eval" / "datasets" / "video_v1_gt_boxes.json"
    gt_boxes_map: dict[str, Any] | None = None
    if gt_boxes_path.exists():
        try:
            gt_boxes_map = json.loads(gt_boxes_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to load GT boxes file '{gt_boxes_path}': {e}")
            gt_boxes_map = None
    else:
        logger.warning(f"GT boxes file not found: {gt_boxes_path}")

    dataset_md5 = compute_file_md5(dataset_path)
    all_clips = load_dataset(dataset_path)

    target_clips = []
    if clip_ids_filter:
        clip_map = {c["clip_id"]: c for c in all_clips}
        for cid in clip_ids_filter:
            if cid in clip_map:
                c = clip_map[cid]
                if target_split == "all" or c.get("split") == target_split:
                    target_clips.append(c)
            else:
                logger.warning(f"Clip ID '{cid}' specified in config clip_ids not found in dataset.")
    else:
        for c in all_clips:
            if target_split != "all" and c.get("split") != target_split:
                continue
            target_clips.append(c)

    if type_hint_map is not None:
        missing_clips = [c["clip_id"] for c in target_clips if c["clip_id"] not in type_hint_map]
        if missing_clips:
            raise ValueError(f"Type hint file missing {len(missing_clips)} target clip(s): {missing_clips[:5]}")

    total_target_clips = len(target_clips)
    config_hash = compute_config_hash(model_name, fps, media_res, prompt_ver, hint_tag=hint_tag, cache_tag=cache_tag)
    cache_dir = ROOT_DIR / "data" / "eval" / "cache" / config_hash
    cache_dir.mkdir(parents=True, exist_ok=True)

    evaluated_clips = []
    actual_processing_order = []
    total_api_calls = 0
    total_http_requests = 0
    deletion_failures_count = 0
    is_partial = False
    stop_reason = ""

    from app.services.gemini import HTTPXTrackerHandler
    tracker_handler = HTTPXTrackerHandler()
    httpx_logger = logging.getLogger("httpx")
    old_httpx_level = httpx_logger.level
    httpx_logger.setLevel(logging.INFO)
    httpx_logger.addHandler(tracker_handler)

    try:
        for clip in target_clips:
            effective_requests = max(total_http_requests, tracker_handler.request_count)
            if max_requests is not None and effective_requests >= max_requests:
                logger.warning(f"Reached max_requests cap ({max_requests}). Stopping further API calls.")
                is_partial = True
                stop_reason = f"max_requests cap ({max_requests}) reached"
                break

            clip_id = clip["clip_id"]
            selected_type = type_hint_map[clip_id] if type_hint_map else "auto"
            actual_processing_order.append(clip_id)
            cache_file = cache_dir / f"{clip_id}.json"

            response_data = None
            usage_data = None
            latency = 0.0
            cached = False
            requests_used = 0
            retries_used = 0

            road_type = clip.get("road_type") or clip.get("conditions", {}).get("road_type")
            negative_kind = clip.get("negative_kind")
            source_subtype = clip.get("source_subtype") or negative_kind

            if cache_file.exists():
                try:
                    cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    response_data = cached_payload.get("analysis")
                    usage_data = cached_payload.get("usage")
                    latency = cached_payload.get("latency", 0.0)
                    cached = True
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Failed to read cache file '{cache_file}': {e}. Re-analyzing...")

            if response_data is None:
                video_path = clip["video_path"]
                if video_dir_override:
                    v_dir = Path(video_dir_override)
                    if not v_dir.is_absolute():
                        v_dir = ROOT_DIR / v_dir
                    abs_video_path = v_dir / Path(video_path).name
                else:
                    abs_video_path = ROOT_DIR / video_path if not Path(video_path).is_absolute() else Path(video_path)

                req_before = tracker_handler.request_count
                t0 = time.time()
                try:
                    analysis, usage_data, attempts_made, http_req_count, _status_codes = analyze_video(
                        video_path=str(abs_video_path),
                        selected_type=selected_type,
                        fps=fps,
                        media_resolution=media_res,
                        inter_request_delay=inter_request_delay,
                        model=model_name,
                        max_requests=max_requests,
                        tracker_handler=tracker_handler,
                        prompt_version=prompt_ver,
                    )
                    latency = time.time() - t0
                    response_data = analysis.model_dump()
                    total_api_calls += attempts_made
                    clip_reqs = tracker_handler.request_count - req_before
                    requests_used = clip_reqs if clip_reqs > 0 else http_req_count
                    retries_used = max(0, requests_used - 1)
                    total_http_requests += requests_used

                    if usage_data and usage_data.get("deletion_failed"):
                        deletion_failures_count += 1

                    cache_payload = {
                        "clip_id": clip_id,
                        "analysis": response_data,
                        "usage": usage_data,
                        "latency": latency,
                        "selected_type": selected_type,
                        "cached_at": datetime.now(tz=UTC).isoformat(),
                    }
                    cache_file.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")

                except Exception as exc:  # noqa: BLE001
                    latency = time.time() - t0
                    clip_reqs = tracker_handler.request_count - req_before
                    requests_used = clip_reqs if clip_reqs > 0 else 1
                    retries_used = max(0, requests_used - 1)
                    total_http_requests += requests_used
                    total_api_calls += requests_used

                    if isinstance(exc, MaxRequestsReachedError) or "max_requests cap" in str(exc):
                        logger.warning(f"Reached max_requests cap ({max_requests}). Stopping evaluation.")
                        is_partial = True
                        stop_reason = f"max_requests cap ({max_requests}) reached"
                        break
                    elif _is_daily_rate_limit(exc):
                        logger.error(f"Daily rate limit hit on clip '{clip_id}': {exc}. Stopping evaluation.")
                        is_partial = True
                        stop_reason = "Daily rate limit 429 hit"
                        break
                    else:
                        logger.error(f"Error analyzing clip '{clip_id}': {exc}")
                        clip_record = {
                            "clip_id": clip_id,
                            "selected_type": selected_type,
                            "gt_type": clip.get("gt_type", "none"),
                            "gt_start": float(clip.get("gt_start", 0.0)),
                            "gt_end": float(clip.get("gt_end", 0.0)),
                            "road_type": road_type,
                            "negative_kind": negative_kind,
                            "source_subtype": source_subtype,
                            "cached": False,
                            "latency": latency,
                            "requests_used": requests_used,
                            "retries_used": retries_used,
                            "prompt_tokens": None,
                            "candidates_tokens": None,
                            "total_tokens": None,
                            "decision": "ERROR",
                            "box_iou": None,
                            "decision_strict": "ERROR",
                            "is_tp": False,
                            "is_tn": False,
                            "is_fn": False,
                            "is_fp": False,
                            "pred_type": "error",
                            "iou": 0.0,
                            "iou_upper_bound": 0.0,
                            "start_error": None,
                            "end_error": None,
                            "status": "error",
                            "error": str(exc),
                        }
                        evaluated_clips.append(clip_record)
                        is_partial = True
                        continue

            gt_type = clip["gt_type"]
            gt_start = float(clip.get("gt_start", 0.0))
            gt_end = float(clip.get("gt_end", 0.0))

            detections = response_data.get("detections", []) if response_data else []
            primary = select_primary_detection(detections, conf_thresh)

            eval_res = evaluate_clip_decision(primary, gt_type, gt_start, gt_end)
            eval_res["iou_upper_bound"] = compute_1s_rounded_iou_upper_bound(gt_start, gt_end) if gt_type != "none" else 0.0

            box_iou, decision_strict = evaluate_strict_clip_decision(
                eval_res["decision"],
                primary,
                gt_boxes_map.get(clip_id) if gt_boxes_map else None,
                gt_boxes_file_missing=(gt_boxes_map is None),
            )

            p_tok = usage_data.get("prompt_token_count") if usage_data else None
            c_tok = usage_data.get("candidates_token_count") if usage_data else None
            t_tok = usage_data.get("total_token_count") if usage_data else None

            clip_record = {
                "clip_id": clip_id,
                "selected_type": selected_type,
                "gt_type": gt_type,
                "gt_start": gt_start,
                "gt_end": gt_end,
                "road_type": road_type,
                "negative_kind": negative_kind,
                "source_subtype": source_subtype,
                "cached": cached,
                "latency": latency,
                "requests_used": requests_used,
                "retries_used": retries_used,
                "prompt_tokens": p_tok,
                "candidates_tokens": c_tok,
                "total_tokens": t_tok,
                "primary": primary,
                "raw_detections": detections,
                "box_iou": box_iou,
                "decision_strict": decision_strict,
                **eval_res,
            }
            evaluated_clips.append(clip_record)

    finally:
        httpx_logger.removeHandler(tracker_handler)
        httpx_logger.setLevel(old_httpx_level)

        processed_count = len(evaluated_clips)
        if processed_count < total_target_clips:
            is_partial = True

        total_http_requests = max(total_http_requests, tracker_handler.request_count)
        total_api_calls = max(total_api_calls, total_http_requests)
        status_code_counts = dict(tracker_handler.status_code_counts)

        cost_in = config.get("cost_per_1k_input_tokens")
        cost_out = config.get("cost_per_1k_output_tokens")
        aggregated = compute_aggregated_metrics(
            evaluated_clips,
            cost_in,
            cost_out,
            total_http_requests=total_http_requests,
            status_code_counts=status_code_counts,
            deletion_failures_count=deletion_failures_count,
        )

        reports_dir = ROOT_DIR / "eval" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        json_report_path = reports_dir / f"{exp_name}_{timestamp_str}.json"
        md_report_path = reports_dir / f"{exp_name}_{timestamp_str}.md"

        json_payload = {
            "config": config,
            "model_name": model_name,
            "dataset_md5": dataset_md5,
            "type_hint_file": type_hint_file if type_hint_file else None,
            "type_hint_md5": type_hint_md5 if type_hint_md5 else None,
            "is_partial": is_partial,
            "stop_reason": stop_reason,
            "processed_clips": processed_count,
            "total_target_clips": total_target_clips,
            "total_api_calls": total_api_calls,
            "actual_processing_order": actual_processing_order,
            "aggregated_metrics": aggregated,
            "clips": evaluated_clips,
        }
        json_report_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        md_lines = []
        if is_partial:
            md_lines.append(f"부분 결과: {processed_count}/{total_target_clips} 클립\n")

        md_lines.append(f"# Evaluation Report: {exp_name}\n")
        md_lines.append(f"- **Timestamp**: {timestamp_str}")
        md_lines.append(f"- **Model**: `{model_name}`")
        md_lines.append(f"- **Dataset MD5**: `{dataset_md5}`")
        md_lines.append(f"- **Processed Clips**: {processed_count} / {total_target_clips}")
        md_lines.append(f"- **Evaluated Clips (Success)**: {aggregated['valid_clips_count']}")
        md_lines.append(f"- **Error Clips**: {aggregated['error_clips_count']}")
        md_lines.append(f"- **Error Clip IDs**: {', '.join(aggregated['error_clip_ids']) if aggregated['error_clip_ids'] else 'None'}")
        md_lines.append(f"- **API Calls Made**: {total_api_calls}")
        md_lines.append(f"- **Total HTTP Requests**: {aggregated['total_http_requests']}")
        md_lines.append(f"- **HTTP Status Codes**: `{json.dumps(aggregated['status_code_counts'])}`")
        md_lines.append(f"- **Deletion Failures**: {aggregated['deletion_failures_count']}")
        md_lines.append(f"- **Actual Processing Order**: {', '.join(actual_processing_order)}")
        if stop_reason:
            md_lines.append(f"- **Stop Reason**: {stop_reason}")
        md_lines.append("\n## Aggregated Metrics\n")
        md_lines.append("| Metric | Value |")
        md_lines.append("| --- | --- |")
        md_lines.append(f"| Precision | {aggregated['precision']:.4f} |")
        md_lines.append(f"| Recall | {aggregated['recall']:.4f} |")
        md_lines.append(f"| F1 Score | {aggregated['f1']:.4f} |")
        if aggregated.get("strict") and aggregated["strict"].get("f1") is not None:
            s = aggregated["strict"]
            md_lines.append(f"| Strict F1 (Box IoU >= 0.3) | {s['f1']:.4f} (TP: {s['tp_count']}, FN: {s['fn_count']}, TN: {s['tn_count']}, FP: {s['fp_count']}) |")
        md_lines.append(f"| Temporal IoU (All Pos) | {aggregated['iou_all_pos_avg']:.4f} |")
        md_lines.append(f"| Temporal IoU (TP Only) | {aggregated['iou_tp_avg']:.4f} |")
        md_lines.append(f"| Temporal IoU Upper Bound (1s) | {aggregated['iou_upper_bound_avg']:.4f} |")
        md_lines.append(f"| Start Time Error (Mean) | {aggregated['start_error_mean']:.3f}s |")
        md_lines.append(f"| End Time Error (Mean) | {aggregated['end_error_mean']:.3f}s |")
        md_lines.append(f"| Latency p50 / p95 | {aggregated['latency_p50']:.2f}s / {aggregated['latency_p95']:.2f}s |")
        md_lines.append(f"| Total Tokens (Input / Output) | {aggregated['total_tokens']} ({aggregated['prompt_tokens']} / {aggregated['candidates_tokens']}) |")
        if aggregated["total_cost"] is not None:
            md_lines.append(f"| Estimated Total Cost | ${aggregated['total_cost']:.6f} |")

        md_lines.append("\n## False Positive Rate by Negative Subtype\n")
        md_lines.append("| Negative Subtype | FPR |")
        md_lines.append("| --- | --- |")
        for sub, fpr_val in aggregated["fpr_by_subtype"].items():
            fpr_str = f"{fpr_val:.4f}" if fpr_val is not None else "N/A"
            md_lines.append(f"| {sub} | {fpr_str} |")

        md_lines.append("\n## F1 Breakdown by Road Type\n")
        md_lines.append("| Road Type | F1 |")
        md_lines.append("| --- | --- |")
        for r_type, r_f1 in aggregated["f1_by_road_type"].items():
            r_f1_str = f"{r_f1:.4f}" if r_f1 is not None else "N/A"
            md_lines.append(f"| {r_type} | {r_f1_str} |")

        md_lines.append("\n## Clip Details\n")
        md_lines.append("| Clip ID | Decision | GT Type | Pred Type | IoU | Cached |")
        md_lines.append("| --- | --- | --- | --- | --- | --- |")
        for c in evaluated_clips:
            md_lines.append(f"| `{c['clip_id']}` | {c['decision']} | {c['gt_type']} | {c['pred_type']} | {c['iou']:.4f} | {c['cached']} |")

        md_lines.append("\n## Box Evaluation Note\n")
        md_lines.append("- **Box IoU**: 정답 바운딩 박스와의 IoU >= 0.3 조건을 적용한 strict 지표를 계산하였습니다.\n")

        md_report_path.write_text("\n".join(md_lines), encoding="utf-8")

    root_logger.removeHandler(file_handler)
    file_handler.close()

    return md_report_path, json_report_path, is_partial, processed_count, total_target_clips, log_file_path


def main():
    parser = argparse.ArgumentParser(description="SafeDrive AI Evaluation Runner")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML evaluation config file")
    args = parser.parse_args()

    md_path, json_path, _is_partial, count, total, log_path = run_evaluation(args.config)
    print(f"[SUCCESS] Evaluation finished ({count}/{total} clips processed).")
    print(f"Markdown Report: {md_path}")
    print(f"JSON Report: {json_path}")
    print(f"Log File: {log_path}")



if __name__ == "__main__":
    main()
