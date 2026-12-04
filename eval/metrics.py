from typing import Any


def compute_temporal_iou(interval_a: tuple[float, float], interval_b: tuple[float, float]) -> float:
    """두 시간 구간의 IoU (Intersection over Union)를 계산합니다."""
    a0, a1 = interval_a
    b0, b1 = interval_b

    intersection = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)

    if union <= 0.0:
        return 0.0
    return intersection / union


def compute_1s_rounded_iou_upper_bound(gt_start: float, gt_end: float) -> float:
    """정답 구간을 1초 단위로 반올림했을 때의 이론상 최대 IoU를 계산합니다."""
    rounded_start = float(round(gt_start))
    rounded_end = float(round(gt_end))
    return compute_temporal_iou((gt_start, gt_end), (rounded_start, rounded_end))


def parse_time_str_to_seconds(time_str: str) -> float:
    """시간 문자열(MM:SS.s 또는 SS.s)을 초 단위 float로 변환합니다."""
    if not isinstance(time_str, str):
        return 0.0
    parts = time_str.strip().split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        elif len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    except (ValueError, TypeError):
        pass
    return 0.0


def select_primary_detection(detections: list[dict[str, Any]], confidence_threshold: float = 0.5) -> dict[str, Any] | None:
    """confidence_threshold 이상이고 violation_type != 'none'인 탐지 중 가장 confidence가 높은 것을 선택합니다."""
    candidates = [
        d
        for d in detections
        if d.get("violation_type") not in ("none", None) and float(d.get("confidence", 0.0)) >= confidence_threshold
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: float(d.get("confidence", 0.0)))


def evaluate_clip_decision(
    primary: dict[str, Any] | None,
    gt_type: str,
    gt_start: float,
    gt_end: float,
) -> dict[str, Any]:
    """클립별 판정 결과를 계산합니다 (TP, TN, FN, FP, FN_FP)."""
    if gt_type != "none":
        # Positive Clip
        if primary is None:
            return {
                "decision": "FN",
                "is_tp": False,
                "is_tn": False,
                "is_fn": True,
                "is_fp": False,
                "iou": 0.0,
                "start_error": None,
                "end_error": None,
                "pred_type": "none",
            }

        pred_type = primary.get("violation_type", "none")
        pred_start = parse_time_str_to_seconds(primary.get("start_time", "0"))
        pred_end = parse_time_str_to_seconds(primary.get("end_time", "0"))
        iou = compute_temporal_iou((pred_start, pred_end), (gt_start, gt_end))

        if pred_type == gt_type and iou >= 0.1:
            return {
                "decision": "TP",
                "is_tp": True,
                "is_tn": False,
                "is_fn": False,
                "is_fp": False,
                "iou": iou,
                "start_error": pred_start - gt_start,
                "end_error": pred_end - gt_end,
                "pred_type": pred_type,
            }
        else:
            return {
                "decision": "FN_FP",
                "is_tp": False,
                "is_tn": False,
                "is_fn": True,
                "is_fp": True,
                "iou": iou,
                "start_error": None,
                "end_error": None,
                "pred_type": pred_type,
            }
    else:
        # Negative Clip
        if primary is None:
            return {
                "decision": "TN",
                "is_tp": False,
                "is_tn": True,
                "is_fn": False,
                "is_fp": False,
                "iou": 0.0,
                "start_error": None,
                "end_error": None,
                "pred_type": "none",
            }
        else:
            pred_type = primary.get("violation_type", "none")
            return {
                "decision": "FP",
                "is_tp": False,
                "is_tn": False,
                "is_fn": False,
                "is_fp": True,
                "iou": 0.0,
                "start_error": None,
                "end_error": None,
                "pred_type": pred_type,
            }


def compute_box_iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """두 2D 바운딩 박스 [ymin, xmin, ymax, xmax]의 IoU를 계산합니다."""
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    y1_a, x1_a, y2_a, x2_a = [float(v) for v in box_a]
    y1_b, x1_b, y2_b, x2_b = [float(v) for v in box_b]

    inter_y1 = max(y1_a, y1_b)
    inter_x1 = max(x1_a, x1_b)
    inter_y2 = min(y2_a, y2_b)
    inter_x2 = min(x2_a, x2_b)

    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_area = inter_h * inter_w

    area_a = max(0.0, y2_a - y1_a) * max(0.0, x2_a - x1_a)
    area_b = max(0.0, y2_b - y1_b) * max(0.0, x2_b - x1_b)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def evaluate_strict_clip_decision(
    decision: str,
    primary: dict[str, Any] | None,
    gt_boxes_info: dict[str, Any] | None,
    gt_boxes_file_missing: bool = False,
) -> tuple[float | None, str | None]:
    """기존 판정이 TP인 클립에 대해 모델이 예측한 구간에서 정답 박스와의 IoU를 계산하고 decision_strict를 결정합니다."""
    if gt_boxes_file_missing:
        return None, None

    if decision != "TP":
        return None, decision

    vehicle_box = primary.get("vehicle_box") if primary else None
    if not vehicle_box or len(vehicle_box) != 4 or not gt_boxes_info:
        return 0.0, "FN_FP"

    pred_start = parse_time_str_to_seconds(primary.get("start_time", "0"))
    pred_end = parse_time_str_to_seconds(primary.get("end_time", "0"))

    fps = float(gt_boxes_info.get("fps", 5))
    frames = gt_boxes_info.get("frames", [])
    n_frames = len(frames)

    if n_frames == 0:
        return 0.0, "FN_FP"

    lo = max(0, round(pred_start * fps))
    hi = min(n_frames - 1, round(pred_end * fps))

    if lo > hi:
        return 0.0, "FN_FP"

    max_box_iou = 0.0
    for idx in range(lo, hi + 1):
        if idx < n_frames:
            for gt_box in frames[idx]:
                iou_val = compute_box_iou(vehicle_box, gt_box)
                max_box_iou = max(max_box_iou, iou_val)

    decision_strict = "TP" if max_box_iou >= 0.3 else "FN_FP"
    return max_box_iou, decision_strict


def compute_percentile(values: list[float], percentile: float) -> float:
    """순수 정렬 기반 지연시간 백분위수(p50, p95)를 계산합니다."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_vals):
        return sorted_vals[-1]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def compute_aggregated_metrics(
    evaluated_clips: list[dict[str, Any]],
    cost_per_1k_input: float | None = None,
    cost_per_1k_output: float | None = None,
    total_http_requests: int = 0,
    status_code_counts: dict[str, int] | None = None,
    deletion_failures_count: int = 0,
) -> dict[str, Any]:
    """전체 클립 판정 결과를 집계하여 F1, IoU, 오탐률, 토큰, 비용 지표를 계산합니다. (ERROR 클립 제외)"""
    total_clips = len(evaluated_clips)
    valid_clips = [c for c in evaluated_clips if c.get("decision") != "ERROR"]
    error_clips = [c for c in evaluated_clips if c.get("decision") == "ERROR"]

    tp_count = sum(1 for c in valid_clips if c.get("is_tp"))
    tn_count = sum(1 for c in valid_clips if c.get("is_tn"))
    fn_count = sum(1 for c in valid_clips if c.get("is_fn"))
    fp_count = sum(1 for c in valid_clips if c.get("is_fp"))

    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
    recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    pos_clips = [c for c in valid_clips if c.get("gt_type") != "none"]
    iou_all_pos_avg = sum(c["iou"] for c in pos_clips) / len(pos_clips) if pos_clips else 0.0

    tp_clips = [c for c in valid_clips if c.get("is_tp")]
    iou_tp_avg = sum(c["iou"] for c in tp_clips) / len(tp_clips) if tp_clips else 0.0

    iou_upper_bounds = [c["iou_upper_bound"] for c in pos_clips if "iou_upper_bound" in c]
    iou_upper_bound_avg = sum(iou_upper_bounds) / len(iou_upper_bounds) if iou_upper_bounds else 0.0

    start_errors = [c["start_error"] for c in tp_clips if c.get("start_error") is not None]
    end_errors = [c["end_error"] for c in tp_clips if c.get("end_error") is not None]
    start_error_mean = sum(start_errors) / len(start_errors) if start_errors else 0.0
    end_error_mean = sum(end_errors) / len(end_errors) if end_errors else 0.0

    # 음성 종류별 오탐률 (FPR by negative subtype)
    neg_clips = [c for c in valid_clips if c.get("gt_type") == "none"]
    fpr_by_subtype: dict[str, float | None] = {}
    for sub in ("same_scene", "natural", "other_category"):
        if sub == "other_category":
            sub_clips = [
                c for c in neg_clips
                if (c.get("negative_kind") or c.get("source_subtype")) not in ("same_scene", "natural")
            ]
        else:
            sub_clips = [
                c for c in neg_clips
                if (c.get("negative_kind") == sub or c.get("source_subtype") == sub)
            ]

        if sub_clips:
            fpr_by_subtype[sub] = sum(1 for c in sub_clips if c.get("is_fp")) / len(sub_clips)
        else:
            fpr_by_subtype[sub] = None

    # 도로 종류별 F1 (road_type breakdown) - 양성 GT 없으면 None
    road_types = {c.get("road_type") for c in valid_clips if c.get("road_type")}
    f1_by_road_type: dict[str, float | None] = {}
    for r_type in sorted(road_types):
        r_clips = [c for c in valid_clips if c.get("road_type") == r_type]
        pos_gt = sum(1 for c in r_clips if c.get("gt_type", "none") != "none")
        if pos_gt == 0:
            f1_by_road_type[r_type] = None
        else:
            r_tp = sum(1 for c in r_clips if c.get("is_tp"))
            r_fp = sum(1 for c in r_clips if c.get("is_fp"))
            r_fn = sum(1 for c in r_clips if c.get("is_fn"))
            p = r_tp / (r_tp + r_fp) if (r_tp + r_fp) > 0 else 0.0
            r = r_tp / (r_tp + r_fn) if (r_tp + r_fn) > 0 else 0.0
            f1_by_road_type[r_type] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # subtype별 F1 - 양성 GT 없으면 None
    subtypes = {
        c.get("negative_kind") or c.get("source_subtype")
        for c in valid_clips
        if c.get("negative_kind") or c.get("source_subtype")
    }
    f1_by_subtype: dict[str, float | None] = {}
    for st in sorted(subtypes):
        st_clips = [
            c for c in valid_clips
            if c.get("negative_kind") == st or c.get("source_subtype") == st
        ]
        pos_gt = sum(1 for c in st_clips if c.get("gt_type", "none") != "none")
        if pos_gt == 0:
            f1_by_subtype[st] = None
        else:
            st_tp = sum(1 for c in st_clips if c.get("is_tp"))
            st_fp = sum(1 for c in st_clips if c.get("is_fp"))
            st_fn = sum(1 for c in st_clips if c.get("is_fn"))
            p = st_tp / (st_tp + st_fp) if (st_tp + st_fp) > 0 else 0.0
            r = st_tp / (st_tp + st_fn) if (st_tp + st_fn) > 0 else 0.0
            f1_by_subtype[st] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # 시스템 지표 (토큰, 요청, 지연시간)
    total_requests = sum(c.get("requests_used", 1) for c in valid_clips if not c.get("cached", False))
    total_retries = sum(c.get("retries_used", 0) for c in valid_clips if not c.get("cached", False))

    prompt_tokens_list = [c.get("prompt_tokens") for c in evaluated_clips if c.get("prompt_tokens") is not None]
    candidates_tokens_list = [c.get("candidates_tokens") for c in evaluated_clips if c.get("candidates_tokens") is not None]
    total_tokens_list = [c.get("total_tokens") for c in evaluated_clips if c.get("total_tokens") is not None]

    prompt_tokens = sum(prompt_tokens_list) if prompt_tokens_list else 0
    candidates_tokens = sum(candidates_tokens_list) if candidates_tokens_list else 0
    total_tokens = sum(total_tokens_list) if total_tokens_list else 0

    latencies = [c["latency"] for c in evaluated_clips if c.get("latency") is not None]
    latency_p50 = compute_percentile(latencies, 50.0)
    latency_p95 = compute_percentile(latencies, 95.0)

    cost: float | None = None
    if cost_per_1k_input is not None and cost_per_1k_output is not None:
        cost = (prompt_tokens / 1000.0) * cost_per_1k_input + (candidates_tokens / 1000.0) * cost_per_1k_output

    strict_metrics: dict[str, Any]
    if any(c.get("decision_strict") is None for c in valid_clips) or not valid_clips:
        strict_metrics = {
            "tp_count": None,
            "fn_count": None,
            "tn_count": None,
            "fp_count": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    else:
        s_tp = sum(1 for c in valid_clips if c.get("decision_strict") == "TP")
        s_tn = sum(1 for c in valid_clips if c.get("decision_strict") == "TN")
        s_fn = sum(1 for c in valid_clips if c.get("decision_strict") in ("FN", "FN_FP"))
        s_fp = sum(1 for c in valid_clips if c.get("decision_strict") in ("FP", "FN_FP"))

        s_prec = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
        s_rec = s_tp / (s_tp + s_fn) if (s_tp + s_fn) > 0 else 0.0
        s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0

        strict_metrics = {
            "tp_count": s_tp,
            "fn_count": s_fn,
            "tn_count": s_tn,
            "fp_count": s_fp,
            "precision": s_prec,
            "recall": s_rec,
            "f1": s_f1,
        }

    return {
        "total_clips": total_clips,
        "valid_clips_count": len(valid_clips),
        "error_clips_count": len(error_clips),
        "error_clip_ids": [c["clip_id"] for c in error_clips],
        "tp_count": tp_count,
        "tn_count": tn_count,
        "fn_count": fn_count,
        "fp_count": fp_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "strict": strict_metrics,
        "iou_all_pos_avg": iou_all_pos_avg,
        "iou_tp_avg": iou_tp_avg,
        "iou_upper_bound_avg": iou_upper_bound_avg,
        "start_error_mean": start_error_mean,
        "end_error_mean": end_error_mean,
        "fpr_by_subtype": fpr_by_subtype,
        "f1_by_road_type": f1_by_road_type,
        "f1_by_subtype": f1_by_subtype,
        "total_requests": total_requests,
        "total_retries": total_retries,
        "total_http_requests": total_http_requests,
        "status_code_counts": status_code_counts or {},
        "deletion_failures_count": deletion_failures_count,
        "prompt_tokens": prompt_tokens,
        "candidates_tokens": candidates_tokens,
        "total_tokens": total_tokens,
        "latency_p50": latency_p50,
        "latency_p95": latency_p95,
        "total_cost": cost,
    }
