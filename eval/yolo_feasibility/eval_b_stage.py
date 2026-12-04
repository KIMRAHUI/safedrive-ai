import copy
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, r"D:\safedrive-ai")
from eval.metrics import (
    compute_aggregated_metrics,
    evaluate_strict_clip_decision,
    select_primary_detection,
)
from eval.yolo_feasibility.crop_transform import crop_to_original_box

ROOT = Path(r"D:\safedrive-ai")
OUT_DIR = ROOT / "docs" / "experiments" / "yolo_feasibility_20261130"
RUNS_PATH = OUT_DIR / "b_stage_runs.json"
CROP_META_PATH = ROOT / "data" / "tmp" / "yolo_b1_crop" / "crop_meta.json"
GT_BOXES_PATH = ROOT / "eval" / "datasets" / "video_v1_gt_boxes.json"
E1B_REPORT_PATH = ROOT / "eval" / "reports" / "e1b_flash38_v2_high_hint_dev_20261012_002833.json"


def type_group(clip: dict[str, Any]) -> str:
    gt_type = clip.get("gt_type")
    if gt_type == "center_line":
        return "center_line"
    if gt_type == "lane_change":
        road = clip.get("road_type") or ""
        sub = clip.get("source_subtype") or ""
        if road == "터널" or "터널" in sub:
            return "tunnel_lane_change"
        return "road_lane_change"
    return "negative"


def reevaluate_b1_with_inverse_crop(
    clips: list[dict[str, Any]],
    crop_meta: dict[str, Any],
    gt_boxes_map: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    updated = []
    for c in clips:
        c2 = copy.deepcopy(c)
        cid = c2["clip_id"]
        meta = crop_meta[cid]
        cxy = meta["crop_xyxy"]
        w, h = float(meta["orig_w"]), float(meta["orig_h"])

        new_raw = []
        for det in c2.get("raw_detections") or []:
            d2 = dict(det)
            if isinstance(d2.get("vehicle_box"), list) and len(d2["vehicle_box"]) == 4:
                d2["vehicle_box"] = crop_to_original_box(d2["vehicle_box"], cxy, w, h)
            new_raw.append(d2)
        c2["raw_detections"] = new_raw

        primary = select_primary_detection(new_raw, 0.5)
        c2["primary"] = primary
        box_iou, decision_strict = evaluate_strict_clip_decision(
            c2["decision"],
            primary,
            gt_boxes_map.get(cid),
            gt_boxes_file_missing=False,
        )
        c2["box_iou"] = box_iou
        c2["decision_strict"] = decision_strict
        updated.append(c2)

    agg = compute_aggregated_metrics(updated, None, None)
    return updated, agg


def summarize_run(name: str, variant: str, round_num: int, clips: list[dict[str, Any]], agg: dict[str, Any], run_meta: dict[str, Any], raw_json: dict[str, Any]) -> dict[str, Any]:
    st = agg["strict"]
    s_tp = st["tp_count"]
    s_fn = st["fn_count"]
    s_fp = st["fp_count"]
    s_tn = st["tn_count"]
    prec = st["precision"]
    rec = st["recall"]
    f1 = st["f1"]

    by_grp = defaultdict(int)
    for c in clips:
        if c.get("decision_strict") == "TP":
            by_grp[type_group(c)] += 1

    in_tok = sum(c.get("prompt_tokens") or 0 for c in clips)
    out_tok = sum(c.get("candidates_tokens") or 0 for c in clips)
    tot_tok = sum(c.get("total_tokens") or 0 for c in clips)

    return {
        "name": name,
        "variant": variant,
        "round": round_num,
        "tp": s_tp,
        "fn": s_fn,
        "fp": s_fp,
        "tn": s_tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp_center_line": by_grp["center_line"],
        "tp_road_lane_change": by_grp["road_lane_change"],
        "tp_tunnel_lane_change": by_grp["tunnel_lane_change"],
        "api_calls": run_meta.get("total_api_calls"),
        "status_code_counts": run_meta.get("status_code_counts"),
        "tokens": {"input": in_tok, "output": out_tok, "total": tot_tok},
        "clip_decisions": {c["clip_id"]: c["decision_strict"] for c in clips},
    }


def main() -> None:
    runs_info = json.loads(RUNS_PATH.read_text(encoding="utf-8"))["runs"]
    crop_meta = json.loads(CROP_META_PATH.read_text(encoding="utf-8"))
    gt_boxes_map = json.loads(GT_BOXES_PATH.read_text(encoding="utf-8"))
    e1b = json.loads(E1B_REPORT_PATH.read_text(encoding="utf-8"))
    fn16 = sorted(c["clip_id"] for c in e1b["clips"] if c.get("decision_strict") in ("FN", "FN_FP"))

    run_summaries = []
    for rm in runs_info:
        jdata = json.loads(Path(rm["json_report"]).read_text(encoding="utf-8"))
        cfg_name = Path(rm["config"]).stem  # e.g. b_base_r1_dev
        parts = cfg_name.split("_")
        if parts[0] == "b":
            variant = "base"
            round_num = int(parts[2][1:])
        elif parts[0] == "b1":
            variant = "b1_crop"
            round_num = int(parts[2][1:])
        else:
            variant = "b2_boxes"
            round_num = int(parts[2][1:])

        clips = jdata["clips"]
        agg = jdata["aggregated_metrics"]
        if variant == "b1_crop":
            clips, agg = reevaluate_b1_with_inverse_crop(clips, crop_meta, gt_boxes_map)

        run_summaries.append(summarize_run(cfg_name, variant, round_num, clips, agg, rm, jdata))

    # Per-variant aggregation across completed rounds
    variant_stats: dict[str, Any] = {}
    for var in ("base", "b1_crop", "b2_boxes"):
        v_runs = [r for r in run_summaries if r["variant"] == var]
        if not v_runs:
            continue
        def stats(key: str) -> dict[str, float]:
            vals = [r[key] for r in v_runs]
            return {
                "mean": round(sum(vals) / len(vals), 4),
                "min": min(vals),
                "max": max(vals),
                "range": round(max(vals) - min(vals), 4),
            }
        variant_stats[var] = {
            "rounds_completed": len(v_runs),
            "tp": stats("tp"),
            "fn": stats("fn"),
            "fp": stats("fp"),
            "tn": stats("tn"),
            "precision": stats("precision"),
            "recall": stats("recall"),
            "f1": stats("f1"),
            "tp_center_line_mean": round(sum(r["tp_center_line"] for r in v_runs) / len(v_runs), 2),
            "tp_road_lane_change_mean": round(sum(r["tp_road_lane_change"] for r in v_runs) / len(v_runs), 2),
            "tp_tunnel_lane_change_mean": round(sum(r["tp_tunnel_lane_change"] for r in v_runs) / len(v_runs), 2),
        }

    # Acceptance criteria (a)(b)(c) on completed rounds
    base_st = variant_stats["base"]
    verdicts: dict[str, Any] = {}
    for var in ("b1_crop", "b2_boxes"):
        vst = variant_stats[var]
        diff_tp = round(vst["tp"]["mean"] - base_st["tp"]["mean"], 4)
        diff_fp = round(vst["fp"]["mean"] - base_st["fp"]["mean"], 4)
        base_tp_range = base_st["tp"]["range"]
        pass_a = diff_tp >= 3.0
        pass_b = diff_fp <= 2.0
        pass_c = diff_tp > base_tp_range
        verdicts[var] = {
            "a_diff_tp": diff_tp,
            "a_pass": pass_a,
            "b_diff_fp": diff_fp,
            "b_pass": pass_b,
            "c_base_tp_range": base_tp_range,
            "c_pass": pass_c,
            "verdict": "개선" if (pass_a and pass_b and pass_c) else "개선 증거 없음",
        }

    # Clip-level comparison across completed 2 rounds (threshold: >=2 hits out of 2 completed rounds)
    pos_cids = [c["clip_id"] for c in e1b["clips"] if c.get("gt_type") != "none"]
    def hit_count(var: str, cid: str) -> int:
        return sum(1 for r in run_summaries if r["variant"] == var and r["clip_decisions"].get(cid) == "TP")

    clip_cmp: dict[str, Any] = {}
    for var in ("b1_crop", "b2_boxes"):
        n_rounds = variant_stats[var]["rounds_completed"]
        need = 2  # >=2 hits
        var_win = [cid for cid in pos_cids if hit_count(var, cid) >= need and hit_count("base", cid) < need]
        base_win = [cid for cid in pos_cids if hit_count("base", cid) >= need and hit_count(var, cid) < need]
        fn16_hits = [cid for cid in fn16 if hit_count(var, cid) >= need]
        clip_cmp[var] = {
            "var_ge2_base_lt2": var_win,
            "base_ge2_var_lt2": base_win,
            "fn16_ge2_hits": fn16_hits,
            "fn16_ge2_count": len(fn16_hits),
        }
    clip_cmp["base_fn16_ge2_hits"] = [cid for cid in fn16 if hit_count("base", cid) >= 2]

    out = {
        "runs": [{k: v for k, v in r.items() if k != "clip_decisions"} for r in run_summaries],
        "variant_stats": variant_stats,
        "acceptance_verdicts_partial_2rounds": verdicts,
        "clip_level_comparison": clip_cmp,
    }
    (OUT_DIR / "b_stage_eval_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
