import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\safedrive-ai")
from eval.run import run_evaluation

ROUND3_CONFIGS = [
    "eval/configs/b_base_r3_dev.yaml",
    "eval/configs/b1_crop_r3_dev.yaml",
    "eval/configs/b2_boxes_r3_dev.yaml",
]

OUT_FILE = Path(r"D:\safedrive-ai\docs\experiments\yolo_feasibility_20261130\b_stage_runs.json")


def main() -> None:
    data = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    done_cfgs = {r["config"] for r in runs if not r.get("is_partial")}

    for cfg in ROUND3_CONFIGS:
        if cfg in done_cfgs:
            print(f"Skipping already completed {cfg}", flush=True)
            continue
        print(f"=== Starting {cfg} ===", flush=True)
        md_p, json_p, is_partial, proc_cnt, tot_cnt, log_p = run_evaluation(cfg)
        jdata = json.loads(Path(json_p).read_text(encoding="utf-8"))
        agg = jdata.get("aggregated_metrics", {})
        stop_reason = jdata.get("stop_reason", "")
        err_cnt = agg.get("error_clips_count", 0)
        entry = {
            "config": cfg,
            "md_report": str(md_p),
            "json_report": str(json_p),
            "log_file": str(log_p),
            "is_partial": is_partial,
            "processed": proc_cnt,
            "total": tot_cnt,
            "stop_reason": stop_reason,
            "total_api_calls": jdata.get("total_api_calls"),
            "status_code_counts": agg.get("status_code_counts"),
            "error_clips_count": err_cnt,
        }
        runs.append(entry)
        OUT_FILE.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Finished {cfg}: {proc_cnt}/{tot_cnt} partial={is_partial} err={err_cnt} stop={stop_reason!r}", flush=True)

        has_429 = "429" in str(stop_reason) or "429" in str(agg.get("status_code_counts", {}))
        if not has_429:
            for c in jdata.get("clips", []):
                if "429" in str(c.get("error", "")):
                    has_429 = True
                    break
        if is_partial or has_429:
            print(f"STOPPING early due to partial={is_partial} has_429={has_429}", flush=True)
            break


if __name__ == "__main__":
    main()
