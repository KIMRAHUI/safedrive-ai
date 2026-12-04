import base64
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
from google import genai
from pydantic import BaseModel, Field

# Setup backend imports
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.config import settings
from app.services.evidence import _open_video_capture, get_video_meta


class VehicleStatus(BaseModel):
    vehicle: str = Field(description="차량 설명 (차종, 색상 등)")
    frame_a: str = Field(description="프레임 A에서의 차로 위치 및 차선 상대 위치")
    frame_b: str = Field(description="프레임 B에서의 차로 위치 및 차선 상대 위치")
    frame_c: str = Field(description="프레임 C에서의 차로 위치 및 차선 상대 위치")
    line_type: str = Field(description="가장 가까운 차선의 종류 (백색 실선/백색 점선/황색 중앙선)")
    changed_lane: bool = Field(description="A와 C 사이에 차선을 가로질러 차로를 바꿨는지 여부")
    note: str = Field(description="한 문장 설명")


class KeyframeProbeResponse(BaseModel):
    vehicles: list[VehicleStatus] = Field(description="화면에 보이는 다른 차량 목록 (최대 5대)")
    answer: str = Field(description="차선을 가로질러 차로를 바꾼 차량 유무에 대한 최종 답변")


class HTTPXTrackerHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.request_count = 0
        self.status_code_counts: dict[str, int] = {}

    def emit(self, record: logging.LogRecord):
        msg = record.getMessage()
        if "HTTP Request:" in msg:
            self.request_count += 1
            import re
            m = re.search(r'"HTTP/\S+\s+(\d+)', msg)
            if m:
                code = m.group(1)
                self.status_code_counts[code] = self.status_code_counts.get(code, 0) + 1


def format_time_str(t_sec: float) -> str:
    m = int(t_sec // 60)
    s = t_sec % 60
    return f"{m:02d}:{s:04.1f}"


def extract_and_save_frame(video_path: Path, t_sec: float, out_path: Path, fps: float, n_frames: int):
    frame_idx = min(n_frames - 1, max(0, round(t_sec * fps)))
    cap, tmp_dir = _open_video_capture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to read frame at t={t_sec}s (index={frame_idx}) from {video_path}")
        success, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not success:
            raise RuntimeError(f"Failed to encode frame to JPEG: {out_path}")
        out_path.write_bytes(enc.tobytes())
    finally:
        cap.release()
        if tmp_dir:
            tmp_dir.cleanup()


def main():
    target_clip_ids = [
        "20230222_터널내진로변경위반_0000000014",
        "20230222_일반도로진로변경위반_0000000017",
    ]

    dataset_path = ROOT_DIR / "eval" / "datasets" / "video_v1.jsonl"
    clip_map = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("clip_id") in target_clip_ids:
                clip_map[item["clip_id"]] = item

    out_dir = ROOT_DIR / "data" / "eval" / "review" / "keyframe_probe_20261012"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Gemini client
    api_key = settings.require_gemini_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options=genai.types.HttpOptions(
            retry_options=genai.types.HttpRetryOptions(attempts=1)
        ),
    )
    if hasattr(client, "interactions") and hasattr(client.interactions, "sdk_configuration"):
        client.interactions.sdk_configuration.retry_config = None

    tracker = HTTPXTrackerHandler()
    httpx_logger = logging.getLogger("httpx")
    httpx_logger.setLevel(logging.INFO)
    httpx_logger.addHandler(tracker)

    results_summary = []
    model_id = "gemini-3.5-flash-lite"

    question_text = (
        "세 장은 같은 블랙박스 영상의 시간순 프레임입니다. 화면에 보이는 다른 차량(최대 5대)마다 "
        "프레임 A, B, C에서 각각 어느 차로에 있는지, 가장 가까운 차선의 종류(백색 실선/백색 점선/황색 중앙선)와 "
        "그 선의 왼쪽·오른쪽·선 위 중 어디인지 적으세요. 그다음 A와 C 사이에 차선을 가로질러 차로를 바꾼 차량이 있는지 답하세요."
    )

    for cid in target_clip_ids:
        clip_info = clip_map[cid]
        video_path = ROOT_DIR / clip_info["video_path"]
        duration_sec, fps, w, h, n_frames = get_video_meta(video_path)

        t_a = 0.0
        t_b = duration_sec / 2.0
        t_c = max(0.0, duration_sec - 0.1)

        str_a = format_time_str(t_a)
        str_b = format_time_str(t_b)
        str_c = format_time_str(t_c)

        path_a = out_dir / f"{cid}_frame_a.jpg"
        path_b = out_dir / f"{cid}_frame_b.jpg"
        path_c = out_dir / f"{cid}_frame_c.jpg"

        extract_and_save_frame(video_path, t_a, path_a, fps, n_frames)
        extract_and_save_frame(video_path, t_b, path_b, fps, n_frames)
        extract_and_save_frame(video_path, t_c, path_c, fps, n_frames)

        b64_a = base64.b64encode(path_a.read_bytes()).decode("utf-8")
        b64_b = base64.b64encode(path_b.read_bytes()).decode("utf-8")
        b64_c = base64.b64encode(path_c.read_bytes()).decode("utf-8")

        input_items = [
            {"type": "text", "text": f"프레임 A ({str_a})"},
            {"type": "image", "data": b64_a, "mime_type": "image/jpeg"},
            {"type": "text", "text": f"프레임 B ({str_b})"},
            {"type": "image", "data": b64_b, "mime_type": "image/jpeg"},
            {"type": "text", "text": f"프레임 C ({str_c})"},
            {"type": "image", "data": b64_c, "mime_type": "image/jpeg"},
            {"type": "text", "text": question_text},
        ]

        print(f"Calling Gemini API for {cid}...")
        try:
            response = client.interactions.create(
                model=model_id,
                input=input_items,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": KeyframeProbeResponse.model_json_schema(),
                },
                timeout=120,
            )
            output_text = getattr(response, "output_text", "")
            parsed_obj = KeyframeProbeResponse.model_validate_json(output_text)

            usage_obj = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
            p_tokens = getattr(usage_obj, "total_input_tokens", None) or getattr(usage_obj, "prompt_token_count", None)

            record = {
                "clip_id": cid,
                "model": model_id,
                "prompt_tokens": p_tokens,
                "frames": {
                    "frame_a": {"timestamp": str_a, "file": path_a.name},
                    "frame_b": {"timestamp": str_b, "file": path_b.name},
                    "frame_c": {"timestamp": str_c, "file": path_c.name},
                },
                "response": parsed_obj.model_dump(),
            }

            out_json = out_dir / f"{cid}.json"
            out_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[SUCCESS] {cid} -> prompt_tokens: {p_tokens}")
            results_summary.append((cid, p_tokens, parsed_obj.model_dump()))

        except Exception as e:
            print(f"[ERROR] {cid}: {e}", file=sys.stderr)
            out_json = out_dir / f"{cid}.json"
            out_json.write_text(json.dumps({"clip_id": cid, "error": str(e)}, ensure_ascii=False, indent=2), encoding="utf-8")
            results_summary.append((cid, None, {"error": str(e)}))
            # Stop without retry on error
            break

    httpx_logger.removeHandler(tracker)

    print("\n=== EXECUTION SUMMARY ===")
    print("HTTP Status Codes:", tracker.status_code_counts)
    for cid, tok, resp in results_summary:
        print(f"\n--- {cid} (prompt_tokens: {tok}) ---")
        print(json.dumps(resp, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
