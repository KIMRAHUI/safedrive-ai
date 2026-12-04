"""Langfuse 실제 전송 및 개인정보 마스킹 확인용 스모크 스크립트.

- 키 값이나 입력 원문을 출력하지 않고, 생성 시각과 trace_id만 출력합니다.
"""

from datetime import datetime, timezone
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.observability import flush_langfuse, get_langfuse_client  # noqa: E402


def main() -> int:
    client = get_langfuse_client()
    if client is None:
        print("ERROR: Langfuse client is disabled or failed to initialize.", file=sys.stderr)
        return 1

    fake_input = {
        "occurred_at": "2026-11-09T14:30:00",
        "violation_type": "lane_change",
        "citation": "도로교통법 제14조 제5항",
        "plate_number": "12가 3456",
        "extra_note": "테스트 설명입니다",
        "location": {
            "road_address": "서울특별시 중구 세종대로 110",
            "jibun_address": "서울특별시 중구 태평로1가 31",
            "place_name": "서울특별시청",
        },
        "contact_memo": "연락처 010-1234-5678, 차량 12가 3456, 주민번호 900101-1234567",
        "video_path": "D:/safedrive-ai/data/tmp/sessions/smoke/sample.mp4",
        "frame_preview": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD==",
    }

    created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    with client.start_as_current_observation(
        name="safedrive_langfuse_masking_smoke",
        as_type="span",
        input=fake_input,
    ) as span:
        trace_id = span.trace_id
        with client.start_as_current_observation(
            name="smoke_draft_generation",
            as_type="generation",
            model="gemini-3.5-flash-lite",
            input={
                "prompt": (
                    "- 위반 유형: 진로변경 위반\n"
                    "- 발생 일시: 2026년 11월 09일 14시 30분\n"
                    "- 발생 장소: 서울특별시 중구 세종대로 110\n"
                    "- 차량번호: 12가 3456\n"
                    "- 추가 설명: 테스트 설명입니다"
                )
            },
        ) as gen:
            gen.update(
                output={
                    "body": "2026년 11월 09일 14시 30분경 서울특별시 중구 세종대로 110 부근에서 12가 3456 차량의 도로교통법 제14조 제5항 진로변경 위반이 관찰되었습니다. (연락처: 010-1234-5678)",
                    "basis_chunk_ids": ["도로교통법_제14조_제5항"],
                },
                usage_details={"input": 120, "output": 85, "total": 205},
            )
        span.update(
            output={
                "status": "masked_smoke_ok",
                "checked_fields": ["phone", "rrn", "plate_number", "extra_note", "road_address", "base64"],
            }
        )

    flush_langfuse()
    print(f"created_at={created_at}")
    print(f"trace_id={trace_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
