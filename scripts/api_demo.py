import json
import logging
import os
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

# Set environment before importing app
os.environ["CHECKPOINTER"] = "postgres"
os.environ["APP_ENV"] = "local"

import httpx
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.config import settings
settings.CHECKPOINTER = "postgres"
settings.APP_ENV = "local"

from app.graph.checkpointer import get_postgres_pool, get_thread_checkpoint_counts
from app.graph.nodes import get_session_dir
from app.main import app

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api_demo")


def run_sse_listener(
    base_url: str,
    analysis_id: str,
    headers: dict[str, str],
    events_list: list[str],
    stop_event: threading.Event,
) -> None:
    """백그라운드 스레드에서 SSE 이벤트를 수신하여 events_list에 순서대로 기록합니다."""
    url = f"{base_url}/analyses/{analysis_id}/events"
    try:
        with httpx.stream("GET", url, headers=headers, timeout=120.0) as resp:
            for line in resp.iter_lines():
                if stop_event.is_set():
                    break
                line_str = line.strip()
                if line_str.startswith("event:"):
                    ev_name = line_str.split(":", 1)[1].strip()
                    events_list.append(ev_name)
                    print(f"  [SSE RECEIVED] {ev_name}")
                    if ev_name in ("completed", "aborted", "failed"):
                        break
    except Exception as exc:
        if not stop_event.is_set():
            logger.debug(f"SSE listener stream terminated: {exc}")


def main():
    print("=" * 70)
    print("SafeDrive AI T10: FastAPI Endpoints & SSE Integration Demo")
    print(f"Config: CHECKPOINTER={settings.CHECKPOINTER}, APP_ENV={settings.APP_ENV}")
    print("=" * 70)

    # 1. Start in-process Uvicorn server on port 8000 in background daemon thread
    server_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(server_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    base_url = "http://127.0.0.1:8000"
    client = httpx.Client(base_url=base_url, timeout=60.0)

    # Wait for server to be healthy
    healthy = False
    for _ in range(50):
        try:
            r = client.get("/health")
            if r.status_code == 200 and r.json().get("status") == "ok":
                healthy = True
                break
        except Exception:
            time.sleep(0.1)

    if not healthy:
        print("[ERROR] FastAPI server failed to start on port 8000!", file=sys.stderr)
        sys.exit(1)

    print("[INFO] Server is healthy on http://127.0.0.1:8000/health")

    # 2. Load case d001 metadata
    cases_file = ROOT_DIR / "eval" / "datasets" / "draft_cases_v1.jsonl"
    target_case = None
    for line in cases_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        if c.get("case_id") == "d001":
            target_case = c
            break

    if not target_case:
        print("[ERROR] d001 case not found in cases.jsonl!", file=sys.stderr)
        sys.exit(1)

    clip_id = target_case["clip_id"]
    orig_video = ROOT_DIR / "data" / "eval" / "videos" / f"{clip_id}.mp4"
    analysis_cache = target_case.get("analysis_cache")
    intake = target_case.get("intake") or {}
    evidence = target_case.get("evidence") or []
    times = [e["time_sec"] for e in evidence]

    # Copy video to temp path for demo upload (leaving eval video untouched)
    temp_upload = ROOT_DIR / "data" / "tmp" / f"demo_upload_{clip_id}.mp4"
    temp_upload.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(orig_video, temp_upload)
    print(f"[INFO] Prepared demo video copy: {temp_upload}")

    demo_user = "dev1"
    headers = {"X-Dev-User": demo_user}
    print(f"[INFO] Demo User (X-Dev-User): {demo_user}")

    sse_events: list[str] = []
    stop_event = threading.Event()

    try:
        # Step 1: POST /analyses
        print("\n--- Step 1: Upload Video (POST /analyses) ---")
        with open(temp_upload, "rb") as vf:
            files = {"video": (f"{clip_id}.mp4", vf, "video/mp4")}
            data = {
                "violation_type": "center_line",
                "analysis_cache": str(analysis_cache) if analysis_cache else "",
            }
            resp_upload = client.post("/analyses", files=files, data=data, headers=headers)

        print(f"[REQUEST 1: POST /analyses] status_code={resp_upload.status_code}")
        assert resp_upload.status_code == 202, f"Expected 202, got {resp_upload.status_code}"
        analysis_id = resp_upload.json()["analysis_id"]
        print(f"  Created analysis_id: {analysis_id}")

        # Start SSE listener in background thread
        print("\n[INFO] Starting SSE Listener on /analyses/{id}/events...")
        sse_thread = threading.Thread(
            target=run_sse_listener,
            args=(base_url, analysis_id, headers, sse_events, stop_event),
            daemon=True,
        )
        sse_thread.start()

        # Wait until awaiting_inputs is reached
        print("[INFO] Waiting for Phase 1 completion (awaiting_inputs)...")
        for _ in range(100):
            if "awaiting_inputs" in sse_events:
                break
            time.sleep(0.2)

        assert "awaiting_inputs" in sse_events, "Did not receive awaiting_inputs SSE event!"

        # Step 2: GET /analyses/{id}
        resp_get1 = client.get(f"/analyses/{analysis_id}", headers=headers)
        print(f"[REQUEST 2: GET /analyses/{analysis_id}] status_code={resp_get1.status_code}")
        det1 = resp_get1.json()
        print(f"  status={det1.get('status')}, ai_candidate={det1.get('ai_candidate') is not None}, candidate_frames={len(det1.get('candidate_frames', []))}")

        # Step 3: POST /analyses/{id}/inputs
        print("\n--- Step 2: Submit Intake Inputs (POST /analyses/{id}/inputs) ---")
        payload_inputs = {
            "action": "continue",
            "intake": intake,
            "times": times,
        }
        resp_inputs = client.post(f"/analyses/{analysis_id}/inputs", json=payload_inputs, headers=headers)
        print(f"[REQUEST 3: POST /analyses/{analysis_id}/inputs] status_code={resp_inputs.status_code}")
        assert resp_inputs.status_code == 202, f"Expected 202, got {resp_inputs.status_code}"

        # Wait until awaiting_review is reached
        print("[INFO] Waiting for Phase 2 completion (awaiting_review)...")
        for _ in range(150):
            if "awaiting_review" in sse_events:
                break
            time.sleep(0.2)

        assert "awaiting_review" in sse_events, "Did not receive awaiting_review SSE event!"

        # Step 4: GET /analyses/{id} at review stage
        resp_get2 = client.get(f"/analyses/{analysis_id}", headers=headers)
        print(f"[REQUEST 4: GET /analyses/{analysis_id}] status_code={resp_get2.status_code}")
        det2 = resp_get2.json()
        draft2 = det2.get("draft") or {}
        draft_title = draft2.get("title", "N/A")
        draft_body = draft2.get("body", "N/A")
        print(f"  status={det2.get('status')}, draft_title='{draft_title}', regenerate_left={det2.get('regenerate_left')}")
        print("\n--- [검토 단계 초안 (Review Stage Draft)] ---")
        print(f"제목: {draft_title}")
        print(f"본문:\n{draft_body}\n")

        # Step 5: POST /analyses/{id}/review (approve)
        print("\n--- Step 3: Approve Draft (POST /analyses/{id}/review) ---")
        payload_review = {"action": "approve"}
        resp_review = client.post(f"/analyses/{analysis_id}/review", json=payload_review, headers=headers)
        print(f"[REQUEST 5: POST /analyses/{analysis_id}/review] status_code={resp_review.status_code}")
        assert resp_review.status_code == 200, f"Expected 200, got {resp_review.status_code}"
        review_data = resp_review.json()
        report_id = review_data.get("report_id")
        print(f"  status={review_data.get('status')}, report_id={report_id}")

        # Wait for completed SSE event
        for _ in range(50):
            if "completed" in sse_events:
                break
            time.sleep(0.1)

        stop_event.set()

        # Print SSE events received in order
        print("\n=== [SSE EVENTS IN ORDER] ===")
        print(" -> ".join(sse_events))

        # Step 6: Database & Privacy Verification
        print("\n=== [DATABASE & PRIVACY VERIFICATION] ===")
        pool = get_postgres_pool()
        with pool.connection() as conn:
            with conn.cursor() as cur:
                # 1. analyses row
                cur.execute("SELECT id, user_id, violation_type, status, video_model_used FROM safedrive.analyses WHERE id = %s;", (analysis_id,))
                a_row = cur.fetchone()
                print(f"[DB: safedrive.analyses] row exists: {a_row is not None}")
                if a_row:
                    print(f"  status={a_row['status']}, violation_type={a_row['violation_type']}, video_model_used={a_row['video_model_used']}")

                # 2. reports row
                cur.execute("SELECT id, analysis_id, user_id, draft, final, kb_version, edited FROM safedrive.reports WHERE id = %s;", (report_id,))
                r_row = cur.fetchone()
                print(f"[DB: safedrive.reports] row exists: {r_row is not None}")
                if r_row:
                    print(f"  report_id={r_row['id']}, analysis_id={r_row['analysis_id']}, kb_version={r_row['kb_version']}, edited={r_row['edited']}")
                    saved_final = r_row.get("final") or r_row.get("draft") or {}
                    if isinstance(saved_final, str):
                        try:
                            saved_final = json.loads(saved_final)
                        except Exception:
                            pass
                    final_title = saved_final.get("title", "N/A") if isinstance(saved_final, dict) else "N/A"
                    final_body = saved_final.get("body", "N/A") if isinstance(saved_final, dict) else "N/A"
                    print("\n--- [최종 저장 초안 (Final Saved Draft)] ---")
                    print(f"제목: {final_title}")
                    print(f"본문:\n{final_body}\n")

        # 3. Session dir deleted verification
        session_dir = get_session_dir(analysis_id)
        print(f"[PRIVACY: Session Dir] deleted: {not session_dir.exists()} (path={session_dir})")

        # 4. Checkpoints deleted verification
        chk_counts = get_thread_checkpoint_counts(analysis_id)
        print(f"[PRIVACY: Checkpoints] thread checkpoints deleted: {chk_counts['total'] == 0} (remaining count={chk_counts})")

        # Step 7: DELETE /reports/{report_id}
        print("\n--- Step 4: Delete Report (DELETE /reports/{id}) ---")
        resp_del = client.delete(f"/reports/{report_id}", headers=headers)
        print(f"[REQUEST 6: DELETE /reports/{report_id}] status_code={resp_del.status_code}")
        assert resp_del.status_code == 200, f"Expected 200, got {resp_del.status_code}"
        print(f"  response={resp_del.json()}")

        # Step 8: Deletion in DB verification
        print("\n=== [CASCADE DELETION VERIFICATION] ===")
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS c FROM safedrive.analyses WHERE id = %s;", (analysis_id,))
                a_rem = int(cur.fetchone()["c"])
                cur.execute("SELECT COUNT(*) AS c FROM safedrive.reports WHERE id = %s;", (report_id,))
                r_rem = int(cur.fetchone()["c"])

        print(f"[DB: safedrive.analyses] remaining count: {a_rem} (deleted: {a_rem == 0})")
        print(f"[DB: safedrive.reports] remaining count: {r_rem} (deleted: {r_rem == 0})")

        # Cleanup demo dev user
        client.delete("/me", headers=headers)

        print("\n[SUCCESS] Integration demo completed successfully!")

    finally:
        stop_event.set()
        try:
            if temp_upload.exists():
                temp_upload.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
