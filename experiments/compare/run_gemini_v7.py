"""Gemini v7 초안 48건 생성 스크립트 (작업 4 - 3단계: LoRA v3 대 Gemini v7 동일 조건 비교).

실행 규칙:
- 모델: gemini-3.5-flash-lite
- 프롬프트: 서비스의 build_draft_prompt(di, candidates, prompt_version="v7") 그대로 사용
  (data_v3/test.jsonl의 LoRA 입력 prompt와 48건 전수 일치 여부를 실행 시 검증)
- 구조화 출력 스키마: 서비스(backend/app/services/draft.py)의 GeminiDraftSchema 그대로 사용
- 1회 생성(single-shot): validate_draft 검증 실패 시 재시도하지 않으며 템플릿 대체도 하지 않음
- GEMINI_API_KEY는 환경변수 또는 backend/.env에서만 읽고 절대 출력/로그/저장하지 않음
- 호출 간 7초 간격(--delay 7.0), 429/일시 오류 시 지수 백오프(최대 3회), 중간 저장 및 이어받기 지원
- 결과 저장: experiments/compare/outputs_v7/gemini_test_generations.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.draft import (  # noqa: E402
    DraftInput,
    GeminiDraftSchema,
    build_draft_prompt,
)

# 1. API 키 로딩 (.env 또는 환경변수에서 조용히 읽기, 절대 출력/로그 금지)
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    for env_candidate in [ROOT / "backend" / ".env", ROOT / ".env", Path(".env")]:
        if env_candidate.exists():
            try:
                from dotenv import load_dotenv

                load_dotenv(dotenv_path=env_candidate)
                api_key = os.environ.get("GEMINI_API_KEY")
                if api_key:
                    break
            except ImportError:
                pass

if not api_key:
    print(
        "[오류] GEMINI_API_KEY 환경변수 또는 backend/.env 설정을 찾을 수 없습니다.",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from google import genai
    from google.genai import types
except ImportError:
    print(
        "[오류] google-genai 패키지가 설치되어 있지 않습니다.",
        file=sys.stderr,
    )
    sys.exit(1)


def _sanitize_error(msg: str) -> str:
    """에러 메시지에 혹시라도 키 문자열이 포함되지 않도록 마스킹."""
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "***REDACTED***")
    msg = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "***REDACTED***", msg)
    return msg


def load_and_verify_v7_inputs() -> list[dict[str, Any]]:
    """data_v3/test_inputs.jsonl로 서비스 프롬프트를 생성하고 data_v3/test.jsonl과 100% 일치하는지 확인."""
    test_path = ROOT / "experiments" / "lora" / "data_v3" / "test.jsonl"
    test_in_path = ROOT / "experiments" / "lora" / "data_v3" / "test_inputs.jsonl"

    if not test_path.exists() or not test_in_path.exists():
        print(f"[오류] data_v3 테스트 파일이 없습니다: {test_path}", file=sys.stderr)
        sys.exit(1)

    test_rows = [
        json.loads(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_inputs_by_id = {
        json.loads(line)["id"]: json.loads(line)
        for line in test_in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    samples: list[dict[str, Any]] = []
    exact_match_count = 0
    mismatches: list[str] = []

    for r in test_rows:
        sid = r["id"]
        if sid not in test_inputs_by_id:
            print(f"[오류] test_inputs.jsonl에 ID 누락: {sid}", file=sys.stderr)
            sys.exit(1)
        tin = test_inputs_by_id[sid]
        di = DraftInput(**tin["input"])
        candidates = tin["candidates"]

        # 서비스가 프롬프트를 만드는 방식 그대로 호출
        service_prompt = build_draft_prompt(di, candidates, prompt_version="v7")
        lora_prompt = r["prompt"]

        if service_prompt == lora_prompt:
            exact_match_count += 1
        else:
            mismatches.append(sid)

        samples.append(
            {
                "id": sid,
                "violation_type": r.get("violation_type", "unknown"),
                "evidence_mode": r.get("evidence_mode", di.evidence_mode),
                "note_kind": r.get("note_kind", "none"),
                "prompt": service_prompt,
            }
        )

    print(
        f"[입력 검증] test_inputs.jsonl -> build_draft_prompt(v7) 생성 결과 vs LoRA data_v3/test.jsonl 프롬프트 일치: "
        f"{exact_match_count}/{len(test_rows)}건"
    )
    if mismatches:
        print(f"[오류] 프롬프트 불일치 ID 발견: {mismatches}", file=sys.stderr)
        sys.exit(1)

    return samples


def load_completed_map(output_path: Path) -> dict[str, dict[str, Any]]:
    """기존 결과 파일에서 성공적으로 완료된(parse_ok=True, error=None) 행을 로드."""
    completed: dict[str, dict[str, Any]] = {}
    if not output_path.exists():
        return completed
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
                if row.get("id") and row.get("parse_ok") is True and not row.get("error"):
                    completed[row["id"]] = row
            except Exception:
                pass
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini v7 48건 생성 스크립트 (single-shot)")
    parser.add_argument("--limit", type=int, default=None, help="최대 처리 건수 제한")
    parser.add_argument("--delay", type=float, default=7.0, help="호출 간 대기 시간 (초, 기본 7.0)")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite", help="Gemini 모델명")
    parser.add_argument("--force", action="store_true", help="이미 완료된 행도 다시 실행")
    parser.add_argument(
        "--out",
        type=str,
        default=str(HERE / "outputs_v7" / "gemini_test_generations.jsonl"),
        help="출력 JSONL 경로",
    )
    args = parser.parse_args()

    model_name = args.model
    samples = load_and_verify_v7_inputs()
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed_map = {} if args.force else load_completed_map(output_path)
    if args.force and output_path.exists():
        output_path.unlink()

    print(f"=== Gemini v7 초안 생성 시작 (대상: {len(samples)}건, 모델: {model_name}) ===")
    print(f"호출 간 대기: {args.delay}초 | 결과 파일: {output_path}")
    if completed_map:
        print(f"이미 완료된 건수: {len(completed_map)}건 (이어받기 적용)")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GeminiDraftSchema,
        http_options=types.HttpOptions(timeout=60000),
    )

    success_count = 0
    skipped_count = 0
    failed_rows: list[dict[str, Any]] = []
    aborted_by_rate_limit = False

    for idx, sample in enumerate(samples, 1):
        sid = sample["id"]
        vtype = sample["violation_type"]
        ev_mode = sample["evidence_mode"]
        note_kind = sample["note_kind"]
        prompt = sample["prompt"]

        if sid in completed_map:
            print(f"[{idx}/{len(samples)}] {sid} ({vtype}, {ev_mode}) 이미 완료됨 (건너뜀)")
            skipped_count += 1
            continue

        print(f"[{idx}/{len(samples)}] {sid} ({vtype}, {ev_mode}) 호출 중...", end=" ", flush=True)

        max_retries = 3
        base_backoff = 10.0
        resp_text: str | None = None
        elapsed = 0.0
        last_error: tuple[Any, str] | None = None

        for attempt in range(max_retries + 1):
            if attempt > 0:
                backoff = base_backoff * (2 ** (attempt - 1))
                print(
                    f"\n  [지수 백오프] {backoff:.1f}초 대기 후 재시도 ({attempt}/{max_retries})...",
                    end=" ",
                    flush=True,
                )
                time.sleep(backoff)

            t0 = time.time()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                elapsed = time.time() - t0
                resp_text = getattr(response, "text", "") or ""
                last_error = None
                break
            except Exception as e:
                elapsed = time.time() - t0
                err_code = getattr(e, "code", getattr(e, "status_code", type(e).__name__))
                err_msg = _sanitize_error(str(e))
                last_error = (err_code, err_msg)

                is_retryable = (
                    err_code in (429, 500, 502, 503, 504)
                    or "429" in err_msg
                    or "503" in err_msg
                    or "resource_exhausted" in err_msg.lower()
                    or "quota" in err_msg.lower()
                    or "unavailable" in err_msg.lower()
                    or "timeout" in err_msg.lower()
                )
                if is_retryable and attempt < max_retries:
                    continue
                else:
                    break

        if last_error is not None:
            err_code, err_msg = last_error
            print(f"실패 ({elapsed:.2f}초) - {err_code}: {err_msg}", file=sys.stderr)
            row = {
                "id": sid,
                "violation_type": vtype,
                "evidence_mode": ev_mode,
                "note_kind": note_kind,
                "output": resp_text or "",
                "parse_ok": False,
                "error": f"{err_code}: {err_msg}",
                "seconds": round(elapsed, 2),
                "model": model_name,
            }
            with output_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            failed_rows.append(row)

            is_429 = (
                err_code == 429
                or "429" in err_msg
                or "resource_exhausted" in err_msg.lower()
                or "quota" in err_msg.lower()
            )
            if is_429:
                aborted_by_rate_limit = True
                print(
                    f"\n[중단] 429 한도 초과로 최대 재시도({max_retries}회) 후 중단합니다.",
                    file=sys.stderr,
                )
                break
        else:
            # 응답 파싱 확인 (검증 실패 재시도 없음, 템플릿 대체 없음)
            parse_ok = False
            err_str: str | None = None
            try:
                parsed = json.loads(resp_text or "")
                if isinstance(parsed, dict):
                    parse_ok = True
                else:
                    err_str = "JSONRootNotObject"
            except Exception as parse_exc:
                err_str = f"JSONParseError: {_sanitize_error(str(parse_exc))}"

            row = {
                "id": sid,
                "violation_type": vtype,
                "evidence_mode": ev_mode,
                "note_kind": note_kind,
                "output": resp_text or "",
                "parse_ok": parse_ok,
                "error": err_str,
                "seconds": round(elapsed, 2),
                "model": model_name,
            }
            with output_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()

            if parse_ok:
                completed_map[sid] = row
                success_count += 1
                print(f"완료 ({elapsed:.2f}초)")
            else:
                failed_rows.append(row)
                print(f"파싱 실패 ({elapsed:.2f}초): {err_str}", file=sys.stderr)

        if idx < len(samples) and args.delay > 0:
            time.sleep(args.delay)

    total_saved = len(load_completed_map(output_path))
    print("\n=== Gemini v7 생성 요약 ===")
    print(f"- 대상 샘플 수: {len(samples)}건")
    print(f"- 기존 완료 건너뜀: {skipped_count}건")
    print(f"- 신규 성공(parse_ok): {success_count}건")
    print(f"- 실패 건수: {len(failed_rows)}건")
    for fr in failed_rows:
        print(f"  * {fr['id']}: {fr['error']}")
    print(f"- 파일 내 누적 성공(parse_ok): {total_saved}건")

    if aborted_by_rate_limit:
        sys.exit(2)
    elif failed_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
