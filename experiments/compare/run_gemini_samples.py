"""Gemini 초안 샘플 생성 스크립트 (평가용: 기본 8건, --all 시 48건 전체).

실행 규칙:
- GEMINI_API_KEY는 환경변수 또는 backend/.env에서 안전하게 읽습니다 (키 출력/로그 금지).
- 429 (Rate Limit) 발생 시 지수 백오프로 최대 3회 재시도합니다.
- 429가 3회 초과 시 그 지점에서 안전하게 중단하고 현재까지 저장된 건수를 보고합니다.
- 이미 완료된 행은 자동으로 건너뛰어 중단되어도 언제든 이어서 실행할 수 있습니다.
- 결과는 experiments/compare/gemini_samples.jsonl 에 한 줄씩 추가(append) 저장됩니다.

실행 방법:
    # 1~2건 시험 실행 (force로 1건 재실행)
    uv run python ../experiments/compare/run_gemini_samples.py --limit 1 --force

    # 기본 8건 실행
    uv run python ../experiments/compare/run_gemini_samples.py

    # 48건 전체 실행 (건당 7초 대기)
    uv run python ../experiments/compare/run_gemini_samples.py --all
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# 1. API 키 로딩 (.env 또는 환경변수에서 조용히 읽기, 출력/로그 금지)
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
        "[오류] GEMINI_API_KEY 환경변수 또는 backend/.env 설정을 찾을 수 없습니다.\n"
        "backend/.env 파일에 GEMINI_API_KEY=... 를 설정하거나 환경변수를 지정해 주세요.",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from google import genai
    from google.genai import types
except ImportError:
    print(
        "[오류] google-genai 패키지가 설치되어 있지 않습니다.\n"
        "backend 가상환경에서 실행하거나 uv run으로 실행해 주세요.",
        file=sys.stderr,
    )
    sys.exit(1)


# 2. Pydantic 스키마 정의 (서비스 backend/app/services/draft.py의 GeminiDraftSchema와 동일)
class BasisReasonItem(BaseModel):
    chunk_id: str = Field(description="관련 조항 chunk_id")
    reason: str = Field(description="이 사안과 관련된 이유 한 문장")


class GeminiDraftSchema(BaseModel):
    title: str = Field(default="", description="초안 제목")
    body: str = Field(description="초안 본문 (4문단, 200~900자)")
    basis_chunk_ids: list[str] = Field(description="선택된 근거 chunk_id 목록")
    basis_reasons: list[BasisReasonItem] = Field(description="chunk_id별 관련 이유 한 문장 목록")


def load_samples(all_mode: bool = False) -> list[dict[str, Any]]:
    """샘플 로드 (기본 8건, --all 시 48건 전체)."""
    if not all_mode:
        samples_file = HERE / "selected_samples.json"
        if not samples_file.exists():
            print(f"[오류] 8건 샘플 파일이 없습니다: {samples_file}", file=sys.stderr)
            sys.exit(1)
        with samples_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    # --all 모드: all_samples.json 확인 및 필요시 생성
    all_file = HERE / "all_samples.json"
    if all_file.exists():
        with all_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    # fallback: data_v2/test.jsonl + test_inputs.jsonl 직접 병합
    test_path = ROOT / "experiments/lora/data_v2/test.jsonl"
    test_in_path = ROOT / "experiments/lora/data_v2/test_inputs.jsonl"
    if not test_path.exists() or not test_in_path.exists():
        print(f"[오류] 48건 데이터 파일이 없습니다 ({test_path})", file=sys.stderr)
        sys.exit(1)

    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_inputs = {
        json.loads(line)["id"]: json.loads(line)
        for line in test_in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    samples = []
    for r in test_rows:
        sid = r["id"]
        tin = test_inputs.get(sid, {})
        inp = tin.get("input", {})
        cands = tin.get("candidates", [])
        extra_note = inp.get("intake", {}).get("extra_note")
        samples.append({
            "id": sid,
            "violation_type": r.get("violation_type", "unknown"),
            "note_kind": r.get("note_kind", "none"),
            "extra_note": extra_note,
            "prompt": r["prompt"],
            "input": inp,
            "candidates": cands,
        })

    all_file.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    return samples


def load_completed_ids(output_path: Path) -> set[str]:
    """기존 결과 파일에서 성공적으로 완료된 ID 목록을 추출합니다."""
    completed = set()
    if not output_path.exists():
        return completed
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
                # output이 유효한 JSON이고 에러가 없는 항목만 완료로 인정
                if row.get("id") and row.get("output") and not row.get("error"):
                    completed.add(row["id"])
            except Exception:
                pass
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini 초안 샘플 생성 (비교 평가용)")
    parser.add_argument("--all", action="store_true", help="48건 전체 실행 (미지정 시 8건)")
    parser.add_argument("--limit", type=int, default=None, help="최대 처리 건수 제한")
    parser.add_argument("--delay", type=float, default=7.0, help="호출 간 대기 시간 (초, 기본값: 7.0)")
    parser.add_argument("--model", type=str, default=None, help="Gemini 모델명 (기본값: gemini-3.5-flash-lite)")
    parser.add_argument("--force", action="store_true", help="이미 완료된 행도 건너뛰지 않고 다시 실행")
    args = parser.parse_args()

    model_name = args.model or os.environ.get("GEMINI_DRAFT_MODEL", "gemini-3.5-flash-lite")
    samples = load_samples(all_mode=args.all)
    if args.limit and args.limit > 0:
        samples = samples[:args.limit]

    output_path = HERE / "gemini_samples.jsonl"
    completed_ids = set() if args.force else load_completed_ids(output_path)

    mode_label = "48건 전체" if args.all else "8건 표본"
    print(f"=== Gemini 초안 생성 시작 ({mode_label}, 대상: {len(samples)}건, 모델: {model_name}) ===")
    print(f"호출 간 대기: {args.delay}초 | 결과 파일: {output_path}")
    if completed_ids:
        print(f"이미 완료된 건수: {len(completed_ids)}건 (자동 건너뜀 적용)")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GeminiDraftSchema,
        http_options=types.HttpOptions(timeout=60000),
    )

    success_count = 0
    skipped_count = 0
    aborted_by_rate_limit = False
    last_error = None

    for idx, sample in enumerate(samples, 1):
        sid = sample["id"]
        vtype = sample.get("violation_type", "unknown")
        prompt = sample["prompt"]

        if sid in completed_ids:
            print(f"[{idx}/{len(samples)}] {sid} ({vtype}) 이미 완료됨 (건너뜀)")
            skipped_count += 1
            continue

        print(f"[{idx}/{len(samples)}] {sid} ({vtype}) 호출 중...", end=" ", flush=True)

        max_retries = 3
        base_backoff = 10.0
        resp_text = None
        elapsed = 0.0
        last_error = None

        for attempt in range(max_retries + 1):
            if attempt > 0:
                backoff = base_backoff * (2 ** (attempt - 1))
                print(f"\n  [429 지수 백오프] {backoff:.1f}초 대기 후 재시도 ({attempt}/{max_retries})...", end=" ", flush=True)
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
                err_msg = str(e)
                last_error = (err_code, err_msg)

                is_429 = (
                    err_code == 429
                    or "429" in err_msg
                    or "resource_exhausted" in err_msg.lower()
                    or "quota" in err_msg.lower()
                )
                if is_429 and attempt < max_retries:
                    continue  # 다음 백오프 루프로 진행
                else:
                    # 429 재시도 초과 또는 기타 오류
                    break

        if last_error is not None:
            err_code, err_msg = last_error
            print(f"실패 ({elapsed:.1f}초)\n[에러 발생] 코드: {err_code}, 메시지: {err_msg}", file=sys.stderr)

            # 실패 기록도 남김
            row = {
                "id": sid,
                "violation_type": vtype,
                "output": None,
                "model": model_name,
                "seconds": round(elapsed, 2),
                "error": f"{err_code}: {err_msg}",
            }
            with output_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()

            is_429 = (
                err_code == 429
                or "429" in err_msg
                or "resource_exhausted" in err_msg.lower()
                or "quota" in err_msg.lower()
            )
            if is_429:
                aborted_by_rate_limit = True
                print(f"\n[중단] 429 요율 한도 초과로 최대 재시도({max_retries}회) 후 중단합니다.", file=sys.stderr)
                break
            else:
                print("오류 발생으로 스크립트를 중단합니다.", file=sys.stderr)
                break

        # 정상 응답 파싱 및 저장
        try:
            parsed = json.loads(resp_text)
            row = {
                "id": sid,
                "violation_type": vtype,
                "output": json.dumps(parsed, ensure_ascii=False),
                "model": model_name,
                "seconds": round(elapsed, 2),
                "error": None,
            }
            with output_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()

            completed_ids.add(sid)
            success_count += 1
            print(f"완료 ({elapsed:.1f}초)")

        except Exception as parse_exc:
            print(f"JSON 파싱 실패 ({elapsed:.1f}초): {parse_exc}", file=sys.stderr)
            row = {
                "id": sid,
                "violation_type": vtype,
                "output": resp_text,
                "model": model_name,
                "seconds": round(elapsed, 2),
                "error": f"JSONParseError: {parse_exc}",
            }
            with output_path.open("a", encoding="utf-8") as out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            break

        # 무료 한도 준수를 위한 호출 간 대기
        if idx < len(samples) and args.delay > 0:
            time.sleep(args.delay)

    total_saved = len(load_completed_ids(output_path))
    print(f"\n=== 실행 요약 ===")
    print(f"- 대상 샘플 수: {len(samples)}건")
    print(f"- 기존 완료 건너뜀: {skipped_count}건")
    print(f"- 신규 성공 호출: {success_count}건")
    print(f"- 파일 내 누적 성공 저장: {total_saved}건")

    if aborted_by_rate_limit:
        print(f"[알림] 429 한도로 중단되었습니다. 현재까지 {total_saved}건 저장됨.", file=sys.stderr)
        sys.exit(2)
    elif last_error is not None:
        print(f"[알림] 오류로 인해 중단되었습니다. 현재까지 {total_saved}건 저장됨.", file=sys.stderr)
        sys.exit(1)
    else:
        print(f"[완료] 모든 작업이 성공적으로 끝났습니다.")


if __name__ == "__main__":
    main()
