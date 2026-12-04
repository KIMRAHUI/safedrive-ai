"""4번: 평가용 초안 생성 (모델 출력만 만든다. 채점은 05_score.py, 백엔드 환경에서).

    .\\.venv\\Scripts\\python 04_generate.py --tag base                      # 학습 전 모델(같은 프롬프트)
    .\\.venv\\Scripts\\python 04_generate.py --tag lora --adapter outputs/lora_v1   # LoRA 학습 모델

- 입력: data/test.jsonl (48개, 유형별 8개). 학습에 쓰이지 않은 것.
- 공정한 비교를 위해 두 경우 모두 같은 프롬프트, 탐욕적 생성(sample 안 함), 반복 패널티 없음.
- 출력: outputs/gen_<tag>.jsonl  {id, violation_type, output, seconds}
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
HERE = Path(__file__).parent


def is_parse_ok(text: str) -> bool:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return isinstance(json.loads(t), dict)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return isinstance(json.loads(m.group(0)), dict)
            except Exception:
                return False
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data", help="데이터 폴더(data 또는 data_v2)")
    ap.add_argument("--out", default=None, help="출력 jsonl 경로(기본: outputs/gen_<tag>.jsonl)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=900)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU가 안 잡힙니다."
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(HERE / args.adapter))
        model = model.merge_and_unload()
    model.eval()

    rows = [json.loads(l) for l in (HERE / args.data / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out_path = (HERE / args.out) if args.out else (HERE / "outputs" / f"gen_{args.tag}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            texts = [
                tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for r in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            sec = time.time() - t0
            for r, g in zip(chunk, gen):
                text = tok.decode(g[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "violation_type": r["violation_type"],
                            "output": text,
                            "parse_ok": is_parse_ok(text),
                            "seconds": round(sec / len(chunk), 1),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(f"{min(i + args.batch, len(rows))}/{len(rows)} 완료 ({sec:.0f}초, 누적 {time.time() - t_all:.0f}초)")
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
