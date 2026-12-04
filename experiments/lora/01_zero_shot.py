"""1번(0단계): 학습 없이 Qwen3-1.7B가 신고 초안을 얼마나 쓰는지 봅니다.

- 처음 실행 때 모델(약 3.5GB)을 내려받습니다.
- 결과는 outputs/zero_shot.jsonl 에 저장됩니다. 이 파일을 Claude가 읽고 판단합니다.
- 프롬프트는 임시본입니다. 실제 서비스 프롬프트(draft_v4)는 월요일에 백엔드에서 가져와 바꿉니다.
- 차량번호와 장소는 자리표시([차량번호], [장소])로만 넣습니다(개인정보 최소화 결정).
"""
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
HERE = Path(__file__).parent

SYSTEM = (
    "당신은 시민이 안전신문고에 낼 교통법규 위반 신고 글의 초안을 돕습니다. "
    "법적 판단을 하지 말고 '~로 보입니다'처럼 관찰한 사실만 씁니다. "
    "주어진 정보에 없는 사실, 법 조항 번호, 차량번호를 지어내지 않습니다. "
    "자리표시([차량번호], [장소])는 그대로 둡니다. 3~5문장, 존댓말."
)


def build_user(x: dict) -> str:
    return (
        f"- 위반 유형: {x['violation_type']}\n"
        f"- 발생 일시: {x['occurred_at']}\n"
        f"- 발생 장소: {x['location']}\n"
        f"- 차량번호: {x['plate_number']}\n"
        f"- 추가 설명: {x['extra_note']}\n\n"
        "위 정보로 신고 내용 본문만 써 주세요."
    )


def main() -> None:
    assert torch.cuda.is_available(), "GPU가 안 잡힙니다. 00_check_gpu.py 먼저 실행하세요."
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    print(f"모델 로드 {time.time() - t0:.0f}초, VRAM {torch.cuda.memory_allocated() / 1024**3:.1f} GB")

    inputs = json.loads((HERE / "sample_inputs.json").read_text(encoding="utf-8"))
    out_path = HERE / "outputs" / "zero_shot.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, x in enumerate(inputs, 1):
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user(x)}]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(text, return_tensors="pt").to("cuda")
            t1 = time.time()
            gen = model.generate(**ids, max_new_tokens=400, do_sample=False, repetition_penalty=1.1)
            draft = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            sec = time.time() - t1
            print(f"\n=== {i}. {x['violation_type']} ({sec:.1f}초) ===\n{draft}")
            f.write(json.dumps({"input": x, "draft": draft, "seconds": round(sec, 1)}, ensure_ascii=False) + "\n")
    print(f"\n저장: {out_path}")


if __name__ == "__main__":
    main()
