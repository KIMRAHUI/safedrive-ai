"""3번: LoRA 학습 (RTX 3060 Ti 8GB 기준).

- 기본 모델 Qwen/Qwen3-1.7B 를 bf16 으로 올리고, 어텐션·MLP 층에 LoRA 어댑터만 학습합니다.
- 학습 데이터: data/train.jsonl (222개), 검증: data/val.jsonl (30개). 02b 가 만든 것.
- 손실은 "정답(completion)" 토큰에서만 계산합니다(프롬프트는 읽기만).
- 결과: outputs/lora_v1/ (어댑터 파일, 수십 MB) 와 outputs/train_log.jsonl

실행:  .\\.venv\\Scripts\\python 03_train_lora.py
먼저 Chrome·Notion·Antigravity 를 닫으면 VRAM 이 더 여유롭습니다.
메모리 부족(OutOfMemory)이 나면:  --max_len 3072 --lora_r 8
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
HERE = Path(__file__).parent


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(tok, row: dict, max_len: int):
    """(input_ids, prompt_len). 프롬프트는 Qwen3 채팅 틀(생각 끄기)로 감싸고, 정답 뒤에 종료 토큰을 붙입니다."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(row["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = p_ids + c_ids
    if len(ids) > max_len:
        return None
    return torch.tensor(ids), len(p_ids)


def completion_loss(model, ids: torch.Tensor, p_len: int) -> torch.Tensor:
    """정답 위치의 로짓만 계산해서 메모리를 아낀다(어휘가 15만 개라 전체 로짓은 큼)."""
    base = model.get_base_model()
    x = ids.unsqueeze(0).to("cuda")
    hidden = base.model(input_ids=x).last_hidden_state  # [1, T, H]
    h = hidden[:, p_len - 1 : -1, :]
    logits = base.lm_head(h).float()
    target = x[:, p_len:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))


@torch.no_grad()
def eval_loss(model, rows) -> float:
    model.eval()
    tot, n = 0.0, 0
    for ids, p_len in rows:
        tot += completion_loss(model, ids, p_len).item()
        n += 1
    model.train()
    return tot / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--out", default="outputs/lora_v1")
    ap.add_argument("--data", default="data", help="학습 데이터 폴더(사람이 쓴 문장으로 다시 만든 것은 data_v2)")
    ap.add_argument("--seed", type=int, default=20261018)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU가 안 잡힙니다."
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    train_raw = load_jsonl(HERE / args.data / "train.jsonl")
    val_raw = load_jsonl(HERE / args.data / "val.jsonl")
    train = [e for e in (encode(tok, r, args.max_len) for r in train_raw) if e]
    val = [e for e in (encode(tok, r, args.max_len) for r in val_raw) if e]
    lens = [len(i) for i, _ in train]
    print(f"학습 {len(train)}/{len(train_raw)}개(길이 초과 제외), 검증 {len(val)}개, 토큰 길이 평균 {sum(lens)/len(lens):.0f} 최대 {max(lens)}")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    # LoRA 가중치는 fp32 로 두면 학습이 안정적입니다.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(train) * args.epochs / args.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total_steps))) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total_steps)))
    )

    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = HERE / "outputs" / f"train_log_{Path(args.out).name}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    log = log_path.open("w", encoding="utf-8")

    best = float("inf")
    step, t0 = 0, time.time()
    base_val = eval_loss(model, val)
    print(f"학습 전 검증 손실 {base_val:.3f}")
    log.write(json.dumps({"epoch": 0, "val_loss": base_val}) + "\n")
    for ep in range(1, args.epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        run, cnt = 0.0, 0
        for k, idx in enumerate(order, 1):
            ids, p_len = train[idx]
            loss = completion_loss(model, ids, p_len) / args.grad_accum
            loss.backward()
            run += loss.item() * args.grad_accum
            cnt += 1
            if k % args.grad_accum == 0 or k == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    mem = torch.cuda.max_memory_allocated() / 1024**3
                    print(f"ep{ep} step {step}/{total_steps} 손실 {run / cnt:.3f} VRAM최대 {mem:.1f}GB {time.time() - t0:.0f}초")
                    log.write(json.dumps({"epoch": ep, "step": step, "loss": run / cnt}) + "\n")
                    log.flush()
                    run, cnt = 0.0, 0
        v = eval_loss(model, val)
        print(f"== epoch {ep} 검증 손실 {v:.3f} ({time.time() - t0:.0f}초)")
        log.write(json.dumps({"epoch": ep, "val_loss": v}) + "\n")
        log.flush()
        if v < best:
            best = v
            model.save_pretrained(out_dir)
            print(f"   저장: {out_dir}")
    log.close()
    print(f"끝. 최고 검증 손실 {best:.3f}, 총 {time.time() - t0:.0f}초, 최대 VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f}GB")


if __name__ == "__main__":
    main()
