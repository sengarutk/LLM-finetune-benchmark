# src/benchmark.py
import os
import math
import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import PeftModel

from .config import TrainConfig
from .utils import (
    ensure_dir,
    get_device,
    Timer,
    reset_vram_peak,
    peak_vram_mb,
    seed_everything_for_benchmark,
)


# ----------------------------
# Generation latency benchmark
# ----------------------------
@torch.no_grad()
def generate_greedy(model, input_ids, attention_mask, max_new_tokens=64):
    model.eval()
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=model.config.eos_token_id,
    )
    return out


@torch.no_grad()
def benchmark_one(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    seq_len: int,
    iters: int = 20,
    warmup: int = 2,
):
    device = get_device()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=seq_len,
        padding="max_length",
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # warmup
    for _ in range(warmup):
        _ = generate_greedy(model, input_ids, attention_mask, max_new_tokens=max_new_tokens)

    reset_vram_peak()
    t = Timer()

    times = []
    out = None
    for _ in range(iters):
        t.start()
        out = generate_greedy(model, input_ids, attention_mask, max_new_tokens=max_new_tokens)
        t.stop()
        times.append(t.elapsed_ms())

    mean_ms = float(sum(times) / len(times))

    # generated tokens (new tokens only)
    gen_tokens = int(out.shape[1] - input_ids.shape[1])
    tokens_per_s = (1000.0 * gen_tokens / mean_ms) if mean_ms > 0 else 0.0

    return mean_ms, tokens_per_s, peak_vram_mb()


# ----------------------------
# Quality metric: perplexity
# ----------------------------
def build_eval_prompts_from_alpaca(n: int = 256, seed: int = 42):
    """
    Use Alpaca instructions to build evaluation prompts.
    We evaluate per-token LM loss on these prompts.
    """
    ds = load_dataset("tatsu-lab/alpaca")["train"]
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))

    prompts = []
    for ex in ds:
        inst = ex.get("instruction", "") or ""
        inp = ex.get("input", "") or ""
        out = ex.get("output", "") or ""

        prompt = f"### Instruction:\n{inst}\n\n"
        if inp and len(inp.strip()) > 0:
            prompt += f"### Input:\n{inp}\n\n"
        prompt += f"### Response:\n{out}"
        prompts.append(prompt)

    return prompts


@torch.no_grad()
def eval_perplexity(model, tokenizer, prompts, max_length: int = 256, batch_size: int = 8):
    """
    Compute perplexity = exp(mean_token_nll) on a small fixed set of prompts.
    Uses next-token prediction loss with pad ignored.
    """
    device = get_device()
    model.eval()

    pad_id = tokenizer.pad_token_id
    total_nll = 0.0
    total_tokens = 0

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        labels = input_ids.clone()
        labels[labels == pad_id] = -100

        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        # out.loss is mean over non-ignored tokens in batch
        loss = float(out.loss.detach().cpu().item())

        nonpad = int((labels != -100).sum().detach().cpu().item())
        total_nll += loss * nonpad
        total_tokens += nonpad

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(mean_nll) if mean_nll < 50 else float("inf")
    return float(mean_nll), float(ppl)


# ----------------------------
# Model loading
# ----------------------------
def load_base_model(cfg: TrainConfig, device):
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)
    return m, tok


def load_lora_adapter_model(cfg: TrainConfig, device):
    """
    Load base model + attach LoRA adapter (PEFT runtime path).
    """
    if not os.path.exists(cfg.output_dir):
        raise FileNotFoundError(
            f"LoRA checkpoint not found at {cfg.output_dir}. Train first using src/finetune_lora.py"
        )
    base, tok = load_base_model(cfg, device)
    ft = PeftModel.from_pretrained(base, cfg.output_dir).to(device)
    ft.eval()
    return ft, tok


def load_lora_merged_model(cfg: TrainConfig, device):
    """
    Load base model + attach LoRA + merge into base weights for deployment-style inference.
    """
    ft, tok = load_lora_adapter_model(cfg, device)
    # merge adapter weights into model (removes LoRA modules)
    merged = ft.merge_and_unload()
    merged = merged.to(device)
    merged.eval()
    return merged, tok


# ----------------------------
# Main
# ----------------------------
def main():
    cfg = TrainConfig()
    device = get_device()
    print("Device:", device)

    seed_everything_for_benchmark(0)

    ensure_dir("results")
    ensure_dir("results/plots")

    # Fixed prompt for latency
    prompt = "Explain attention in transformers in simple words, with an example."
    max_new_tokens_list = [32, 64]
    seq_lens = [64, 128, 256]

    rows = []

    # MODELS
    base_model, base_tok = load_base_model(cfg, device)
    lora_adapter_model, lora_tok = load_lora_adapter_model(cfg, device)
    lora_merged_model, merged_tok = load_lora_merged_model(cfg, device)

    # QUALITY EVAL (perplexity)
    eval_prompts = build_eval_prompts_from_alpaca(n=256, seed=cfg.seed)

    base_nll, base_ppl = eval_perplexity(base_model, base_tok, eval_prompts, max_length=cfg.max_length)
    lora_nll, lora_ppl = eval_perplexity(lora_adapter_model, lora_tok, eval_prompts, max_length=cfg.max_length)
    merged_nll, merged_ppl = eval_perplexity(lora_merged_model, merged_tok, eval_prompts, max_length=cfg.max_length)

    # Benchmark latency/throughput/VRAM
    for max_new_tokens in max_new_tokens_list:
        for seq_len in seq_lens:
            base_ms, base_tps, base_vram = benchmark_one(
                base_model, base_tok, prompt, max_new_tokens=max_new_tokens, seq_len=seq_len
            )
            lora_ms, lora_tps, lora_vram = benchmark_one(
                lora_adapter_model, lora_tok, prompt, max_new_tokens=max_new_tokens, seq_len=seq_len
            )
            merged_ms, merged_tps, merged_vram = benchmark_one(
                lora_merged_model, merged_tok, prompt, max_new_tokens=max_new_tokens, seq_len=seq_len
            )

            rows.append(
                dict(
                    model="gpt2",
                    variant="base",
                    seq_len=seq_len,
                    max_new_tokens=max_new_tokens,
                    mean_ms=base_ms,
                    tokens_per_s=base_tps,
                    peak_vram_mb=base_vram,
                    speedup_vs_base=1.0,
                    eval_nll=base_nll,
                    eval_ppl=base_ppl,
                )
            )
            rows.append(
                dict(
                    model="gpt2",
                    variant="lora_adapter",
                    seq_len=seq_len,
                    max_new_tokens=max_new_tokens,
                    mean_ms=lora_ms,
                    tokens_per_s=lora_tps,
                    peak_vram_mb=lora_vram,
                    speedup_vs_base=(base_ms / lora_ms) if lora_ms > 0 else 0.0,
                    eval_nll=lora_nll,
                    eval_ppl=lora_ppl,
                )
            )
            rows.append(
                dict(
                    model="gpt2",
                    variant="lora_merged",
                    seq_len=seq_len,
                    max_new_tokens=max_new_tokens,
                    mean_ms=merged_ms,
                    tokens_per_s=merged_tps,
                    peak_vram_mb=merged_vram,
                    speedup_vs_base=(base_ms / merged_ms) if merged_ms > 0 else 0.0,
                    eval_nll=merged_nll,
                    eval_ppl=merged_ppl,
                )
            )

            print(
                f"[OK] seq={seq_len} new={max_new_tokens} | "
                f"base={base_ms:.1f}ms | adapter={lora_ms:.1f}ms | merged={merged_ms:.1f}ms"
            )

    df = pd.DataFrame(rows)
    out_csv = "results/runs.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved -> {out_csv} (rows={len(df)})")

    # also print quality table
    qdf = df.groupby("variant", as_index=False)[["eval_ppl", "eval_nll"]].mean()
    print("\n=== Quality (lower is better) ===")
    print(qdf.sort_values("eval_ppl").to_string(index=False))


if __name__ == "__main__":
    main()
