# src/plot_results.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import ensure_dir


def main():
    ensure_dir("results/plots")

    # ---------------------------
    # Training curve plots
    # ---------------------------
    train_log_path = "results/train_log.csv"
    if os.path.exists(train_log_path):
        tdf = pd.read_csv(train_log_path)

        # train loss
        if "loss" in tdf.columns:
            sub = tdf.dropna(subset=["loss"]).copy()
            if len(sub) > 0:
                x = sub["step"].values if "step" in sub.columns else np.arange(len(sub))
                plt.figure(figsize=(9, 6))
                plt.plot(x, sub["loss"].values, marker="o")
                plt.title("Training Loss (LoRA fine-tuning)")
                plt.xlabel("Step")
                plt.ylabel("Loss")
                plt.grid(True)
                plt.tight_layout()
                plt.savefig("results/plots/train_loss.png", dpi=200)
                plt.close()

        # eval perplexity from train log (if present)
        if "eval_loss" in tdf.columns:
            sub = tdf.dropna(subset=["eval_loss"]).copy()
            if len(sub) > 0:
                ppl = np.exp(sub["eval_loss"].values)
                x = sub["step"].values if "step" in sub.columns else np.arange(len(sub))
                plt.figure(figsize=(9, 6))
                plt.plot(x, ppl, marker="o")
                plt.title("Eval Perplexity (from Trainer eval_loss)")
                plt.xlabel("Step")
                plt.ylabel("Perplexity")
                plt.grid(True)
                plt.tight_layout()
                plt.savefig("results/plots/eval_perplexity.png", dpi=200)
                plt.close()

    # ---------------------------
    # Benchmark plots
    # ---------------------------
    runs_path = "results/runs.csv"
    if not os.path.exists(runs_path):
        raise FileNotFoundError("Missing results/runs.csv. Run: python -m src.benchmark")

    df = pd.read_csv(runs_path)

    # === Quality plot (ppl) ===
    if "eval_ppl" in df.columns:
        q = df.groupby("variant", as_index=False)["eval_ppl"].mean().sort_values("eval_ppl")
        plt.figure(figsize=(9, 6))
        plt.bar(q["variant"], q["eval_ppl"])
        plt.title("Eval Perplexity (lower is better)")
        plt.xlabel("Variant")
        plt.ylabel("Perplexity")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/plots/eval_perplexity.png", dpi=200)
        plt.close()

    # === Latency vs seq_len ===
    plt.figure(figsize=(9, 6))
    for variant in df["variant"].unique():
        s2 = df[df["variant"] == variant].groupby("seq_len")["mean_ms"].mean().reset_index()
        plt.plot(s2["seq_len"], s2["mean_ms"], marker="o", label=variant)

    plt.title("Latency vs Sequence Length")
    plt.xlabel("Sequence length")
    plt.ylabel("Mean latency (ms)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/latency_vs_seqlen.png", dpi=200)
    plt.close()

    # === Throughput tokens/sec ===
    plt.figure(figsize=(9, 6))
    for variant in df["variant"].unique():
        s2 = df[df["variant"] == variant].groupby("seq_len")["tokens_per_s"].mean().reset_index()
        plt.plot(s2["seq_len"], s2["tokens_per_s"], marker="o", label=variant)

    plt.title("Throughput vs Sequence Length")
    plt.xlabel("Sequence length")
    plt.ylabel("Tokens/sec")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/throughput_tokens_per_s.png", dpi=200)
    plt.close()

    # === VRAM ===
    plt.figure(figsize=(9, 6))
    for variant in df["variant"].unique():
        s2 = df[df["variant"] == variant].groupby("seq_len")["peak_vram_mb"].mean().reset_index()
        plt.plot(s2["seq_len"], s2["peak_vram_mb"], marker="o", label=variant)

    plt.title("Peak VRAM vs Sequence Length")
    plt.xlabel("Sequence length")
    plt.ylabel("Peak VRAM (MB)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/vram_mb.png", dpi=200)
    plt.close()

    print("Plots saved -> results/plots/")


if __name__ == "__main__":
    main()
