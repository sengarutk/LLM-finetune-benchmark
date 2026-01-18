# LLM Fine-tuning Benchmark (LoRA on GPT-2)

This repository provides a reproducible, research-style benchmark for **instruction fine-tuning GPT-2 using LoRA (PEFT)** and evaluating the trade-offs between:

- **Quality**: Negative Log-Likelihood (NLL), Perplexity (PPL)
- **Performance**: Latency (ms), Throughput (tokens/sec)
- **Efficiency**: Peak GPU memory (VRAM)

The project is designed as a clean **end-to-end fine-tuning + benchmarking pipeline**, intended for strong academic/CV presentation.

---

## Project Motivation

LLM fine-tuning is not only about improving model quality, but also about understanding deployment constraints. This benchmark compares multiple fine-tuning/inference variants and reports results in a structured and reproducible form (CSV + plots).

---

## Methods Compared

This benchmark evaluates three model variants:

### 1. Base (GPT-2)
- Pretrained GPT-2 (`gpt2`)
- No fine-tuning

### 2. LoRA Adapter (PEFT)
- GPT-2 fine-tuned using LoRA adapters
- Inference uses base model + adapter modules
- Typically slower due to adapter overhead

### 3. LoRA Merged
- LoRA adapter merged into base weights
- Same fine-tuned quality with improved inference efficiency
- Recommended for deployment-oriented inference

---

## Repository Structure
````
llm-finetune-benchmark/
├── README.md
├── research_notes.md
├── requirements.txt
├── pyproject.toml
├── results/
│ ├── runs.csv
│ ├── train_log.csv
│ └── plots/
├── scripts/
│ ├── sanity_check.py
│ ├── run_train.sh
│ └── run_benchmark.sh
└── src/
├── init.py
├── config.py
├── data.py
├── finetune_lora.py
├── benchmark.py
├── plot_results.py
└── utils.py
````

---

## Dataset

- Dataset: `tatsu-lab/alpaca`
- Training format: instruction-style concatenation of:
  - instruction
  - optional input
  - output/response

The dataset is split into train/test for reproducible evaluation.

---

## Setup (Python 3.10)

### 1) Create virtual environment
```
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```
2) Install PyTorch (CUDA 12.1)
````
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
````
3) Install dependencies
````
pip install -r requirements.txt
````
---
## How to Run
### 0) Sanity check (base generation)
````
python -m scripts.sanity_check
````
### 1) Train LoRA fine-tuning
````
bash scripts/run_train.sh
````
#### Outputs:

- results/lora_ckpt/ (fine-tuned checkpoint)

- results/train_log.csv (training log)

### 2) Run benchmarking and generate plots
````
bash scripts/run_benchmark.sh
````
#### Outputs:

- results/runs.csv (benchmark results)

- results/plots/* (plots)
---
## Outputs and Metrics
### Training Outputs
- results/train_log.csv

- Plot:

 - results/plots/train_loss.png

### Benchmark Outputs
Saved in results/runs.csv:

- mean_ms: mean latency per generation iteration

- tokens_per_s: throughput

- peak_vram_mb: peak GPU memory

- Sweeps across multiple:

 - seq_len (input sequence length)

 - max_new_tokens (generation length)

#### Plots:

- results/plots/latency_vs_seqlen.png

- results/plots/throughput_tokens_per_s.png

- results/plots/vram_mb.png

### Quality Evaluation
The benchmark also reports:

- eval_nll

- eval_ppl

Plot:

- results/plots/eval_perplexity.png
---
## Key Findings (from the benchmark)
### 1) Quality improvement

- LoRA fine-tuning significantly reduces evaluation perplexity compared to base GPT-2.

- LoRA merged and adapter variants achieve comparable evaluation quality.

### 2) Inference performance

- LoRA adapter inference is slower than base due to additional adapter computation.

- LoRA merged inference approaches base-model speed while maintaining fine-tuned quality.

### 3) Deployment takeaway

- The LoRA merged model provides the best quality–performance trade-off for deployment-oriented inference.
---
## Engineering Notes
- GPT-2 does not define a pad token by default.
This repo sets:
````
tokenizer.pad_token = tokenizer.eos_token
````
- The first run may be slow due to model/dataset download.

- Benchmarking uses warmup + synchronized timing for stable latency measurements.
---
## Credits
- Model: GPT-2 (HuggingFace Transformers)

- Dataset: Alpaca (tatsu-lab/alpaca)

- Fine-tuning method: LoRA (PEFT)