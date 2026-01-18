import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model

from .config import TrainConfig
from .data import load_alpaca_dataset
from .utils import ensure_dir, set_seed, get_device


def tokenize_dataset(ds, tokenizer, max_length: int):
    """
    Tokenize dataset that MUST contain a 'text' column.
    Creates labels and masks padding tokens using -100.
    """
    if "text" not in ds.column_names:
        raise ValueError(
            f"Dataset must contain a 'text' column. Found columns: {ds.column_names}"
        )

    pad_id = tokenizer.pad_token_id

    def tok(batch):
        out = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        # labels = input_ids with padding masked
        labels = out["input_ids"].copy()
        labels = [[(t if t != pad_id else -100) for t in seq] for seq in labels]
        out["labels"] = labels
        return out

    ds_tok = ds.map(tok, batched=True, remove_columns=["text"])
    ds_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds_tok


def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    ensure_dir("results")
    ensure_dir("results/plots")

    device = get_device()
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    # GPT2 has no pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    # LoRA config
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["c_attn", "c_proj"],  # GPT2 attention modules
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Load dataset -> must contain "text"
    ds = load_alpaca_dataset(cfg.dataset_name)
    assert "text" in ds["train"].column_names, f"train cols = {ds['train'].column_names}"
    assert "text" in ds["test"].column_names, f"test cols = {ds['test'].column_names}"

    ds_tok = {
        "train": tokenize_dataset(ds["train"], tokenizer, cfg.max_length),
        "test": tokenize_dataset(ds["test"], tokenizer, cfg.max_length),
    }

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cfg.use_fp16 and torch.cuda.is_available(),
        logging_steps=cfg.logging_steps,
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["test"],
    )

    train_out = trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    # save training log
    logs = [x for x in trainer.state.log_history if ("loss" in x) or ("eval_loss" in x)]
    if len(logs) > 0:
        df = pd.DataFrame(logs)
        df.to_csv("results/train_log.csv", index=False)
        print("Saved results/train_log.csv")

    print("Training finished")
    print(train_out)


if __name__ == "__main__":
    main()
