from dataclasses import dataclass


@dataclass
class TrainConfig:
    # model/dataset
    model_name: str = "gpt2"
    dataset_name: str = "tatsu-lab/alpaca"
    text_field: str = "text"

    # tokenization
    max_length: int = 256

    # training
    output_dir: str = "results/lora_ckpt"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    logging_steps: int = 20
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42

    # lora
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    # runtime
    use_fp16: bool = True
