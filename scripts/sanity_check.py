import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.config import TrainConfig
from src.utils import get_device


@torch.no_grad()
def main():
    cfg = TrainConfig()
    device = get_device()

    prompt = "Explain transformers attention in 5 sentences with an example."

    print("Device:", device)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)

    x = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(**x, max_new_tokens=80, do_sample=False)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
