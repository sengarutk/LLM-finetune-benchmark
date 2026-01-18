from datasets import load_dataset


def format_alpaca(example):
    """
    Alpaca format:
    instruction, input, output -> build single prompt
    """
    inst = example.get("instruction", "") or ""
    inp = example.get("input", "") or ""
    out = example.get("output", "") or ""

    prompt = f"### Instruction:\n{inst}\n\n"
    if inp and len(inp.strip()) > 0:
        prompt += f"### Input:\n{inp}\n\n"
    prompt += f"### Response:\n{out}"

    return {"text": prompt}


def load_alpaca_dataset(dataset_name="tatsu-lab/alpaca"):
    ds = load_dataset(dataset_name)

    # alpaca provides train split
    train = ds["train"]

    # IMPORTANT:
    # Do NOT remove columns by ds["train"].column_names during mapping
    # because mapping can reorder/remove in unexpected ways.
    # Instead: return only {"text": ...} from format_alpaca.
    train = train.map(format_alpaca)

    # keep only the text column explicitly
    train = train.remove_columns([c for c in train.column_names if c != "text"])

    # split train/test
    out = train.train_test_split(test_size=0.02, seed=42)

    return out
