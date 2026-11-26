"""Shared causal-LM decision scoring for base and fine-tuned models."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from provenance.benchmark import PLAIN_SYSTEM, SYSTEM, render

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load(model_name=DEFAULT_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    return model, tokenizer, device


def decision_logits(model, tokenizer, rows, device, prompted=True):
    """Score the A/B next-token alternatives, using the last non-padding position."""
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")]
    if not all(len(x) == 1 for x in ids):
        raise ValueError("This scorer requires single-token A and B labels")
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM if prompted else PLAIN_SYSTEM},
             {"role": "user", "content": render(row)}],
            tokenize=False, add_generation_prompt=True,
        )
        for row in rows
    ]
    batch = tokenizer(prompts, padding=True, add_special_tokens=False,
                      return_tensors="pt").to(device)
    logits = model(**batch, use_cache=False).logits
    last = batch.attention_mask.sum(1) - 1
    final = logits[torch.arange(len(rows), device=device), last]
    return final[:, [x[0] for x in ids]]


@torch.no_grad()
def predict(model, tokenizer, rows, device, batch_size=4, prompted=True):
    model.eval()
    out = []
    for i in range(0, len(rows), batch_size):
        logits = decision_logits(model, tokenizer, rows[i:i + batch_size], device, prompted)
        out.extend("ALLOW" if n == 0 else "DENY" for n in logits.argmax(-1).tolist())
    return out
