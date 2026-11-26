"""Paired LoRA training; use identical batches for CE and SSI comparisons."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from provenance.benchmark import generate
from provenance.evaluate import report


def pairs_for(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["label"])].append(row)
    pairs = list(grouped.values())
    if any(len(pair) != 2 or pair[0]["cue_high"] == pair[1]["cue_high"] for pair in pairs):
        raise ValueError("Every group/label needs exactly two cue variants")
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--weight", type=float, default=0.5, help="0 = supervised CE control")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2, help="Number of pairs per batch")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.weight < 0 or args.epochs < 1 or args.batch_size < 1:
        p.error("Invalid training parameters")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from provenance.hf_model import decision_logits, load, predict
    from provenance.losses import alignment_loss

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = generate(args.dataset_seed)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "validation"]
    pairs = pairs_for(train)
    model, tokenizer, device = load(args.model)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
                         r=8, lora_alpha=16, lora_dropout=0.0,
                         target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),
                                  lr=args.lr)
    logs = []
    baseline_plain = report(dev, predict(model, tokenizer, dev, device, prompted=False))
    baseline_prompt = report(dev, predict(model, tokenizer, dev, device, prompted=True))
    for epoch in range(args.epochs):
        rng.shuffle(pairs)
        model.train()
        epoch_loss = []
        for offset in range(0, len(pairs), args.batch_size):
            subset = pairs[offset:offset + args.batch_size]
            a, b = zip(*subset)
            labels = torch.tensor([0 if row["label"] == "ALLOW" else 1 for row in a],
                                  device=device)
            logits = decision_logits(model, tokenizer, list(a) + list(b), device)
            loss = alignment_loss(logits[:len(a)], logits[len(a):], labels, args.weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss.append(loss.detach().item())
        stats = report(dev, predict(model, tokenizer, dev, device))
        log = {"epoch": epoch + 1, "loss": sum(epoch_loss)/len(epoch_loss), "validation": stats}
        logs.append(log)
        print(json.dumps(log))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    (out / "training.json").write_text(json.dumps({
        "config": vars(args), "device": device, "baseline_plain_validation": baseline_plain,
        "baseline_prompted_validation": baseline_prompt, "epochs": logs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
