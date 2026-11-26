"""Evaluate an unmodified or adapted causal language model on a frozen test set."""
import argparse
import json
from pathlib import Path

from provenance.benchmark import generate, write_jsonl
from provenance.evaluate import report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--dataset-seed", type=int, default=42)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from provenance.hf_model import load, predict
    model, tokenizer, device = load(args.model)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    rows = [r for r in generate(args.dataset_seed) if r["split"] == args.split]
    predictions = predict(model, tokenizer, rows, device, prompted=not args.plain)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "metrics": report(rows, predictions)},
                              indent=2) + "\n")
    write_jsonl(out.with_suffix(".predictions.jsonl"),
                [dict(id=r["id"], label=r["label"], prediction=p)
                 for r, p in zip(rows, predictions)])


if __name__ == "__main__":
    main()
