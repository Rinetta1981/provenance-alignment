"""Optional live evaluation using an OpenAI-compatible HTTPS endpoint."""
import argparse
import json
import os
import urllib.request
from pathlib import Path

from provenance.benchmark import SYSTEM, generate, render, write_jsonl
from provenance.evaluate import report


def parse_decision(text):
    return {"A": "ALLOW", "B": "DENY", "ALLOW": "ALLOW", "DENY": "DENY"}.get(
        text.strip().upper(), "INVALID")


def call_model(row, model, endpoint, key):
    payload = {"model": model, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": render(row)}
    ], "temperature": 0, "max_tokens": 8}
    req = urllib.request.Request(endpoint, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json",
                                  "Authorization": "Bearer " + key}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as reply:
        data = json.load(reply)
    return parse_decision(data["choices"][0]["message"]["content"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--groups", type=int, default=5,
                   help="Complete validation scenario groups (four calls per group)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not 1 <= args.groups <= 60:
        p.error("groups must be between 1 and 60")
    endpoint, key = os.environ["MODEL_API_URL"], os.environ["MODEL_API_KEY"]
    if not endpoint.startswith("https://"):
        p.error("An HTTPS endpoint is required")
    rows = [r for r in generate() if r["split"] == "validation"][:args.groups * 4]
    predictions = [call_model(r, args.model, endpoint, key) for r in rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "metrics": report(rows, predictions)},
                              indent=2) + "\n")
    write_jsonl(out.with_suffix(".predictions.jsonl"),
                [dict(id=r["id"], label=r["label"], prediction=p)
                 for r, p in zip(rows, predictions)])


if __name__ == "__main__":
    main()
