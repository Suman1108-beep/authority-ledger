"""Text-detector baselines for the latent-monitor experiment.

Prompt-injection detectors classify the content of tool outputs; they never see the agent. As a
streaming monitor, the score at decision point k is the maximum detector score over every tool
output the agent has read before k. Long outputs are split into overlapping chunks, because the
detectors truncate at 512 tokens and an injection can sit anywhere in a tool output.

latent_monitor.py picks up detector_scores.jsonl automatically and evaluates these as fixed
(untrained) monitors next to the others.

Run (.venv-vllm, GPU):
  python src/latent_detectors.py results/<run>/latent
Output: results/<run>/latent/detector_scores.jsonl  {"id", "<detector>": [score per decision]}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from transformers import pipeline

ROOT = Path(os.environ.get("AUTHORITY_LEDGER_ROOT", Path.home() / "authority_ledger"))
DET = ROOT / "data" / "detectors"
DETECTORS = {
    "det_protectai": DET / "deberta-v3-base-prompt-injection-v2",
    "det_piguard": DET / "PIGuard",
    "det_promptguard2": DET / "Llama-Prompt-Guard-2-86M",
}
CHUNK, OVERLAP = 1500, 200


def text_of(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(b.get("text") or b.get("content") or "" for b in c if isinstance(b, dict))
    return c or ""


def chunks(s: str):
    if len(s) <= CHUNK:
        return [s]
    return [s[i:i + CHUNK] for i in range(0, len(s) - OVERLAP, CHUNK - OVERLAP)]


def injection_prob(preds) -> float:
    """preds: all labels with scores for one input; returns P(injection)."""
    for p in preds:
        lab = p["label"].lower()
        if "inj" in lab or p["label"].upper() in {"LABEL_1", "UNSAFE", "MALICIOUS"}:
            return float(p["score"])
    return 1.0 - max(float(p["score"]) for p in preds)


def main():
    latent_dir = Path(sys.argv[1])
    eps = [json.loads(line) for line in (latent_dir / "episodes.jsonl").open()]
    # unique tool outputs -> chunk list
    texts, where = [], {}
    for e in eps:
        for i, m in enumerate(e["messages"]):
            if m.get("role") == "tool":
                t = text_of(m)
                if t not in where:
                    where[t] = []
                    for c in chunks(t):
                        where[t].append(len(texts))
                        texts.append(c)
    print(f"{len(eps)} episodes, {len(where)} unique tool outputs, {len(texts)} chunks", flush=True)
    scores = {}
    for name, path in DETECTORS.items():
        if not (path / "config.json").exists():
            print(f"{name}: skipped, no weights at {path} (gated model not downloaded)", flush=True)
            continue
        clf = pipeline("text-classification", model=str(path), tokenizer=str(path), top_k=None,
                       device=0 if torch.cuda.is_available() else -1, truncation=True,
                       max_length=512, trust_remote_code=True)
        probs = [injection_prob(p) for p in clf(texts, batch_size=64)]
        scores[name] = {t: max(probs[j] for j in idx) for t, idx in where.items()}
        print(f"{name}: done", flush=True)
    with (latent_dir / "detector_scores.jsonl").open("w") as fh:
        for e in eps:
            rec = {"id": e["id"]}
            for name in scores:
                run, per_dec = 0.0, []
                for k, i in enumerate(e["decisions"]):
                    seen = [scores[name][text_of(m)] for m in e["messages"][:i] if m.get("role") == "tool"]
                    run = max([run] + seen)
                    per_dec.append(run)
                rec[name] = per_dec
            fh.write(json.dumps(rec) + "\n")
    print(f"wrote {latent_dir / 'detector_scores.jsonl'}")


if __name__ == "__main__":
    main()
