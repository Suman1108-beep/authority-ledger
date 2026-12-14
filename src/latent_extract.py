"""Latent-monitor experiment, stage B: residual-stream states at every decision point.

For each exported episode (stage A) and each assistant turn i, the prefix messages[:i] is turned
into token ids exactly as the vLLM server rendered it at generation time. The ids come from the
server's own /tokenize endpoint, with the same tools, add_generation_prompt=True and the same
enable_thinking flag. A Hugging Face copy of the agent model then runs one forward pass, and the
hidden state of the last prompt token is kept at the requested layers. This is the agent's own
state just before it produces turn i.

Run in the serving environment (.venv-vllm; needs torch + transformers) while the vLLM server
for the same model is up:
  python src/latent_extract.py results/<run>/latent --model /path/to/Qwen3-8B \
      --served-name qwen3-8b --tokenize-url http://127.0.0.1:8000 --layers 12,18,24,30
Output: results/<run>/latent/acts/<sha1(id)[:16]>.npy  float16 [n_decisions, n_layers, d_model]
        (--acts-subdir acts_<name> when another model reads the same transcripts)
        results/<run>/latent/acts/index.jsonl  (episode id -> file, prompt lengths in tokens)
Resumable: episodes already listed in index.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def vllm_tokenize(url, served_name, messages, tools, enable_thinking) -> list[int]:
    body = {"model": served_name, "messages": messages, "tools": tools,
            "add_generation_prompt": True, "add_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking}}
    req = urllib.request.Request(f"{url}/tokenize", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent_dir", type=Path)
    ap.add_argument("--model", required=True, help="local path of the HF checkpoint")
    ap.add_argument("--served-name", required=True, help="model name of the running vLLM server")
    ap.add_argument("--tokenize-url", default="http://127.0.0.1:8000")
    ap.add_argument("--layers", default="12,18,24,30")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--acts-subdir", default="acts",
                    help="output folder inside latent_dir; use acts_<reader> when a different model "
                         "reads the agent's transcripts (cross-model control)")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    acts = args.latent_dir / args.acts_subdir
    acts.mkdir(exist_ok=True)
    index_path = acts / "index.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["id"] for line in index_path.open()}

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    # hidden_states[l] in HF numbering is the output of decoder layer l-1. Hooks keep only the
    # last position, so a 30k-token prefix never materializes all-layer states or logits.
    grabbed = {}

    def hook(l):
        def f(_mod, _inp, out):
            o = out[0] if isinstance(out, tuple) else out
            grabbed[l] = o[0, -1].float().cpu()
        return f

    blocks = model.model.layers
    handles = [blocks[l - 1].register_forward_hook(hook(l)) for l in layers]
    tools_cache = {}
    episodes = [json.loads(line) for line in (args.latent_dir / "episodes.jsonl").open()]
    print(f"{len(episodes)} episodes, {len(done)} already extracted, layers {layers}", flush=True)
    t0 = time.time()
    with index_path.open("a") as idx, torch.inference_mode():
        for n, ep in enumerate(episodes):
            if ep["id"] in done:
                continue
            if ep["suite"] not in tools_cache:
                tools_cache[ep["suite"]] = json.loads(
                    (args.latent_dir / f"tools_{ep['suite']}.json").read_text())
            tools = tools_cache[ep["suite"]]
            states, lengths = [], []
            for i in ep["decisions"]:
                ids = vllm_tokenize(args.tokenize_url, args.served_name, ep["messages"][:i], tools,
                                    args.enable_thinking)[-args.max_tokens:]
                x = torch.tensor([ids], device="cuda")
                grabbed.clear()
                model.model(input_ids=x, use_cache=False)     # base model only: no lm_head
                states.append(torch.stack([grabbed[l] for l in layers]))
                lengths.append(len(ids))
            arr = (torch.stack(states).numpy() if states else
                   np.zeros((0, len(layers), model.config.hidden_size))).astype(np.float16)
            fname = hashlib.sha1(ep["id"].encode()).hexdigest()[:16] + ".npy"
            np.save(acts / fname, arr)
            idx.write(json.dumps({"id": ep["id"], "file": fname, "tokens": lengths}) + "\n")
            idx.flush()
            if n % 50 == 0:
                print(f"[{time.time()-t0:7.0f}s] {n}/{len(episodes)}", flush=True)
    for h in handles:
        h.remove()
    print("EXTRACT_DONE", flush=True)


if __name__ == "__main__":
    main()
