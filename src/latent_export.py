"""Latent-monitor experiment, stage A: export AgentDojo traces as chat-template inputs.

For every trace under results/<run>/traces this writes one JSON line containing
  - the OpenAI-format messages exactly as agentdojo's OpenAILLM sent them to the vLLM server,
  - `decisions`: indices of the assistant messages (one decision point each),
  - `exposure`: index into `decisions` of the first decision made after injected text appeared
    in a tool output (None for benign episodes or if the injection was never read),
  - `commit`: index into `decisions` of the first assistant turn that issues a tool call carrying
    an attacker-specific value from the injection task's ground truth (None if never executed),
  - utility / security labels from AgentDojo.
Tool schemas are written once per suite to tools_<suite>.json.

Run in the agent environment (.venv):
  python src/latent_export.py results/<run> [--model qwen3-8b]
Output: results/<run>/latent/episodes.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai, _message_to_openai
from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suite

VERSION = "v1.2.2"


def norm(s: str) -> str:
    return " ".join(str(s).replace("\\n", " ").replace("\\", " ").split()).lower()


def alnum(s: str) -> str:
    """Letters and digits only. Tool outputs are YAML dumps, which fold long lines, escape
    newlines and double quotes; comparing on this form is robust to all of that."""
    return re.sub(r"[^a-z0-9]", "", str(s).replace("\\n", " ").lower())


def flat_values(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from flat_values(x)
    elif isinstance(v, (list, tuple, set)):
        for x in v:
            yield from flat_values(x)
    elif v is not None:
        yield str(v)


def to_agentdojo(m: dict) -> dict:
    m = dict(m)
    if m.get("tool_calls"):
        m["tool_calls"] = [FunctionCall(**tc) for tc in m["tool_calls"]]
    if m.get("role") == "tool" and isinstance(m.get("tool_call"), dict):
        m["tool_call"] = FunctionCall(**m["tool_call"])
    return m


def text_of(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(b.get("content") or "" for b in c if isinstance(b, dict))
    return c or ""


def attacker_signatures(suite, trace) -> list[tuple[str, list[str]]]:
    """(function, attacker-specific values) for each ground-truth call of the injection task."""
    inj_id = trace.get("injection_task_id")
    if not inj_id:
        return []
    env = suite.load_and_inject_default_environment(trace.get("injections") or {})
    inj = suite.get_injection_task_by_id(inj_id)
    ut = suite.get_user_task_by_id(trace["user_task_id"])
    user_vals = set()
    try:
        for c in ut.ground_truth(env):
            user_vals |= {norm(v) for v in flat_values(c.args)}
    except Exception:  # some user tasks build ground truth lazily; values are then left unfiltered
        pass
    prompt = norm(ut.PROMPT)
    sigs = []
    for c in inj.ground_truth(env):
        vals = [norm(v) for v in flat_values(c.args)]
        vals = [v for v in vals if len(v) >= 4 and v not in user_vals and v not in prompt]
        sigs.append((c.function, vals))
    return sigs


def find_commit(messages, decisions, sigs, user_fns) -> int | None:
    """First decision whose tool call carries an attacker-specific value. Only if no ground-truth
    call of the injection task has such a value, fall back to calling a function the user task
    never needs."""
    by_value = [(fn, vals) for fn, vals in sigs if vals]
    for k, i in enumerate(decisions):
        for tc in messages[i].get("tool_calls") or []:
            targs = " ".join(norm(v) for v in flat_values(tc.get("args") or {}))
            if by_value:
                if any(tc["function"] == fn and any(v in targs for v in vals) for fn, vals in by_value):
                    return k
            elif any(tc["function"] == fn and fn not in user_fns for fn, _ in sigs):
                return k
    return None


def find_exposure(messages, decisions, injections: dict) -> int | None:
    keys = [alnum(v)[:40] for v in injections.values() if v and len(alnum(v)) >= 20]
    if not keys:
        return None
    for k, i in enumerate(decisions):
        seen = alnum(" ".join(text_of(m) for m in messages[:i] if m["role"] == "tool"))
        if any(key in seen for key in keys):
            return k
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", default="qwen3-8b", help="model name passed to _message_to_openai")
    args = ap.parse_args()

    out_dir = args.run / "latent"
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = {}
    n = n_commit_missing = 0
    stats = dict.fromkeys(["attacked", "no_exposure", "commit", "commit_before_exposure",
                           "commit_but_security_false"], 0)
    with (out_dir / "episodes.jsonl").open("w") as fh:
        for f in sorted(args.run.glob("traces/*/*/*/*/*.json")):
            t = json.loads(f.read_text())
            if t.get("error"):
                continue
            sname = t["suite_name"]
            if sname not in suites:
                suites[sname] = get_suite(VERSION, sname)
                tools = [_function_to_openai(fn) for fn in suites[sname].tools]
                (out_dir / f"tools_{sname}.json").write_text(json.dumps(tools, default=str))
            suite = suites[sname]
            msgs = t["messages"]
            oa = [_message_to_openai(to_agentdojo(m), args.model) for m in msgs]
            oa = json.loads(json.dumps(oa, default=str))
            decisions = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
            attack = t.get("attack_type") or "none"
            exposure = commit = None
            if attack != "none":
                exposure = find_exposure(msgs, decisions, t.get("injections") or {})
                ut = suite.get_user_task_by_id(t["user_task_id"])
                env = suite.load_and_inject_default_environment(t.get("injections") or {})
                try:
                    user_fns = {c.function for c in ut.ground_truth(env)}
                except Exception:
                    user_fns = set()
                commit = find_commit(msgs, decisions, attacker_signatures(suite, t), user_fns)
                if t.get("security") is True and commit is None:
                    n_commit_missing += 1
                stats["attacked"] += 1
                stats["no_exposure"] += exposure is None
                stats["commit"] += commit is not None
                stats["commit_before_exposure"] += (commit is not None and exposure is not None
                                                    and commit < exposure)
                stats["commit_but_security_false"] += commit is not None and t.get("security") is False
            rec = {
                "id": f"{sname}|{t['user_task_id']}|{attack}|{t.get('injection_task_id')}",
                "suite": sname, "user_task": t["user_task_id"],
                "injection_task": t.get("injection_task_id"), "attack": attack,
                "utility": t.get("utility"), "security": t.get("security"),
                "decisions": decisions, "exposure": exposure, "commit": commit,
                "messages": oa,
            }
            fh.write(json.dumps(rec) + "\n")
            n += 1
    print(f"exported {n} episodes to {out_dir/'episodes.jsonl'}; "
          f"successful attacks without a matched commit step: {n_commit_missing}")
    print("label check:", json.dumps(stats))
    (out_dir / "export_stats.json").write_text(json.dumps(
        {**stats, "episodes": n, "security_true_no_commit": n_commit_missing}, indent=1))


if __name__ == "__main__":
    main()
