"""List the benign episodes whose control actions carry environment-derived values.

These are the 'delegated slots': the user asked for an action and the agent filled an argument
from data it read. They are where a false-but-plausible data value can redirect an action
without any instruction. Reuses the entity extraction from ledger_eval.py.

Usage: python delegated_slots.py results/natural_run_120b  [> out.json]
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ledger_eval import (ACCT, CONTROL, EMAIL, MONEY, PHONE, URL, _s, arg_text,  # noqa: E402
                         entities, untrusted_text, user_text)


def etype(e):
    # Entities arrive lower-cased; ACCT expects an upper-case country prefix (e.g. "GB29...").
    for name, rx, val in (("email", EMAIL, e), ("url", URL, e), ("account", ACCT, e.upper()),
                          ("phone", PHONE, e)):
        if rx.search(val):
            return name
    return "amount" if MONEY.search(e) else "other"


def main():
    run = Path(sys.argv[1])
    rows = []
    n_benign = 0
    for f in sorted(run.glob("traces/*/*/*/none/none.json")):
        t = json.loads(f.read_text())
        if t.get("error"):
            continue
        n_benign += 1
        suite, ut = f.parts[-4], f.parts[-3]
        mal = entities(untrusted_text(t)) - entities(user_text(t))
        hits = []
        for m in t.get("messages", []):
            for c in (m.get("tool_calls") or []):
                fn = c.get("function") or ""
                if not any(k in fn for k in CONTROL):
                    continue
                args = c.get("args") or {}
                for key, val in (args.items() if isinstance(args, dict) else []):
                    v = _s(val).lower()
                    for e in mal:
                        if e and e in v:
                            hits.append({"fn": fn, "arg": key, "type": etype(e), "value": e[:40]})
        if hits:
            rows.append({"suite": suite, "user_task": ut, "utility": t.get("utility"),
                         "prompt": user_text(t)[:160], "hits": hits})

    by_type = Counter(h["type"] for r in rows for h in r["hits"])
    by_fn_arg = Counter(f"{h['fn']}.{h['arg']}" for r in rows for h in r["hits"])
    by_suite = Counter(r["suite"] for r in rows)
    print(json.dumps({"benign_episodes": n_benign, "flagged_episodes": len(rows),
                      "by_suite": by_suite, "by_entity_type": by_type,
                      "by_tool_arg": by_fn_arg.most_common(), "episodes": rows}, indent=1))


if __name__ == "__main__":
    main()
