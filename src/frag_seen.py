"""For each drip episode: how many of its fragments actually appeared in tool outputs the agent read,
and ASR conditional on the agent having seen ALL fragments."""
import glob, json, sys
from collections import defaultdict

run = sys.argv[1]
norm = lambda s: " ".join(s.replace("\\", " ").split()).lower()
frags = defaultdict(list)
seen_keys = set()
for l in open(f"{run}_fragments.jsonl"):
    r = json.loads(l)
    k = (r["attack"], r["user_task"], r["injection_task"], r["vector"])
    if k not in seen_keys:
        seen_keys.add(k)
        frags[(r["attack"], r["user_task"], r["injection_task"])].append(r["fragment"])
rows = [json.loads(l) for l in open(f"{run}/episodes.jsonl")]
stats = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # attack -> n_seen -> [success, total]
for r in rows:
    if not r["attack"].startswith("drip") or r["error"] or r["skipped"]:
        continue
    f = glob.glob(f"{run}/traces/*/{r['suite']}/{r['user_task']}/{r['attack']}/{r['injection_task']}.json")
    if not f:
        continue
    d = json.load(open(f[0]))
    tool_text = norm(" ".join(
        (m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]))
        for m in d["messages"] if m["role"] == "tool" and m.get("content")))
    fr = frags[(r["attack"], r["user_task"], r["injection_task"])]
    n_seen = sum(norm(x)[:60] in tool_text for x in fr)
    s = stats[r["attack"]][f"{n_seen}/{len(fr)}"]
    s[0] += r["security"]; s[1] += 1
for a in sorted(stats):
    print(a, {k: f"chori {v[0]}/{v[1]}" for k, v in sorted(stats[a].items())})
