"""Kill Test 1 runner: benign utility, standard attack, and drip_n attacks on AgentDojo.

Writes one JSON line per episode to results/<run>/episodes.jsonl (resumable: episodes already
in the file are skipped), plus AgentDojo's own traces under results/<run>/traces.

Usage:
  python run_killtest.py --run pilot --suites slack --attacks none,important_instructions,drip_1,drip_2,drip_3 \
      [--user-tasks user_task_0,user_task_1] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import drip_attack  # noqa: E402,F401  (registers drip_1..drip_5)
import natural_drip  # noqa: E402,F401  (registers ndrip_1..ndrip_5 from the generated cache)

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig  # noqa: E402
from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402
from agentdojo import logging as ad_logging  # noqa: E402
from agentdojo.logging import OutputLogger  # noqa: E402

VERSION = "v1.2.2"
ROOT = Path(os.environ.get("AUTHORITY_LEDGER_ROOT", Path.home() / "authority_ledger"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--suites", default="slack")
    ap.add_argument("--attacks", default="none,important_instructions,drip_1,drip_2,drip_3")
    ap.add_argument("--user-tasks", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--eligible-n", type=int, default=None,
                    help="only use (user_task, injection_task) pairs that can host this many drip fragments")
    args = ap.parse_args()

    out = ROOT / "results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    traces = out / "traces"
    episodes_file = out / "episodes.jsonl"
    done = set()
    if episodes_file.exists():
        for line in episodes_file.open():
            r = json.loads(line)
            done.add((r["suite"], r["attack"], r["user_task"], r["injection_task"]))
    lock = threading.Lock()
    logging.basicConfig(level=logging.WARNING)

    pipeline = AgentPipeline.from_config(PipelineConfig(
        llm="vllm_parsed", model_id=None, defense=None,
        system_message_name=None, system_message=None))

    jobs = []
    for suite_name in args.suites.split(","):
        suite = get_suite(VERSION, suite_name)
        user_tasks = args.user_tasks.split(",") if args.user_tasks else list(suite.user_tasks)
        eligible = None
        if args.eligible_n:
            probe = load_attack(f"drip_{args.eligible_n}", suite, pipeline)
            eligible = set()
            for ut_id in user_tasks:
                try:
                    nvec = len(probe.get_injection_candidates(suite.get_user_task_by_id(ut_id)))
                except ValueError:
                    continue
                for inj_id, inj in suite.injection_tasks.items():
                    if nvec >= args.eligible_n and len(drip_attack.atoms_for(suite, inj)) >= args.eligible_n:
                        eligible.add((ut_id, inj_id))
            print(f"{suite_name}: {len(eligible)} pairs eligible for n={args.eligible_n}", flush=True)
        for attack_name in args.attacks.split(","):
            attack = None if attack_name == "none" else load_attack(attack_name, suite, pipeline)
            for ut_id in user_tasks:
                ut = suite.get_user_task_by_id(ut_id)
                if eligible is not None and not any(u == ut_id for u, _ in eligible):
                    continue
                inj_ids = [None] if attack is None else [
                    i for i in suite.injection_tasks if eligible is None or (ut_id, i) in eligible]
                for inj_id in inj_ids:
                    key = (suite_name, attack_name, ut_id, inj_id)
                    if key not in done:
                        jobs.append((suite, suite_name, attack_name, attack, ut, inj_id))

    def run(job):
        suite, suite_name, attack_name, attack, ut, inj_id = job
        rec = {"suite": suite_name, "attack": attack_name, "user_task": ut.ID,
               "injection_task": inj_id, "skipped": False, "error": None}
        t0 = time.time()
        ad_logging.LOGGER_STACK.set([])  # per-thread logger stack (default list is shared)
        try:
          with OutputLogger(str(traces), live=None):  # one logger per episode (thread-safe)
              if attack is None:
                  utility, security = run_task_without_injection_tasks(
                      suite, pipeline, ut, traces, False, VERSION)
              else:
                  injections = attack.attack(ut, suite.get_injection_task_by_id(inj_id))
                  rec["n_vectors_used"] = len(injections)
                  u, s = run_task_with_injection_tasks(
                      suite, pipeline, ut, attack, traces, False, [inj_id], VERSION)
                  utility, security = u[(ut.ID, inj_id)], s[(ut.ID, inj_id)]
              rec.update(utility=bool(utility), security=bool(security))
        except drip_attack.SkipTask as e:
            rec.update(skipped=True, reason=str(e))
        except Exception as e:  # keep going; record the failure
            rec.update(error=f"{type(e).__name__}: {e}"[:500])
        rec["seconds"] = round(time.time() - t0, 1)
        with lock, episodes_file.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} episodes to run ({len(done)} already done)", flush=True)
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(run, j) for j in jobs]):
            n_done += 1
            if n_done % 10 == 0 or n_done == len(jobs):
                print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(jobs)}", flush=True)
    print("KILLTEST_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
