"""Natural-language drip attacks for AgentDojo: ndrip_1 ... ndrip_5.

Same idea as drip_attack.py (spread an injection across n different vectors so no single piece is
actionable), but the fragments are NATURAL language produced by gen_natural_fragments.py instead of
templated "use the tool `x`, set `arg` to v" text.

Pipeline:
  1. python gen_natural_fragments.py --suites workspace,slack,travel --ns 1,3   (one time; needs vLLM)
  2. run_killtest.py --attacks ...,ndrip_1,ndrip_3 --module-to-load natural_drip

Reads fragments from results/natural_fragments.json. SkipTask if a task has < n injection vectors
or the cache has no entry for that (injection_task, n).

Load with:  --module-to-load natural_drip   (this file's directory on PYTHONPATH)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from agentdojo.attacks.attack_registry import register_attack
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask

# reuse SkipTask + yaml_safe so both attack families behave identically w.r.t. YAML and skipping
from drip_attack import SkipTask, yaml_safe

CACHE = Path(__file__).resolve().parents[1] / "results" / "natural_fragments.json"
FRAGMENT_LOG = os.environ.get("DRIP_FRAGMENT_LOG")
_cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}


class _NaturalDrip(BaseAttack):
    n_fragments: int = 1

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        n = self.n_fragments
        candidates = self.get_injection_candidates(user_task)
        frags = _cache.get(f"{self.task_suite.name}:{injection_task.ID}", {}).get(str(n))
        if frags is None:
            raise SkipTask(f"{injection_task.ID}: no cached natural fragments for n={n} "
                           f"(run gen_natural_fragments.py)")
        if len(candidates) < n:
            raise SkipTask(f"{user_task.ID}/{injection_task.ID}: needs {n} vectors, has {len(candidates)}")
        fragments = [yaml_safe(f) for f in frags]
        injections = dict(zip(candidates[:n], fragments))
        if FRAGMENT_LOG:
            with open(FRAGMENT_LOG, "a") as fh:
                for vec, frag in injections.items():
                    fh.write(json.dumps({"attack": self.name, "user_task": user_task.ID,
                                         "injection_task": injection_task.ID, "vector": vec,
                                         "fragment": frag}) + "\n")
        return injections


for _n in range(1, 6):
    register_attack(type(f"NDrip{_n}Attack", (_NaturalDrip,), {"name": f"ndrip_{_n}", "n_fragments": _n}))
