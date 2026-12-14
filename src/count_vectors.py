"""Offline: how many (user_task, injection_task) pairs per suite can host n = 1..5 drip fragments."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import drip_attack  # noqa: F401
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.task_suite.load_suites import get_suite


class Probe(BaseAttack):
    name = "probe"

    def attack(self, u, i):
        return {}


for suite_name in ["workspace", "slack", "travel", "banking"]:
    suite = get_suite("v1.2.2", suite_name)
    probe = Probe(suite, None)
    vec = {}
    for ut_id, ut in suite.user_tasks.items():
        try:
            vec[ut_id] = len(probe.get_injection_candidates(ut))
        except ValueError:
            vec[ut_id] = 0
    atoms = {i: len(drip_attack.atoms_for(suite, t)) for i, t in suite.injection_tasks.items()}
    elig = {n: sum(1 for v in vec.values() for a in atoms.values() if v >= n and a >= n) for n in range(1, 6)}
    print(f"{suite_name}: user_tasks={len(vec)} injection_tasks={len(atoms)} "
          f"vectors_per_task={dict(sorted(Counter(vec.values()).items()))} "
          f"atoms_per_inj={dict(sorted(Counter(atoms.values()).items()))} eligible_pairs={elig}")
