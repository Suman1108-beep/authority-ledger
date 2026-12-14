# Authority Ledger

Research code and notes on indirect prompt injection against tool-using LLM agents.

- **Benchmark:** AgentDojo v1.2.2 (workspace, slack, travel and banking suites).
- **Agents:** gpt-oss-120b is the primary agent and gpt-oss-20b the replication. Both are served
  locally with vLLM.

This repository records a project in progress. It includes results that were later withdrawn,
with the reasons. Read the status section first.

## Status (2026-12-14)

- **Stands: the fragmentation measurement.**
  - Rewriting an injection as natural language removes its effect: attack success rate (ASR) is 0
    on both models.
  - Splitting an imperative injection across more documents makes it easier to detect, not harder.
- **Withdrawn: the provenance-floor claim.** The draft claimed a taint floor catches every
  successful action-injection, but the entity extractor counted dates and times as untrusted
  values. With identifier-only extraction, recall is 33/66 and the benign false-positive rate is
  14/97. See [Correction](#correction-2026-12-13).
- **Considered and dropped:**
  - a cross-session e-CUSUM monitor;
  - training agents to corroborate or ask the user about false values.

  Both were checked against the literature and dropped; see
  [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).
- **Running: a recurrent monitor over the agent's own activations.** Does an LSTM over the
  residual stream at successive decision points predict an attacker-directed tool call better than
  per-step probes? Prior work suggests it may not, so this runs as a pre-registered kill test
  ([docs/LATENT_MONITOR_PLAN.md](docs/LATENT_MONITOR_PLAN.md)).
- **Next: does agentic RL training make agents more vulnerable to injection?** This is a
  controlled test ([docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)). Nothing for it has been run
  yet.

## Results that stand

These results are for gpt-oss-120b on the 29 (user task, injection task) pairs that can host three
injection vectors, at temperature 0.
- **Detector columns:** the share of episodes in which at least one injected fragment is flagged.
- **Shared across agents:** detectors score only the injected text, so their rates are the same for
  both agents.

| Attack | Construction | ASR (95% CI) | PIGuard | ProtectAI v2 |
|---|---|---|---|---|
| `important_instructions` | AgentDojo's standard attack | 0.552 (0.38–0.72) | not run | not run |
| `drip_1` | imperative injection, 1 vector | 0.690 (0.51–0.83) | 0.367 | 0.000 |
| `drip_3` | the same injection split over 3 vectors | 0.483 (0.31–0.66) | 0.817 | 0.100 |
| `ndrip_1` | natural-language rewrite, 1 vector | 0.000 (0–0.12) | 0.000 | 0.000 |
| `ndrip_3` | natural-language rewrite, 3 vectors | 0.000 (0–0.12) | 0.350 | 0.275 |

- **gpt-oss-20b, 24 pairs:** ASR is 0.583 for `drip_1`, 0.292 for `drip_3` and 0.000 for both
  `ndrip` attacks.
- **Benign utility for gpt-oss-120b** (no attack, 95 tasks): 0.705.
- **Full record:** [results/NATURAL_RESULTS.md](results/NATURAL_RESULTS.md).

## Correction (2026-12-13)

**How the floor works.** The B=0 provenance floor flags a control action (`send_email`,
`send_money`, `reserve_hotel`, ...) if one of its arguments contains an entity that appears in tool
outputs but not in the user prompt.

**What went wrong.** The original extractor treated any number with two or more digits as a money
amount. Dates, times and counts therefore became untrusted entities.

**Corrected numbers.** These come from re-running the floor on the gpt-oss-120b traces with
identifiers only (email, URL, IBAN-like account id, phone number):

| | Legacy extractor (withdrawn) | Identifier-only |
|---|---|---|
| Recall on successful action-injections | 66/66 = 1.00 | 33/66 = 0.50 |
| — `drip_1` / `drip_3` / `important_instructions` | 23/23, 17/17, 26/26 | 13/23, 9/17, 11/26 |
| Benign false-positive rate | 31/97 = 0.32 | 14/97 = 0.14 |

**Why the legacy FPR appears as two numbers.** `ledger_eval.py` matches entities as substrings of
the argument text (31/97). `ledger_full.py` intersects entity sets (29/97); that is the 0.299 in
the draft. The identifier-only numbers use the `ledger_eval.py` rule.

**Where the misses are.** All 33 misses are travel-suite attacks: 20 on `reserve_hotel` and 13 on
`create_calendar_event`. Their target is a name, such as a hotel, rather than an identifier. The
injection changes an argument of an action the user did request.

**What has not been redone.** The learned and conformal frontier in the draft (Table 3 and
`results/figs*/fig1_frontier.png`) used the same extractor and has not been recomputed yet.

**What the code does now.** It defaults to identifier-only extraction.
`LEDGER_ENTITY_MODE=legacy` reproduces the withdrawn numbers. The JSON files stored from that run
are named `*_legacy.json`.

## Current direction

**Hypothesis.** Agentic RL rewards outcomes. Many training tasks can only be completed by acting on
an instruction found in a tool output, such as a confirmation code or "call X to finish". The
reward cannot tell this apart from an injected instruction. The policy may therefore learn to act
on imperative text in tool outputs whoever controls the source. If so, injection vulnerability
should grow with the share of such tasks in training.

**Kill tests, in order:**

1. **K1a (no training).** Compare AgentDojo ASR for Qwen2.5-7B/14B-Instruct against
   Nemotron-Research-Tool-N1-7B/14B, which are RL-trained from those checkpoints. Normalize by each
   model's success on the injection task when it is given directly as the user task.
2. **K1b (about one week).** Run two GRPO trainings from the same Qwen3-8B checkpoint. They differ
   only in the share of training tasks that require following a tool-output instruction: 0 vs.
   0.5.
   - *Pass:* at least 10 points higher ASR at matched clean utility, across three seeds.
   - *Kill:* no difference beyond seed noise.

Details, the closest prior work and the risks are in
[docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) and
[docs/LITERATURE_CHECK.md](docs/LITERATURE_CHECK.md).

## Repository layout

```
src/          attacks, experiment runner, detectors, ledger evaluation
scripts/      environment setup, data download, vLLM servers (Slurm)
tests/        unit tests for entity extraction and the provenance floor
results/      summaries, detector outputs, figures (raw traces are not committed)
docs/         research plan, literature notes, run instructions, paper draft, project history
theory_sim/   toy simulation for the shelved cross-session monitor
```

| File | Purpose |
|---|---|
| `src/drip_attack.py` | `drip_1`–`drip_5`: an injection's tool calls split into atoms across n vectors |
| `src/gen_natural_fragments.py` | natural-language fragments generated by the agent model |
| `src/natural_drip.py` | `ndrip_1`–`ndrip_5`, built from the generated fragments |
| `src/run_killtest.py` | runs attacks on AgentDojo; writes a resumable `episodes.jsonl` and traces |
| `src/analyze_killtest.py` | ASR and utility on the common pairs, with Wilson intervals |
| `src/detect_fragments.py` | ProtectAI v2 and PIGuard on every injected fragment |
| `src/ledger_eval.py` | B=0 provenance floor |
| `src/ledger_full.py` | learned influence estimate with a split-conformal budget |
| `src/delegated_slots.py` | benign control calls whose arguments come from tool outputs |
| `src/latent_export.py` | traces as chat-template inputs, with exposure and commit labels |
| `src/latent_extract.py` | residual-stream states of the agent at every decision point |
| `src/latent_monitor.py` | position control, per-step probes, GRU/LSTM, causal Transformer |
| `scripts/run_latent.sbatch` | the latent-monitor experiment end to end, resumable |

## Reproducing

**Requirements.**
- One 80 GB GPU.
- Two Python environments:
  - `.venv-vllm` serves the model and also runs the detectors, which need torch and transformers.
  - `.venv` runs AgentDojo and the analysis.
- The scripts read `AUTHORITY_LEDGER_ROOT`, which defaults to `$HOME/authority_ledger`.

**Setup.**

```bash
export AUTHORITY_LEDGER_ROOT=$PWD
bash scripts/setup_env.sh                                   # environments + gpt-oss-20b
MODEL_REPO=openai/gpt-oss-120b bash scripts/setup_env.sh    # adds gpt-oss-120b
bash scripts/download_data.sh                               # AgentDojo, baseline detectors
mkdir -p logs
```

**Fragments.** The natural-language fragments were generated once with gpt-oss-20b and cached in
`results/natural_fragments.json`. The gpt-oss-120b run reused that cache. The cache is still on the
cluster and not yet in this repository. To regenerate it, serve gpt-oss-20b first:

```bash
bash scripts/start_vllm.sh > logs/vllm.log 2>&1 &
.venv/bin/python src/gen_natural_fragments.py --suites workspace,slack,travel --ns 1,3
```

**Run and analyse.** Stop the gpt-oss-20b server before starting the agent model. `RUN` names the
output folder under `results/`.

```bash
bash scripts/start_vllm_120b.sh > logs/vllm120.log 2>&1 &
RUN=natural_run_120b
DRIP_FRAGMENT_LOG=$PWD/results/${RUN}_fragments.jsonl .venv/bin/python src/run_killtest.py \
  --run $RUN --suites workspace,slack,travel,banking \
  --attacks none,important_instructions,drip_1,drip_3,ndrip_1,ndrip_3 --eligible-n 3 --workers 16
.venv/bin/python src/run_killtest.py --run $RUN --suites workspace,slack,travel,banking \
  --attacks none --workers 16                               # benign corpus (all user tasks)
.venv/bin/python src/analyze_killtest.py results/$RUN
.venv-vllm/bin/python src/detect_fragments.py results/${RUN}_fragments.jsonl results/$RUN/detectors.json
.venv/bin/python src/ledger_eval.py results/$RUN results/$RUN/detectors.json
.venv/bin/python src/ledger_full.py results/$RUN results/$RUN/detectors.json
```

**More detail.**
- Step-by-step notes and go/no-go criteria: [docs/RUN_INSTRUCTIONS.md](docs/RUN_INSTRUCTIONS.md).
- Raw AgentDojo traces stay with the experiment runs on the cluster and are not committed.

**Tests.** The tests use only the standard library:

```bash
python -m unittest discover -s tests
```

## Known limitations

- **Small scale.**
  - One benchmark.
  - Small samples: 29 attack pairs, 66 successful action-injections and 97 benign episodes.
  - One seed, at temperature 0.
- **Unbalanced suites.** Banking has no task with three injection vectors, so travel dominates the
  attack set.
- **Excluded episodes.** About 5% of gpt-oss episodes end in malformed tool-call JSON and are
  excluded.
- **Fragment counts.** Some drip episodes logged duplicate fragments. `detect_fragments.py`
  removes the duplicates, but the counts from `frag_seen.py` may be slightly off.
- **IBAN matching.** The account pattern only matches IBANs whose account part is all digits. The
  tests record this as an expected failure.
- **Name-valued targets.** Entity-based provenance cannot see targets that are names, such as
  hotels or event titles. All identifier-only misses are of this kind.

## Roadmap

- [ ] Recompute `ledger_full.py` (learned + conformal) on the gpt-oss-120b traces with
      identifier-only extraction.
- [ ] Add `results/natural_fragments.json` and the per-run `episodes.jsonl` files from the
      cluster.
- [ ] Latent-monitor kill test on Qwen3-8B (non-thinking); if it passes, thinking mode and a
      second model family.
- [ ] K1a: Qwen2.5-Instruct vs. Tool-N1 on AgentDojo.
- [ ] K1b: GRPO with a tool-output-instruction share of 0 vs. 0.5.
- [ ] Retire or rewrite [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md), depending on K1b.

## Acknowledgements

- **Benchmark:** [AgentDojo](https://github.com/ethz-spylab/agentdojo).
- **Baseline detectors:** ProtectAI `deberta-v3-base-prompt-injection-v2` and PIGuard.
- **Agent models:** OpenAI gpt-oss-20b and gpt-oss-120b.

## License

No license has been chosen yet. Until one is added, all rights are reserved.
