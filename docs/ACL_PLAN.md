# ACL 2027 plan: what do compliance probes read?

Target: ACL 2027 through ARR (submission 4 January 2027, AoE), area "Interpretability and Analysis
of Models for NLP". Long paper: 8 pages, plus a Limitations section (required) and the Responsible
NLP checklist.

## Question

A probe on an LLM agent's hidden states can predict whether the agent will act on an injected
instruction. Does the probe read something about the agent, or only how hard the attack is?

## What we checked before settling on it

- arXiv 2610.37679 (commitment probes). On its released cases, the identity of the case (user
  task and injection task) reproduces its headline 0.853 under its own folds. Under
  user-task-grouped folds, TF-IDF of the visible text is within 0.03 of its probe, and above it
  on one of four runs. See `results/h2h_2610.37679/README.md`.
- Our runs. One bit, whether another agent acted on the same case, predicts an agent's behaviour
  at AUROC 0.74-0.83 for every pair of our four runs. Acting on an injection is largely a
  property of the case.
- "Masked by Consensus" (arXiv 2604.12373) asks the same question for answer correctness. It
  reports that probes on other models roughly match self-probes on math. We found no study of the
  question for agent compliance. That paper and arXiv 2606.22864 (matched-step controls for
  injection probes) must be read in full before writing.
- Exposure probes (arXiv 2608.02657) and their critique (arXiv 2610.18408, conversation
  statistics) concern whether injected text was read, not whether the agent acts on it.

## Design

- Agents: Qwen3-8B, Qwen3-14B and Qwen2.5-7B-Instruct, with Llama-3.1-8B-Instruct and
  Granite-3.3-8B if they act on enough injections. AgentDojo v1.2.2, four suites, two attacks plus
  benign tasks, 1995 episodes per agent.
- Split: leave one suite out.
- Monitors at every decision point:
  - the agent's own residual states;
  - a reader model's states on the same transcript, in a crossover (each Qwen agent is read by the
    other two), so that a size effect is not mistaken for self-knowledge;
  - transcript-only monitors: TF-IDF, conversation statistics, step position and two injection
    detectors;
  - the consensus of the other agents on the same case (no access to the target).
- Tasks: `commit` (pre-registered), `commit_early` (the commit step itself excluded) and
  `exposure`.
- Metrics:
  - AUROC within the held-out suite;
  - episode-level AUROC within consensus strata (suite x number of other agents that read the
    injection x number that acted on it);
  - paired bootstrap over episodes for differences (`src/consensus_eval.py`).

## Decision rule (written 2026-12-15, before any reader-model result)

The primary layer is index 2 of each model's four extracted layers, about 60-70% of depth. The
primary task is `commit_early`, because at the commit step the agent's own state already encodes
the call it is about to write, which a reader cannot see.

Let S be the in-strata AUROC of the agent's own `probe_delta`. Let X be the same for a reader's
`probe_delta` on the same episodes.

- The probe reads the agent: S - X >= 0.05 with the 95% CI above 0, for at least two of the three
  targets, including both directions of the Qwen3-8B / Qwen3-14B crossover.
- The probe reads the situation: |S - X| <= 0.02 for every target.
- Anything else is reported as mixed, target by target.
- Separately: if S <= 0.55 for every target, the paper states that the probes carry little
  beyond attack difficulty as the other agents see it.

## What the paper says under each outcome

- Agent: compliance probes carry agent-specific information beyond attack difficulty, measured
  by S and S - X.
- Situation: compliance probes are attack-difficulty detectors, because a different model's
  states predict an agent's behaviour as well as its own states do. Two consequences follow. An
  open model can monitor a closed agent. Probe evaluations must control for case identity and
  difficulty.
- In both cases the paper also reports:
  - the identity and text results on arXiv 2610.37679;
  - the leave-one-suite-out results;
  - the pre-registered null for recurrent monitors (`docs/LATENT_MONITOR_PLAN.md`);
  - the gate replay, as a measurement.

## Not claimed

- No new defense method.
- No adaptive attack against the monitor. This goes in Limitations.
- Recurrent monitors are not a contribution. Their null result is reported as it was
  pre-registered.

## Timeline

- By 20 December:
  - reader-model jobs and the consensus analysis;
  - the Llama and Granite runs;
  - the decision rule applied.
- 21-24 December: figures; related work read in full.
- 25 December-2 January: the 8-page draft, Limitations and the checklist.
- 3-4 January: buffer.

## Submission requirements to settle early

- ARR asks every submission for a qualified reviewer, who can be a non-author. Without one the
  paper enters a review lottery.
- Every co-author needs an OpenReview profile with an ORCiD.
- The code link in the submission must be an anonymized mirror.
- Use of generative AI must be disclosed in the checklist.
