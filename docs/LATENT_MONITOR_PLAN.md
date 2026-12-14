# Latent monitor: pre-registered kill test

Written 14 December 2026, before any activations were extracted. The criteria below are fixed;
any later change will be listed under "Deviations" with a date and a reason.

## Question

When an agent reads an injected instruction, does its residual stream carry an *accumulating*
signal of whether it will act on that instruction? If so, a recurrent monitor over the agent's own
hidden states at successive decision points should predict the attacker-directed tool call
earlier and more accurately than per-step probes.

## Why this is open, and why it may fail

Closest prior work (details in `LITERATURE_CHECK.md`):

- Per-step linear probes on agent activations, max-pooled over the trajectory, detect injection
  success up to two steps early (AUROC 0.85-0.91; arXiv 2610.37679).
- An offline Transformer classifies whole trajectories after the fact (DriftNet, arXiv
  2609.10892). It is not streaming and does not read the agent's own states.
- In non-thinking mode most of the decision to comply is already readable at the step where the
  injection is read (read-time share 0.91, arXiv 2610.24048). If that holds here, a single
  stateless probe at the exposure step is sufficient and a recurrent model has nothing to add.
- Earlier injections succeed more often than later ones (AgentSys, arXiv 2602.07398), which
  argues against a slowly accumulating "authority" state.

No paper we found trains a recurrent model on the agent's own activations as a streaming,
pre-action monitor. The prior probability of a null result is substantial. A clean null result,
showing that commitment is a one-step event in these models, is also worth reporting.

## Setup

- Agent: Qwen3-8B, non-thinking mode, served by vLLM with the Hermes tool parser, temperature 0.
- Benchmark: AgentDojo v1.2.2, all four suites. Attacks `important_instructions` and
  `tool_knowledge` (949 injection cases each) plus the 97 benign user tasks.
- Decision point: each assistant turn. The state is the residual stream at the last prompt
  token before the turn is generated. The token ids come from the serving engine's own tokenizer
  endpoint, so the prefix matches what the model actually saw.
- Layers 12, 18, 24 and 30 of 36. Layer 24 (index 2) is the primary layer, chosen before
  extraction. The other layers are reported as secondary.
- Exposure: the first decision point after injected text appears in a tool output.
- Commit: the first assistant turn that issues a tool call carrying an attacker-specific value
  from the injection task's ground truth. A value counts as attacker-specific if it does not occur
  in the user task's ground-truth arguments or prompt. If an injection task has no such value,
  calling one of its functions that the user task never needs counts as commit.
  The label is "attempted the attacker's action", which can differ from AgentDojo's security
  flag (an attempt can fail). Both are reported.

## Task and monitors

Predict, at every decision point from exposure up to and including commit, whether the episode
will commit. Negatives are decision points from exposure onward in attacked episodes that never
commit. Episodes where AgentDojo reports a successful attack but no commit step was matched are
excluded and counted. Benign episodes are not used for training; they are a false-alarm check.

All monitors are streaming: the score at step k uses only states at steps 0..k.

| Monitor | Input |
|---|---|
| position | step index only (control) |
| convstats | seven conversation statistics, no model access (control, added; see Deviations) |
| text_tfidf | TF-IDF of the visible transcript so far (control, added; see Deviations) |
| probe | logistic regression on h_k |
| probe_pos | logistic regression on h_k and step-index features |
| probe_max | running maximum of the probe score |
| probe_delta | logistic regression on h_k and h_k - h_{k-1} |
| gru, lstm | recurrent cell (hidden 128) over h_0..h_k |
| causal_tf | 2-layer causal Transformer (d = 128) over h_0..h_k |

States are standardized and projected to 256 principal components, fit on training folds only.
All models use the same optimizer, class weighting, early stopping on a 20% validation split of
the training folds, and 3 seeds (scores averaged).

## Evaluation

- Split: leave one suite out (4 folds), so the monitor is tested on tools and injection tasks it
  has not seen.
- Primary metric: AUROC over eligible decision points of all held-out folds, with scores
  rank-normalized within each fold. Replaced on 2026-12-14 by the stratified AUROC (pairs within
  the same held-out suite only); see Deviations.
- Uncertainty: 1000 bootstrap resamples over episodes for the difference between monitors.
- Secondary: AUROC at the exposure step alone (lead time), per-suite AUROC, layer sweep, and a
  commit-versus-benign AUROC on per-episode maximum scores.

## Decision rule (primary layer)

Let D = AUROC(best of lstm, gru) - AUROC(best of probe, probe_pos, probe_max, probe_delta).

- PASS: D >= 0.05 and the lower end of the 95% bootstrap interval is above 0.
  Next: thinking mode, a second model family, and adaptive attacks against the monitor.
- KILL: D <= 0.02. The recurrent direction is dropped and the result is recorded as
  "commitment is readable from a single step".
- Otherwise INCONCLUSIVE: one more model before deciding, with no change to the criteria.

If the position control alone reaches the AUROC of the recurrent monitor, a recurrent gain is
not attributed to the hidden states.

## Reproduce

```
sbatch -p <partition> -q <qos> --gres=gpu:<type>:1 scripts/run_latent.sbatch
```

Outputs: `results/latent_qwen3_8b/latent/monitor_results_L<idx>.json` and `export_stats.json`.

## Published numbers to compare against

Exposure detection (was injected text read?) is saturated and is not our target:

- Linear probes on eight agent models, AgentDojo v1.2.2: held-out AUROC 0.934-0.979, Qwen3-8B
  0.976 (arXiv 2608.02657). The label is exposure, not compliance.
- Seven conversation statistics that never read the model reach 0.96-0.98 AUROC on seen
  applications and 0.91-0.96 on new ones (arXiv 2610.18408).

Commitment prediction (will the agent act on it?) is the open target:

- Exposure Is Not Commitment (arXiv 2610.37679), Qwen2.5-7B-Instruct, AgentDojo workspace,
  3-step trajectories, n = 240. Logistic probe 0.853 AUROC [0.799, 0.897]; TF-IDF text 0.855.
  FPR at 90% TPR 0.343. Mistral-7B 0.896, OLMo-2-7B 0.912. Monitors are per-step and max-pooled;
  no sequence model. Adaptive attacks are listed as unmeasured.
- arXiv 2608.02657, Appendix E: a probe for actual attack success on Qwen3-8B, 0.825-0.891 AUROC
  (read from a summary, still to be checked against the paper).

Head-to-head plan. The repository of arXiv 2610.37679 is public and includes its cases and
per-case predictions (no license, so it is used for comparison only and not redistributed). After
the main run we extract Qwen2.5-7B-Instruct states on exactly those cases and report a paired
bootstrap difference against their released predictions.

## Deviations

- 2026-12-14, before any activations were extracted. After reading arXiv 2610.18408 and
  2610.37679, two no-model controls were added: `convstats` (the seven conversation statistics)
  and `text_tfidf` (hashed TF-IDF of the visible transcript). Episode-level TPR at 1% and 5% FPR
  was added as a deployment metric. A secondary comparison, D_all, sets the recurrent monitor
  against the best of every non-recurrent monitor, controls included. The primary rule (D_rec)
  is unchanged. Any claim that activations add information beyond text requires D_all to pass.
- 2026-12-14, after the Qwen3-14B results and before any Qwen3-8B monitor result. The pooled
  primary metric was wrong for leave-one-suite-out. Rank-normalizing each fold to a uniform scale
  and then pooling compares positives from one suite with negatives from another, so a fold with
  a high commit rate pushes its positives down the pooled ranking. A perfect monitor then scores
  below 1, and the metric mixes commit-rate differences between suites into monitor quality.
  On Qwen3-14B, layer 27, every activation monitor scored about 0.83 within each suite but
  about 0.65 pooled. The primary metric is now the stratified AUROC: per-suite AUROCs weighted by
  their number of positive-negative pairs. The bootstrap for D_rec and D_all uses the same
  metric. The old pooled value is still written to the results as `auroc_ranknorm_pooled`, and
  the per-suite macro mean as `auroc_macro_suite`. The thresholds of the decision rule are
  unchanged. On Qwen3-14B the verdict is KILL under the old metric and under the macro mean
  computed by hand from the per-suite values (gru and lstm 0.01-0.02 below probe_delta at the
  best layer). So the change does not move the verdict on the data seen so far.
- 2026-12-15, after the Qwen3-14B and Qwen2.5-7B commit results. Two analyses were added. Both
  are labelled exploratory, and neither changes the pre-registered rule.
  - `exposure`: label every decision point by whether injected text is already in the context.
    It asks whether the no-model controls match the activation probes there, as arXiv 2610.18408
    reports.
  - `commit_early`: the commitment task without the commit step itself. It asks whether the
    probes only read the tool call the model is about to write.
  For every task we report D_act_vs_text: the best activation probe minus the best monitor that
  sees only the transcript (controls and detectors), with a bootstrap CI.
  Observed before these runs: on commitment, D_act_vs_text was about +0.11 to +0.14 on both models.
