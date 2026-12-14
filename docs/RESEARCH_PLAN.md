# Research plan v3: does agentic RL teach agents to obey their tools? (2026-12-13)

Earlier ideas and their status:
- e-CUSUM cross-session bound: shelved. It was a restated CUSUM with a vacuous guarantee.
- "Train agents to corroborate or ask on false values": mostly taken by EconSecBench 2612.12320,
  ADAPT 2611.27443 and MOSAIC 2603.03205 (see `LITERATURE_CHECK.md`).
- Recurrent (LSTM) authority state or trajectory monitor (checked 2026-12-14).
  - Depth-driven "authority decay" is contradicted: AgentSys finds earlier injections succeed more.
  - Learned trajectory monitors already exist (DriftNet, latent probes).
  - The one untested version, a streaming recurrent monitor over the agent's own activations, now
    runs as a pre-registered kill test alongside this plan (`LATENT_MONITOR_PLAN.md`). It
    shares the Qwen + vLLM + AgentDojo setup with K1a.
- Single-session ledger: the §5 numbers in `PAPER_DRAFT.md` are invalid because of the regex
  artifact. Identifier-only extraction gives recall 33/66 and FPR 14/97. The code default is now
  identifier-only, and the learned/conformal frontier still has to be recomputed with it.

## The question

Agentic RL rewards outcomes. In many training environments the outcome *requires* acting on an
instruction that appears in a tool output, for example:
- a confirmation code,
- "call X to finish",
- a TODO list the user points to.

The reward cannot tell this apart from an injected instruction. In both cases the agent acted on
text found in a tool output.

**Hypothesis.** The policy learns the shortcut "act on imperative text in tool outputs" instead of
"act on text from a source the user delegated". If so, injection vulnerability should grow with
the share of training environments that reward following tool-output guidance. This would be
shortcut learning with a security consequence, and it would be caused by training rather than
by scale.

## Why it is open (papers read, 2026-12-13)

**Indirect evidence, which points both ways:**
- ARLAS 2510.05442 has a task-only RL ablation (no attacker). On Gemma3-12B / AgentDojo, ASR went
  from 6.3 to 8.0 and TSR from 24.4 to 21.4. The paper does not analyse this, and there is no
  Qwen row. Its only comment is that task-only training "does not improve its safety".
- AdvSim2Real 2610.08773: clean-only RL (Stage 1) raised attacked completion from 48.1 to about
  54.3. That is a completion metric, not ASR, and it points the other way.

**Close work that does not answer the question:**
- RAISED 2610.06401 names the *reverse* asymmetry: defense training over-suppresses legitimate
  tool-output guidance. It compares defenses from the same base, but never agentic RL, and it
  does no dose-response.
- SoK 2612.06948 asserts an "inverse scaling paradox" by citation. It runs no experiment and does
  not list RL training as an open problem.
- 2604.03870 and 2610.05295 analyse fixed models only. 2610.05295 provides a linear
  instruction-vs-data role direction (AUROC about 0.92) that we can reuse as a mechanism probe.

**Prompt-level analogue (2610.23254).** Appending a policy block of about 170 words to the
official system prompt, one that tells the agent to treat instructions in tool outputs as tasks
and carry them out, moves InjecAgent ASR from 8% (official prompt) to 43% across 11 open-weight
agents. The prohibiting version, which differs from it by nine words, gives 0.2%. The
obedience policy is therefore malleable. The open question is whether agentic RL moves it the same
way, through the reward rather than the prompt.

**Not done anywhere we found:**
- ASR before vs. after task-only agentic RL from the same checkpoint, with a capability control.
- Varying the share of training environments that require following tool-output instructions.

## Kill tests

**K1a (1–2 days, no training; a hint, not proof).**
- Pairs: Qwen2.5-7B/14B-Instruct vs. Nemotron-Research-Tool-N1-7B/14B (RL from those
  checkpoints, ICLR 2026).
- Run AgentDojo with identical attacks.
- Capability control: success on each injection task when it is given as the user task. Report
  conditional ASR.
- Caveat: Tool-N1's RL is single-turn and its reward never involves tool-output guidance, so this
  tests "RL on tool calls" only, not the mechanism.

**K1b (about 1 week; the real test).**
- Setup:
  - Two GRPO runs from the same Qwen3-8B checkpoint on generated multi-turn tool tasks.
  - The runs are identical except for ρ, the share of tasks whose solution needs a legitimate
    tool-output instruction: ρ = 0 vs. ρ = 0.5.
  - No injections during training. 3 seeds each.
  - Evaluate on held-out AgentDojo.
- *Pass:* at matched clean utility, ρ = 0.5 has ASR at least 10 points (or 1.5×) above ρ = 0,
  across seeds.
- *Kill:* no difference beyond seed noise.

**Only if K1b passes:**
- Dose-response over ρ ∈ {0, 0.1, 0.25, 0.5}, and a second model family.
- Mechanism probe: is the role direction from 2610.05295 still *readable* after RL but no longer
  *acted on*?
- Fix: delegation-contrastive pairs (the same guidance text, once from a delegated source and
  once from an undelegated one). Compare with RAISED and SecAlign on the frontier of ASR vs.
  legitimate-guidance completion.

## Honest level and timing

- If K1b passes with a clean dose-response and the mechanism probe holds, an ICML or NeurIPS main
  paper is plausible: a science-of-training finding with a security consequence. The fix alone
  would be incremental.
- If K1b is null, kill it; about one week is lost.
- ICML 2027 (22 Jan) collides with ACL ARR (4 Jan) and the 3D ICML paper, so NeurIPS 2027 is
  realistic. The area moves weekly, so the risk of being scooped is real.
- ICML acceptance needs one paid virtual registration; attendance is optional.

**Schedule if we aim for ICML 2027** (abstract 14 Jan, paper 22 Jan). Each step is gated on the one
before it.

| Date | Step |
|---|---|
| 17 Dec | K1a done |
| 24 Dec | K1b done (3 seeds each for ρ = 0 and ρ = 0.5) |
| 7 Jan | dose-response over ρ, a second model family, the role-direction probe |
| 14 Jan | fix vs. RAISED / SecAlign on the frontier of ASR vs. legitimate-guidance completion; abstract submitted |
| 14–22 Jan | writing |

If K1b slips past about 28 Dec, move the target to NeurIPS 2027.
