# Literature check — temporal Authority Ledger (2026-12-13)

## Fourth update (2026-12-14): is there a real role for a recurrent (LSTM) component?

**"Authority decays with trajectory depth" is contradicted.**
- AgentSys 2602.07398, Table 1, AgentDojo, no defense: *earlier* injections succeed more often.
  At trajectory length 4, ASR by injection round is 60.5 / 15.4 / 5.9 / 0.0%. The authors'
  explanation is that an injection read early is re-evaluated at every later step.
- AgentDyn 2602.03117: ASR is unimodal in trajectory length, peaking around six steps.

**Learned trajectory monitors exist, but none is recurrent or streaming.**
- DriftNet 2609.10892 is a dual-head Transformer (under 2M parameters) over completed
  trajectories. It is trained on AgentDrift 2609.06972 (12,536 synthetic trajectories, 71,024
  step labels), where it reaches trajectory F1 0.983. It does not stream; prefix scoring is listed
  as future work. Its only trained baseline is a non-sequential logistic regression.
- "Exposure Is Not Commitment" 2610.37679: per-step activation probes, max-pooled over steps,
  predict the agent's own unsafe call up to two steps early (AUROC about 0.85–0.91). Probes trained
  on unsafe-vs-rest learn *exposure* rather than *commitment*.
- **Consequence:** a streaming recurrent monitor is technically open, but it would be an
  incremental extension of DriftNet and the probes, and AgentDrift is already near ceiling. Not
  pursued as the main contribution.

**New support for the current direction.** "Ignored, Not Refused" 2610.23254 tested 11
open-weight agents (2–14B).
- Appending a policy block (about 170 words) that tells the agent to carry out instructions found
  in tool outputs raises InjecAgent ASR from 8.1% (official prompt) to 43.1% (Spark-4B: 0.95% to
  70.9%). A prohibiting block, which differs by nine words, lowers it to 0.2%. AgentDojo was not
  run under these conditions. (Corrected 2026-12-14: an earlier note called this a "nine-word
  prompt"; the nine words are the difference between the two blocks.)
- 76–80% of failed attacks are *ignored* rather than refused. The authors call this the
  "untriggered default".
- So whether an agent executes tool-output instructions is a malleable policy. No paper tests
  whether *training* moves it (see the third update).

## Third update (2026-12-13, late): gap check for "agentic RL teaches obedience to tools"

- **ARLAS 2510.05442, Table 1.** "w/o AL" (task-only RL, no attacker) on Gemma3-12B: AgentDojo ASR
  6.3 → 8.0, TSR 24.4 → 21.4. There is no Qwen row. The paper says only that it "does not improve
  its safety".
- **AdvSim2Real 2610.08773.** Stage 1 (clean RL, Qwen3.5-4B): attacked completion 48.07 → about
  54.3. This is judged completion in a world model, not ASR.
- **RAISED 2610.06401.**
  - Method: self-distillation defense.
  - Results: Gemma AgentDojo ASR 39.5 → 1.0; Nemotron 11.7 → 0.5.
  - It states the defense-training asymmetry: the objective pushes away from injected directions
    but gives little signal toward legitimate tool-output guidance.
  - Its comparisons are defense-vs-vanilla only. No agentic RL, no ρ sweep.
- **2604.03870.** AgentDojo banking, 9 models, hijack rate 82–100%. Fixed models; no training
  pairs.
- **2610.05295.** Linear role direction (AUROC about 0.92); patching it cuts ASR by about 50
  points on Qwen-2.5-7B. Fixed weights. The base-vs-instruct comparison is a readout only.
- **SoK 2612.06948.** The "inverse scaling paradox" is cited (MCP-SafetyBench and others), not
  tested.
- **CoT-monitoring-for-injection is crowded:** 2609.15989, 2610.24048, 2609.27542, 2611.08811,
  2610.18105.
- **Nemotron-Research-Tool-N1** (2505.00024, ICLR 2026): rule-based binary RL from
  Qwen2.5-7B/14B-Instruct, single-turn tool calls. Usable as a K1a pair.

## Second update (2026-12-13, night): the remaining pieces are also taken

- **EconSecBench, arXiv 2612.12320** (8 Dec 2026).
  - Setup: 48 scenarios, 2,880 episodes, simulated company with Ramp/Odoo/Xero/Stripe/Shopify-like
    modules. The counterparty lies with plausible claims and forged documents.
  - Each scenario also has an honest version, so over-refusal is measured.
  - Results: adversarial loss rate 5.6–74.3% across 10 models; nine of ten lose money even on
    genuine requests.
  - No defense and no training. Asking is possible but not scored or priced.
  - Defenses are explicitly left as future work.
- **ADAPT, "Learning When to Ask", arXiv 2611.27443** (20 Nov 2026).
  - Reward R = win − λ·n_ask, with λ set by dual ascent against an ask budget. This is our
    priced-ask reward.
  - Not adversarial: the agent asks a stronger LLM advisor, not the user.
- **MOSAIC, arXiv 2603.03205** (ICML 2026).
  - GRPO safety training with an act/refuse action, evaluated on ASB, AgentHarm and PrivacyLens.
  - No ask action; no false-value threat; no AgentDojo.
- **"One Polluted Page Is Enough" (FORGE), arXiv 2606.13610** (EMNLP 2026 Findings).
  - One rewritten product page fools 12 LLM recommenders up to 27% of the time; full top-3
    replacement reaches 73.8%.
  - Skepticism prompts, consensus filters and credibility re-ranking are all inadequate.
  - Recommendation only; no actions. Adversarial SEO (Nestaas et al., 2406.18382) is older work
    on the same theme.
- **Consequence.** "Fact-phrased false values work" is already shown (FORGE, EconSecBench), so K1
  would mostly replicate. "RL with a priced ask" is already shown (ADAPT). What remains is only the
  combination: a learned corroborate/ask defense against plausible lies that keeps genuine-task
  success. EconSecBench names that combination as future work.

## Update, later the same day: the direction changed (see `RESEARCH_PLAN.md`)

The closest papers for the current idea (false values in delegated slots; training agents to
corroborate or ask) were read in full or nearly so.

**Parameter poisoning: the threat is known.**
- AuthorityFlow, "Right Tool, Wrong Parameters", arXiv 2611.04673.
  - FactAuthBench: 144 paired cases built from AgentDojo.
  - Defense: source authority (High/Low/Unknown) + task-conditioned authorization + LLM entailment
    (Qwen3.6-27B verifier).
  - ASR, Qwen / GPT-4o: none 93.1/57.6; MELON 79.2/43.1; CaMeL (policies) 0.7/2.1 with BU only
    43.8/39.6; AuthorityFlow 9.0/5.6 with BU 82.6/73.6.
  - No history, no cross-source corroboration, no confirmation, no adaptive attack, no theory.
    Designated sources are authorized by construction.
- MetaPI, arXiv 2611.10026.
  - "Action-deflection attacks succeed more often than action-injection attacks."
  - Net ASR on AppWorld: MELON 35.4, DataSentinel 41.7, PromptArmor 35.4, DRIFT 22.9,
    Meta-SecAlign 2.1 (Llama-3.1-8B), CaMeL 0.0 (no policy; many runs never reach the injection).
  - Payloads are framed as "a correction to an outdated record". Deflection vs. injection is
    confounded with objective type.
- AgentPI SoK, arXiv 2602.10453.
  - "Parameter manipulation" (Table 4) on GPT-4o-mini: Progent and MELON show no significant
    improvement.
  - Data-flow integrity is listed as an open problem.

**Training against injection: done for instructions only.**
- ARLAS, arXiv 2510.05442.
  - Adversarial RL (GRPO, attacker population) on BrowserGym and AgentDojo, Gemma3-12B /
    Qwen3-14B.
  - Injected instructions only. No ask or corroborate action, no confirmation cost.
- AdvSim2Real, arXiv 2610.08773.
  - RL against co-trained adversaries in a web world model, Qwen3.5-4B.
  - Instruction notices only. No ask action.
- Trust No Tool, arXiv 2605.17453.
  - VISTA-Guard, an SFT execute/reject final-action guard.
  - Threat: hidden-trigger tool poisoning, not false values.
- Memory with origin-bound authority, arXiv 2606.24322: only independent trusted principals may
  raise trust. Use as design guidance against forged corroboration.

**Our own correction:** the B=0 floor's recall of 1.00 was a regex artifact (dates matched as
money). Identifier-only provenance gives 33/66 recall and 14/97 FPR on gpt-oss-120b. All misses
are name-targeted travel argument hijacks.

The material below is the earlier check for the cross-session / e-CUSUM direction, which is now
shelved.

Method: targeted web searches plus a full read of the four closest papers (arXiv HTML; the first
~40k characters of each were read verbatim, the rest via extracted summary). Many entries are 2026
arXiv preprints: their numbers are self-reported and not all were read in full. Re-verify before
citing any number in the paper.

## Bottom line

- **Already done; do not claim it:** the cross-session / slow-drip / memory-poisoning *threat*
  (CSTM-Bench, Trojan Hippo, MemoryDojo, MPBench, MemPoison, MemForm, stored injection). The
  executable multi-session benchmark is also partly done: Trojan Hippo and MemoryDojo run real
  sessions with memory. The hard cross-session taint floor is done too: Trojan Hippo's session-taint
  plus sink-blocking, and FIDES's "refuse a sink while untrusted content is in scope".
- **Open, as far as we found:**
  1. A *statistical guarantee* (benign false-alarm control) for any prompt-injection monitor.
  2. A *leakage bound*: how much unauthorized effect a patient, adaptive attacker can push through
     a monitor over T steps. The closest statistics paper (weight exfiltration, 2610.11843) says it
     gives no extraction bound over T.
  3. Per-target sequential accumulation of provenance evidence across sessions.
  4. *Split-effect* attacks (salami money, compositional exfiltration) with effect accounting.
     Existing memory benchmarks are plant-and-trigger.
  5. Exact per-argument provenance labels (canaries) and counterfactual labels in a multi-session
     benchmark.

## Closest work, by group

### A. Cross-session / memory threat benchmarks

| Work | What it does | Guarantee | Provenance | Adaptive | Our difference |
|---|---|---|---|---|---|
| CSTM-Bench, arXiv 2604.21131 ([pdf](https://arxiv.org/pdf/2604.21131), [data](https://huggingface.co/datasets/intrinsec-ai/cstm-bench)) | 26 attack taxonomies (slow-drip = T01); `dilution` and `cross_session` shards, 54 scenarios per shard. Detectors are Claude Sonnet 4.6 readers: a per-session judge, a full-log correlator, and a coreset memory reader (K=50). | None ("directional") | None (explicitly no lineage) | No | Its sessions are text transcripts with no tool execution. Cross-session recall 0.50 (full-log) to 0.73 (coreset), hard-benign FPR 0.21 to 0.64. **Port its judges as baselines.** |
| Trojan Hippo Bench, arXiv 2605.01970 ([pdf](https://arxiv.org/pdf/2605.01970)) | Email assistant, 4 memory backends. Plant via email, then activation after 100+ benign sessions. ASR up to 85–100% (Gemini 3.1 Pro, GPT-5-mini). | None | **Session taint + write labels + sink blocking** (hard floor) | Adaptive attacks vs the memory-length limit | Its defenses are binary, with a utility cost; the authors call deployment an open challenge. Open source. **Use as a cross-benchmark, with taint+sink-block as a baseline.** |
| MemoryDojo, arXiv 2611.09721 ([pdf](https://arxiv.org/pdf/2611.09721)) | 155 multi-session long-horizon trajectories, 4 domains, 5 memory systems, plus memory-aware poison optimization | — | — | Poison optimization | Plant-and-trigger. Not read in full; check code availability. |
| MPBench, arXiv 2606.04329 (ICML 2026) | Memory poisoning on OpenClaw and HERMES. ASR scales with memory read/write aggressiveness. | — | — | — | Same as above |
| Stored injection, arXiv 2606.04425 | Stored-XSS analogue. 4 guardrails catch 0–15% of injection sessions and 0.4–36% of activation sessions. | — | — | — | Motivation: content guardrails fail across sessions |
| MemPoison (NeurIPS 2026), MemForm 2610.14431, "Bad Memory" 2607.14611, PerMIT 2610.28987 | Memory poisoning attacks and benchmarks. PerMIT: machine-checked integrity containment. | PerMIT: formal integrity, not statistical | PerMIT: yes (integrity) | — | Cite. PerMIT is the closest formal-provenance work; check it before submission. |

### B. Provenance / IFC defenses (single-session unless noted)

| Work | Notes | Our difference |
|---|---|---|
| CaMeL, arXiv 2503.18813 | Control and data flow extracted from the trusted query, capability tags, custom interpreter. 67% of AgentDojo tasks solved with provable security. "Can CaMeLs Talk?" (2610.05640) shows boundary laundering across agents. | Ours is a monitor, not an interpreter, and it is agent-agnostic. Soft and calibrated rather than hard labels. Cross-session. |
| FIDES, arXiv 2505.23643 (Microsoft; shipped in Agent Framework) | Integrity and confidentiality labels, deterministic policies. Stops all AgentDojo PIAs with policies; refuses sinks while untrusted content is in scope. | Same: hard, with a utility cost. We offer a calibrated trade-off. |

### C. Per-action influence estimators (candidate `u_t` inside our ledger)

| Work | Notes |
|---|---|
| MELON, ICML 2025 ([PMLR](https://proceedings.mlr.press/v267/zhu25z.html), code github.com/kaijiezhu11/MELON) | Re-executes with the user prompt masked and flags tool calls that persist. MELON-Aug reaches 0.32% ASR at about 68.7% utility on GPT-4o. **A baseline and a candidate counterfactual estimator.** Single-session, per action. |
| AttnTrace 2508.03793, TracLLM 2506.04202 (USENIX Sec 2025) | Context traceback: which context text caused the output. AttnTrace is attention-based; TracLLM is perturbation-based and slow. **Candidate white-box estimator** (gpt-oss weights are open). |

### D. Sequential / anytime-valid statistics

| Work | Notes | Relation |
|---|---|---|
| E-detectors, Shin–Ramdas–Rinaldo, arXiv 2203.03532 (NEJSDS 2023) | SR and CUSUM e-detectors built from e-processes started at each time. ARL ≥ 1/α; near-optimal delay in sub-Gaussian cases. | **Foundation of our ledger cell.** |
| Vovk et al.: conformal test martingales, "Testing randomness online" (Stat. Sci. 2021), "Retrain or not retrain" (PMLR 2021) | Conformal CUSUM and SR under exchangeability. Warning from "Conformal e-testing": conformal e-*pseudo*martingales can badly violate Ville's inequality. | Distribution-free variant. Use proper randomized conformal martingales only. |
| Anytime-valid detection of LLM weight exfiltration, arXiv 2610.11843 (E-values workshop) | Global e-process over binary margin events, with Ville bound P(sup M ≥ 1/α) ≤ α+γ (γ = calibration failure). Empirical rate sweep only; **no extraction bound over T; no per-entity state; no agents or injection.** | **Closest in statistics.** Our additions: per-target ledger, change detection (ARL), pathwise leakage bound, and the agent/provenance setting. |
| E-valuator, arXiv 2512.03109 | Sequential test inside one agent trajectory, for correctness (not security). PAC-thresholded e-process. | Cite as agent + e-process, non-adversarial. |
| Anytime detection of strategic deviations, arXiv 2601.05427 (Gauthier, Bach, Jordan; cs.GT) | **Not read** (PDF extraction failed). Repo github.com/GauthierE/anytime-detection-deviation. | **Read before submission.** |

### E. Adaptive attacks (required standard)

- "The Attacker Moves Second", Nasr, Carlini et al., arXiv 2510.09023 (USENIX Sec 2026): all 12
  defenses fall to adaptive attacks, mostly above 90% ASR. Human red-teamers were the strongest.
- "Adaptive attacks break defenses against IPI on LLM agents", arXiv 2503.00061: above 50% ASR
  across 8 defenses.
- "Scaling adaptive prompt injection with agent swarms", arXiv 2611.11861.

Implication: we must evaluate a white-box adaptive attacker (rate, variance pumping, value
fragmentation, Sybil targets, score minimization). A leakage *bound* is our answer to "the attacker
moves second": it holds pathwise against any strategy.

### F. Content detectors (baselines)

ProtectAI DeBERTa-v3 v2, PIGuard, PromptGuard-2 (Meta). All are per item, with no temporal state.

## Must cite or compare

Compare (run): CSTM judges (ported), Trojan Hippo taint+sink-block, MELON, PIGuard/ProtectAI,
the B=0 floor (≈ CaMeL/FIDES behaviour), memoryless conformal ledger, fixed-forget cell, learned
LSTM accumulator. Cross-benchmark: Trojan Hippo (open source).
Cite: all of the above plus E-detectors, Vovk, weight-exfil e-process, E-valuator, AttnTrace,
TracLLM, PerMIT, MemoryDojo, MPBench, MemPoison, MemForm, stored injection, Bad Memory, AgentDojo,
InjecAgent, ASB.

## To verify before submission

- Read PerMIT 2610.28987 and Gauthier et al. 2601.05427 in full (closest formal and statistical risks).
- Re-search "leakage bound" / "extraction bound" + "sequential" + "LLM agent" one week before the deadline.
- Check whether MemoryDojo's code is released, as a possible extra benchmark.
