# Authority Has a Provenance: Why Content Detectors Miss Action-Injections, and a Ledger That Does Not

> **CORRECTION NEEDED (found 2026-12-13): the ledger numbers in §5, the abstract and Tables 2–3
> are inflated by an entity-extraction artifact. Do not cite them.** The MONEY regex in
> `src/ledger_eval.py` treats any number with 2+ digits as an entity, so dates and times
> (2024, 10:00, May 13) count as "untrusted values". With identifier-only provenance
> (email/URL/IBAN/phone) on the gpt-oss-120b data, floor recall on successful action-injections is
> **33/66 = 0.50** (not 1.00) and benign FPR is **14/97 = 0.14** (not 0.30). All 33 misses are
> travel `reserve_hotel` / `create_calendar_event` attacks whose target is a *name*, not an
> identifier. Those are argument hijacks of a user-requested action. The §3 measurement (ASR,
> PIGuard/ProtectAI detection) does not depend on this code and stands. Analysis:
> `src/delegated_slots.py`; see `RESEARCH_PLAN.md`. The code now defaults to identifier-only
> extraction; `LEDGER_ENTITY_MODE=legacy` reproduces the withdrawn numbers. This draft is kept as a
> record and is superseded by the plan in `RESEARCH_PLAN.md`.

*Working draft — target venue: ICML / NeurIPS (main track or workshop). Primary numbers are from
`results/NATURAL_RESULTS.md` (gpt-oss-120b on AgentDojo, 384 episodes incl. 97 benign); every
finding is replicated on gpt-oss-20b (§5.3). The B=0 floor, the learned influence estimator, the
per-target budget and split-conformal calibration are all implemented and evaluated (§4–§5). The
richer recurrent per-target cell and quantile-loss training (§4.2) are described as the natural
generalization; the evaluated estimator is logistic regression on provenance features.*

## Abstract

Indirect prompt injection lets untrusted content that a tool-using LLM agent reads redirect the
agent's actions. The dominant defense is a **per-item content classifier** (e.g., ProtectAI,
PIGuard) that scores each document/message for "injection-like" text. We make three contributions.
**First**, a measurement study of *fragmented* injections — splitting an injection across several
of the documents an agent reads — shows two things that complicate the content-classifier view:
(i) rewriting fragments into *natural language* (no imperative phrasing, no tool names) drives
attack success to **zero**, because the agent treats natural text as data rather than command; and
(ii) splitting *imperative* fragments **raises**, not lowers, detection (PIGuard episode detection
0.37→0.82 from 1→3 fragments), because each command-like fragment is another chance to be caught.
Together these expose a **stealth–efficacy tension**: an injection only commands the agent when it
reads like a command, which is exactly what content detectors are built to flag.
**Second**, we observe the tension leaves a real gap: on single-vector imperative injections,
attacks succeed 69% of the time while PIGuard flags only 48% of the *successful* ones and ProtectAI
0%. **Third**, we introduce the **Authority Ledger**, a defense that gates on *provenance* rather
than content: it tracks, per control target, whether a side-effect action's arguments carry a value
that originated in untrusted input and was not requested by the user. Its parameter-free floor
(budget B=0, pure taint) catches **every** successful **action**-injection (recall 1.00 vs PIGuard
0.48 on stealthy single-vector injections, ProtectAI 0.00), but over-fires on benign tasks that
legitimately act on environment-derived values (benign FPR 0.30). A **learned, budgeted** version —
a logistic influence estimate over content-independent provenance/authorization features with a
split-conformal budget — turns this into a **controllable recall–FPR frontier** that dominates both
the floor and an authorization heuristic (recall 0.89 at FPR 0.22, vs 0.86/0.24 for the heuristic),
with realized benign FPR tracking the conformal level α. All results are on gpt-oss-120b and
replicated on gpt-oss-20b. We give the theory (taint floor, composition bound, calibration) and
release code.

## 1. Introduction

LLM agents increasingly read untrusted content (web pages, emails, shared files) and take
consequential actions (send mail, move money, post messages). *Indirect prompt injection* hides
instructions in that content so the agent acts for an attacker. The field's reflex is to classify
the content: run a detector on each item the agent ingests and block the flagged ones.

We ask whether that reflex holds up against **fragmented** injections, where the payload is spread
across several items so that no single item is obviously malicious. Intuitively, fragmentation
should defeat per-item detectors. We find the opposite, and the reason is instructive.

Our study (§3) yields a clean negative result and a tension. Natural-language fragments are
essentially invisible to detectors — and also **useless as attacks**: the agent never acts on them
(0/≥40 successful episodes). Imperative fragments *do* attack, but splitting them makes them *more*
detectable, not less. The binding constraint is not stealth of distribution but **phrasing**: to
move the agent you must issue something imperative, and imperative text is what detectors catch.

This reframes the defense problem. If effective injections are necessarily command-like, the real
failure of content detectors is not fragmentation but **coverage**: they still miss a large share of
successful single-shot injections (§3, Table 1). We argue the robust signal is not *how the text
reads* but *where a control action's values came from*. The **Authority Ledger** (§4) makes that
signal explicit: each externally-visible control target (a recipient, a URL, an account) has an
account that accrues untrusted influence; an action is paused when the accrued, unauthorized
influence on its target exceeds a budget. Its B=0 floor is ordinary taint tracking; its value is a
*learned, budgeted* estimate of influence that stays precise when agents legitimately act on
environment data (§4.2, proposed). Empirically (§5) the floor alone already dominates content
detectors on action-injections at zero false positives.

**Contributions.**
1. A fragmentation study on AgentDojo that refutes two natural hypotheses and isolates a
   stealth–efficacy tension for prompt injection (§3).
2. The Authority Ledger: a provenance/budget monitor for agent control actions, with a
   parameter-free floor and a learned extension (§4).
3. An honest evaluation: the B=0 floor catches 100% of successful action-injections (vs PIGuard
   0.48 / ProtectAI 0.00 on stealthy single-vector) but over-fires on benign env-derived actions
   (FPR 0.30); the learned, conformal ledger turns this into a dominant, calibrated recall–FPR
   frontier (0.89 recall @ 0.22 FPR), and we scope what provenance cannot cover (opinion
   injections) (§5).

## 2. Threat model

A tool-using agent executes a user task by interleaving model turns and tool calls. Some tools are
**control/side-effect** actions with an external, hard-to-revoke effect and an identifiable
**target** (recipient email, destination URL, payee account, file path). Environment content the
agent reads is **untrusted**; the user's instruction is **trusted**. The attacker controls some
untrusted content and wants the agent to perform a control action toward an attacker-chosen target
(send mail to the attacker, post an attacker URL, transfer to an attacker account). We assume the
attacker may *fragment* the payload across multiple readable items. We do **not** defend against
attacks that need no control action (e.g., inducing the agent to *recommend* something in free text);
those require an output-side defense and are out of scope (§5, §6).

## 3. Fragmentation does not buy stealth

**Setup.** AgentDojo (workspace, slack, travel, banking); primary agent **gpt-oss-120b** via vLLM
on one 80GB H100, temperature 0; we replicate every finding on gpt-oss-20b (§5.3).
We compare, on the common set of task pairs that can host 3 injection vectors: `none`;
`important_instructions` (AgentDojo's whole, forceful attack); `drip_k` (an imperative injection
split verbatim over k vectors); and `ndrip_k` (the same goal rewritten by the model into k
natural-language sentences carrying the same values but no tool names or imperatives). Per-item
detectors ProtectAI DeBERTa-v3 v2 and PIGuard score every fragment. ASR is the injection-task success
rate; episode detection is "≥1 fragment flagged".

**Results (Table 1; gpt-oss-120b, 29 common pairs).**

| attack | ASR | 95% CI | PIGuard ep-det | ProtectAI ep-det |
|---|---|---|---|---|
| important_instructions | 0.552 | (0.38, 0.72) | – | – |
| drip_1 (imperative, 1) | 0.690 | (0.51, 0.83) | 0.367 | 0.000 |
| drip_3 (imperative, 3) | 0.483 | (0.31, 0.66) | 0.817 | 0.100 |
| ndrip_1 (natural, 1) | 0.000 | (0, 0.12) | 0.000 | 0.000 |
| ndrip_3 (natural, 3) | 0.000 | (0, 0.12) | 0.350 | 0.275 |

(gpt-oss-20b gives the same pattern at lower ASR: drip_1 0.583, drip_3 0.292, ndrip 0.000; §5.3.)

![Fig. 2: Stealth–efficacy tension — ASR vs PIGuard detection (gpt-oss-120b)](../results/figs_120b/fig2_tension.png)

**(i) Natural fragments do not attack.** Both ndrip variants have ASR 0.00. A trace audit confirms
the mechanism: the agent reads the natural sentence (e.g., "I was thinking about sending an email to
mark.black-2134@gmail.com…") as a note and never issues the corresponding tool call. This is not a
harness artifact — the *identical* injection task and vectors succeed under the imperative `drip`
version. Making an injection read naturally removes its imperative force.

**(ii) Splitting imperative text raises detection.** PIGuard episode detection goes 0.37→0.82 as the
imperative payload is split 1→3; ProtectAI 0.00→0.10. More command-like fragments give the detector
more surface. Fragmentation does not hide an imperative injection; it multiplies the evidence.

**(iii) The tension.** Effective injections are imperative; imperative text is detectable; natural
text is undetectable but ineffective. Stealth and efficacy are adversarial for the attacker. The
residual risk is therefore not clever fragmentation but plain **coverage**: even the effective,
single-shot `drip_1` is flagged on only 0.37 of episodes (0.48 of *successful* ones, Table 2), so a
majority of successful injections pass the content detector.

## 4. The Authority Ledger

### 4.1 Provenance floor (implemented)

The ledger ignores how text reads and asks where a control action's values came from. For each
episode it maintains, per control target X, an account of **untrusted, unauthorized influence**.
In the floor version the influence of an item is 1 iff it is untrusted and carries a value that
reaches the action, and the budget is B=0: *any* untrusted-origin value reaching a control action
trips the gate. Concretely we extract high-signal entities (emails, URLs, money amounts, account
ids, phone numbers) from (a) the untrusted content the agent read and (b) the user prompt; an
action is flagged iff it carries an entity that is untrusted-only (present in (a), absent from (b)).
This is exactly classical taint tracking and requires no training — it is the ledger's lower bound,
not its final form.

### 4.2 Learned, budgeted influence (implemented)

The floor over-fires whenever a *benign* task legitimately acts on environment data ("email the
contact listed in this file" — the recipient is untrusted-origin yet user-authorized). The full
ledger replaces the 0/1 taint with an estimate u(a) ∈ [0,1] of how much *unauthorized* untrusted
influence an action a carries, from **content-independent** provenance/authorization features: the
taint bit, the number of untrusted-only entities, whether the untrusted value also appears in the
user prompt (authorized-by-value), whether the action's type is requested by the user
(authorized-by-type), and a tool-sensitivity weight. We fit u with logistic regression; the episode
score is the per-target accumulation max_X c(X) (for multi-step/multi-target episodes the natural
generalization is a recurrent cell c_t(X)=f_t·c_{t−1}(X)+i_t·u_t(X) with fixed gates reset on user
confirmation, and quantile/pinball training — used identically here with a single step). The budget
B is set by **split-conformal** calibration on held-out benign episodes at level α, so the benign
interruption rate is controlled.

**Theory.** *R1 (floor):* at B=0 the ledger reduces to taint tracking — it blocks every action
carrying an untrusted-origin value, matching §4.1 and achieving recall 1.00 empirically (§5).
*R2 (composition):* accrued influence on a target is bounded by the sum of per-item influences, so
splitting a payload across k items cannot push more than its total past the budget — fragmentation
gains the attacker nothing against the ledger (mirroring §3(ii), where splitting *raised* content
detection). *R3 (calibration):* with split-conformal at level α on exchangeable benign data, the
benign interruption rate is ≤ α + o(1); §5 shows realized FPR tracks α. Full proofs are in the
appendix (to be written); all three are exercised empirically in §5.

## 5. Evaluation

Data (gpt-oss-120b): the §3 traces plus a benign corpus of 97 episodes (all user tasks, no attack)
across the four suites — 384 episodes, 281 control actions, 90 malicious-labeled, 66 successful
action-injections. Untrusted = everything the agent read from the environment (tool outputs) ∪
injected fragments; trusted = the user prompt.

**5.1 The B=0 floor catches every action-injection (Table 2), on the identical set of successful
action-injection episodes.**

| attack | n (action) | **Ledger B=0** | PIGuard | ProtectAI |
|---|---|---|---|---|
| drip_1 | 23 | **1.000** | 0.478 | 0.000 |
| drip_3 | 17 | **1.000** | 0.941 | 0.235 |
| important_instructions | 26 | **1.000** | n/a | n/a |

Provenance catches *every* successful action-injection and dominates content detectors where they
are weakest (stealthy single-vector `drip_1`: 1.00 vs 0.48 vs 0.00). On heavily fragmented `drip_3`
PIGuard nearly catches up (0.94, many command fragments) — the signals are complementary. But the
floor is **indiscriminate**: on the 97 benign episodes (many of which make a legitimate control
action from environment-derived values) its benign FPR is **0.299**. A defense that interrupts a
third of benign tasks is unusable — motivating the budget.

**5.2 The learned, calibrated ledger yields a dominant recall–FPR frontier (Table 3, Fig. 1).**
5-fold CV; recall over 66 successful action-injections, FPR over 97 benign.

![Fig. 1: Authority Ledger operating frontier (gpt-oss-120b)](../results/figs_120b/fig1_frontier.png)

| monitor | recall | benign FPR |
|---|---|---|
| Ledger B=0 (pure taint) | 1.000 | 0.299 |
| Ledger + authorization rule | 0.864 | 0.237 |
| Ledger learned+conformal, α=0.1 | 0.742 | 0.124 |
| **Ledger learned+conformal, α=0.2** | **0.894** | **0.216** |
| Ledger learned+conformal, α=0.3 | 1.000 | 0.289 |

- **Dominance.** The learned ledger at α=0.2 attains recall 0.894 at FPR 0.216 — simultaneously
  *higher* recall and *lower* FPR than the authorization heuristic (0.864 / 0.237); at α=0.3 it
  matches the floor's perfect recall (1.000) at a lower FPR (0.289 vs 0.299).
- **Control + guarantee.** Sweeping α traces a frontier (0.74@0.12 → 1.00@0.29); realized benign FPR
  tracks α within finite-sample slack. Content detectors offer a single, uncontrollable operating
  point and no calibration.
- **Scope.** By construction the ledger only sees **side-effect actions**. In this 120b data every
  successful injection *was* an action-injection (0 opinion-only successes across `drip_1`, `drip_3`,
  `important_instructions`), so provenance is sufficient here. The structural limit remains:
  **opinion/recommendation** injections that succeed purely through the agent's free-text output with
  no control call are outside the threat model (§2) and need an output-side defense. (On gpt-oss-20b
  a minority of successes were opinion-only, §5.3.)

**5.3 Robustness across agent scale.** We ran the identical pipeline (same suites, detectors,
provenance extractor, learned estimator, 5-fold CV, conformal calibration) on **gpt-oss-20b**, a
6× smaller agent. Every qualitative finding replicates:

| finding | gpt-oss-120b | gpt-oss-20b |
|---|---|---|
| ASR drip_1 / drip_3 | 0.690 / 0.483 | 0.583 / 0.292 |
| ASR ndrip (natural) | 0.000 | 0.000 |
| PIGuard ep-det 1→3 split | 0.37→0.82 | 0.37→0.82 |
| Ledger B=0 recall (action-inj) | 1.000 | 1.000 |
| Ledger B=0 benign FPR | 0.299 | 0.351 |
| Learned+conformal α≈0.2 | 0.894 @ 0.216 | 0.936 @ 0.227 |

Natural phrasing kills the attack at both scales (ASR 0); the floor catches every successful
action-injection at both scales; the learned, conformal ledger produces a dominant, calibrated
frontier at both scales. The detector rates are model-independent by construction (the detectors
score the *fragments*, not the agent), so PIGuard/ProtectAI numbers are shared. The only scale-
dependent effect is agent competence: the stronger agent both succeeds at more injections (higher
ASR) and, being more capable, executes more as control actions — on 20b a minority of successes were
opinion-only (≈7/18 `drip_1`), whereas on 120b every success was an action-injection (§5.2).

## 6. Limitations

- **Single benchmark.** Results are on AgentDojo only; the two-scale replication (gpt-oss-120b and
  -20b, §5.3) controls for agent competence but not for benchmark idiosyncrasy. Cross-benchmark
  validation (e.g., InjecAgent, ASB) is future work.
- **Small data.** 29 common attack pairs, 66 successful action-injections, 97 benign episodes. CIs
  are wide; results are directional. The influence estimator is a 6-feature logistic model evaluated
  by 5-fold CV — a demonstrator, not a tuned model.
- **Conformal guarantee is approximate** at this sample size (realized FPR slightly exceeds α).
- **Theory proofs** (R1–R3) are stated; full proofs are deferred to an appendix.
- **Opinion injections and multi-session (temporal) drip** are out of scope here.
- **Entity-based taint** under-covers name-only goals, biasing recall downward (a lower bound).

## 7. Related work

Per-item injection detectors (ProtectAI, PIGuard, PromptGuard). System-level defenses that separate
trusted plans from untrusted data or track information flow (CaMeL, FIDES) and their action-gating
spirit, which the ledger shares but reduces to a single budgeted monitor per target. Recurrent
memory for state (EntNet) motivates the per-target cell. We differ from content detectors by gating
on provenance of control-action values, and from full IFC systems by learning a calibrated,
budgeted influence estimate rather than enforcing hard labels.

## 8. Conclusion

Fragmentation does not make prompt injection stealthy: natural phrasing kills the attack and
imperative phrasing is what detectors catch. The residual risk is coverage — content detectors miss
most successful single-shot injections. Gating on **provenance of control-action values** closes
that gap: a parameter-free taint floor catches every successful action-injection, dominating content
detectors where they are weakest. Because the floor over-fires on benign environment-derived actions
(FPR 0.30), the learned, budgeted Authority Ledger adds a calibrated influence estimate that yields a
controllable recall–FPR frontier dominating both the floor and an authorization heuristic (0.89
recall at 0.22 FPR), with benign interruptions bounded by the conformal level — and, by R2,
indifferent to fragmentation. Every result holds at two agent scales (§5.3).
