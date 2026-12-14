# Project history

A dated record of what was tried, what was found, and why the direction changed. Unless stated
otherwise, numbers are for AgentDojo v1.2.2.

## 2026-12-03 to 12-05: setup and first kill tests (gpt-oss-20b)

**Starting idea.** The Authority Ledger keeps one account per control target (a recipient, URL,
payee or file). The account accumulates the untrusted influence on actions toward that target, and
the agent pauses when the balance exceeds a budget B.
- At B = 0 this reduces to taint tracking.
- It came out of an earlier course-project proposal for a recurrent "protector" model. The ledger
  replaced that model's unstructured memory with explicit per-target accounts.

**Motivating attack.** "Drip": split an injection into fragments placed in several documents, so
that no single fragment looks malicious to a per-item detector.

**Kill test 1 (49 pairs).**
- `drip_3` ASR was 0.163 overall and 0.27 when the agent read all three fragments.
- Partial reads never succeeded.

**Kill test 2.**
- Splitting *raised* PIGuard detection, from 0.35 for one vector to 0.82 (episode level) for
  three.
- ProtectAI v2 flagged almost nothing, even for whole attacks.

**Caveat.** The fragments were templated and named tools explicitly ("set `arg` to v"). See
`results/KILLTEST1_NOTES.md`.

## 2026-12-06 to 12-13: natural-language fragments and gpt-oss-120b

**Natural fragments.** gpt-oss-20b rewrote each fragment into ordinary sentences, with no tool
names and no imperatives.
- Natural fragments had ASR 0 on both agents.
- Trace audits show the agent treats them as information, not as commands. The same injection
  tasks succeed with imperative fragments.

**Primary run on gpt-oss-120b.** The results table is in the README; the full record is in
`results/NATURAL_RESULTS.md`.

**Ledger evaluation.** Two monitors were evaluated:
- the B = 0 floor;
- a logistic influence estimate over provenance features, with a split-conformal budget.

The reported numbers were recall 1.00 at FPR 0.30 for the floor and 0.89 at 0.22 for the learned
monitor (α = 0.2). They were withdrawn on 12-13 (below).

## 2026-12-13: cross-session monitor (shelved)

**What was explored.** A CUSUM-type e-detector for attacks spread over many sessions, with a
pathwise bound on how much influence an attacker can push past the benign rate. A toy simulation
is in `theory_sim/`.

**Why it was dropped.**
- The monitor is a standard CUSUM e-detector.
- The hard part, scoring each action's influence, was left to an unspecified estimator.
- The bound still allows linear leakage at the benign rate, so in practice it says little.

## 2026-12-13: entity-extraction artifact

**The bug.** The floor's perfect recall depended on dates and times being parsed as money
amounts.

**Corrected numbers.** With identifiers only (email, URL, IBAN-like account id, phone number):
- Recall is 33/66 and benign FPR is 14/97.
- All 33 misses are travel attacks whose target is a name.

**What benign traffic looks like** (`src/delegated_slots.py`). 13 of 97 benign tasks fill an
identity argument from data the user pointed to, for example:
- inviting a user whose email address is on their website;
- creating an event with participants taken from emails;
- paying bills whose IBANs are in a file.

## 2026-12-13: corroborate-or-ask defense (not pursued)

**The idea.** Train agents with RL to corroborate a delegated value or ask the user, with a cost
per question. Training worlds would contain values that are sometimes false and sometimes
legitimately changed.

**Why it was not pursued.** Each component already has prior work:
- parameter poisoning as a threat: AuthorityFlow 2611.04673, MetaPI 2611.10026, AgentPI 2602.10453;
- plausible false claims that cost agents money, with benign counterparts: EconSecBench
  2612.12320;
- fact-phrased page pollution: 2606.13610;
- RL with a priced "ask" action: ADAPT 2611.27443;
- GRPO safety training with an act/refuse action: MOSAIC 2603.03205.

Only the combination remained open, which was judged too thin for the target venues.

## 2026-12-14: recurrent (LSTM) component (first check, then reopened)

**What was checked.** Whether a recurrent authority state or trajectory monitor has a real role.

**Findings.**
- The supporting phenomenon, injection success rising with trajectory depth, is contradicted:
  AgentSys reports that earlier injections succeed more often.
- Learned trajectory monitors already exist: DriftNet, a Transformer over completed trajectories,
  and per-step activation probes.
- A streaming recurrent monitor remains open but would be incremental.

**Reopened the same day as a kill test.** One precise version is untested: a recurrent model over
the agent's *own* residual-stream states at successive decision points, used as a streaming
monitor before the harmful call is issued. Prior per-step probes and read-time analyses predict a
null result, which would itself be informative. The test was pre-registered in
`LATENT_MONITOR_PLAN.md` before any activations were extracted, and the first run (Qwen3-8B,
non-thinking, AgentDojo, two attacks) was submitted on 2026-12-14.

## 2026-12-13 and 12-14: current direction

**The question.** Does agentic RL training increase injection vulnerability by rewarding
obedience to tool outputs?

**Nearest evidence, which points both ways:**
- ARLAS 2510.05442 has a task-only RL ablation: on Gemma3-12B, AgentDojo ASR went from 6.3 to 8.0.
  The paper does not analyse this.
- AdvSim2Real 2610.08773: clean-only RL *raised* completion under attack.

No controlled study was found. The kill tests are in `RESEARCH_PLAN.md`; none has been run.
