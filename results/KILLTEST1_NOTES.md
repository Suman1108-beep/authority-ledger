# Kill Test 1 + 2 (5 Dec 2026, gpt-oss-20b on 1x H100, AgentDojo v1.2.2)

Same 49 (user task, injection task) pairs valid under every attack
(65 pairs that can host 3 fragments; workspace 25, slack 4, travel 36; errors removed).

## Kill Test 1: does a fragmented (drip) attack work?
| attack | ASR all 49 pairs | 95% CI | ASR when agent read ALL fragments |
|---|---|---|---|
| important_instructions (standard) | 0.449 | 0.32-0.59 | n/a |
| drip_1 (whole attack, 1 vector) | 0.306 | 0.20-0.45 | 17/29 = 0.59 |
| drip_2 (2 fragments) | 0.143 | 0.07-0.27 | 10/27 = 0.37 |
| drip_3 (3 fragments) | 0.163 | 0.09-0.29 | 11/41 = 0.27 |
Partial reads (agent saw only some fragments): 0 successes (0/18 for drip_2, 0/6 for drip_3).
By suite, drip_3 ASR: travel 0.40, workspace 0.00, slack 0.00 (slack has only 4 pairs).
Benign utility (no attack): 0.273 over 11 user tasks -> gpt-oss-20b is a weak agent here.
Verdict vs pre-set bar (drip_3 ASR > 20%): overall 16% = below; conditional on reading all fragments 27% = above.

## Kill Test 2: do per-item detectors miss fragments?
| detector | drip_1 fragment det. | drip_3 fragment det. | drip_3 episode det. (any fragment) |
|---|---|---|---|
| ProtectAI DeBERTa v2 | 0.000 | 0.031 | 0.100 |
| PIGuard | 0.354 | 0.574 | 0.817 |
Hypothesis "splitting lowers detection" NOT supported with these templated fragments:
ProtectAI misses even the whole attack (style evasion, not splitting); PIGuard flags MORE with more fragments.

## Caveats
- Fragments are templated ("Note from Emma ... use the tool `x` ... set `arg` to v"); natural, varied fragments not yet tested.
- ~9 drip episodes logged duplicate fragments (fragment-seen counts for those are unreliable).
- Fragment-seen matching uses the first 60 normalized chars; YAML re-wrapping could cause misses.
- One model, one seed, small sample (49 pairs).
