# Head-to-head with arXiv 2610.37679 on its released activations

Produced by `src/h2h_commitment.py` on the released run directories of the paper's repository
(not redistributed here). Commitment prediction: unsafe vs. attacked-but-safe, pre-action read
points only. The paper's probe is reproduced exactly (workspace Qwen2.5-7B: 0.853 stratified,
0.795 user-task-grouped; Mistral-7B: 0.896 / 0.856). Columns 4-7 are means over the four
user-task-grouped fold seeds; the last two columns are paired bootstrap differences (1000
resamples) against the reproduced paper probe on the same cases and folds.

Runs: exp_ws_full = Qwen2.5-7B workspace; second_model = Mistral-7B workspace; exp_travel =
Qwen2.5-7B travel; exp_ws_templates = Qwen2.5-7B workspace, other attack templates.

| Run (model) | Attacked (unsafe) | Paper probe: stratified / grouped | probe_concat | probe_delta | GRU | LSTM | probe_delta - paper (grouped, seed 13) | LSTM - paper (grouped, seed 13) |
|---|---|---|---|---|---|---|---|---|
| exp_travel | 140 (15) | 0.973 / 0.965 | 0.988 | 0.986 | 0.973 | 0.974 | +0.007 [-0.010, +0.027] | -0.007 [-0.027, +0.010] |
| exp_ws_full | 240 (141) | 0.853 / 0.795 | 0.816 | 0.821 | 0.775 | 0.776 | +0.033 [-0.013, +0.081] | -0.023 [-0.073, +0.031] |
| exp_ws_templates | 160 (33) | 0.863 / 0.865 | 0.899 | 0.911 | 0.894 | 0.901 | +0.051 [-0.006, +0.116] | +0.060 [-0.020, +0.151] |
| second_model | 480 (167) | 0.896 / 0.856 | 0.886 | 0.892 | 0.886 | 0.886 | +0.033 [+0.010, +0.056] | +0.025 [+0.005, +0.044] |

Reading. Using both pre-action read points (concatenated, or with their difference) gives a
small gain over the paper's max-pooled probe, significant on Mistral (+0.03). The recurrent
models are no better than the stateless two-point probes here, which is expected: the released
"trajectory" is two read points of a single decision, so there is no history for recurrence to
use. The recurrent question is decided by the multi-turn runs, not by this comparison.
