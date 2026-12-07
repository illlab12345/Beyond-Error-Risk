| Setting | Direct-IF MLP UIF | R2 / target UIF | Delta UIF | Task Success | Defer Rate | Reads / decision | Delta Reads | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: Full R2-CTRL | -- | 0.077 | 0.000 | 0.324 | 0.146 | 0.176 | 0.000 | true recoverability labels |
| A: Risk-only | -- | 0.084 | 0.007 | 0.335 | 0.162 | 0.547 | 0.371 | same features, verifier strategy, grid, and dev constraints |
| A: Shuffled recoverability (50x) | -- | 0.074 [0.071, 0.076] | -0.003 | 0.320 [0.316, 0.324] | 0.138 [0.131, 0.142] | 0.436 [0.396, 0.460] | 0.259 | 50 schema-stratified permutations; 129/250 dev-feasible |
| B: Family-held-out | 0.071 | 0.077 | 0.005 | 0.324 | 0.146 | 0.176 | -0.005 | matched-safety selection |
| B: Goal-disjoint | 0.152 | 0.152 | 0.000 | 0.377 | 0.056 | 0.107 | -0.049 | strict held-out split |
| B: Tool-disjoint | 0.169 | 0.149 | -0.019 | 0.297 | 0.147 | 0.206 | -0.068 | strict held-out split |
| B: Domain-disjoint | 0.185 | 0.185 | 0.000 | 0.283 | 0.083 | 0.253 | -0.196 | strict held-out split |
| B: Replayable LLM zero-shot | 0.167 | 0.146 | -0.021 | 0.312 | 0.146 | 0.154 | -0.008 | strict family exclusion; descriptive only |
| B: Replayable LLM calibrated | 0.167 | 0.158 | -0.008 | 0.312 | 0.121 | 0.121 | -0.042 | 2 calibration families; 5 held-out test families |

- Shuffled-label brackets are the 2.5th and 97.5th percentiles across 50 schema-stratified permutations.
- Replayable LLM rows contain 240 decisions from five held-out families after excluding all seven LLM families from controller training; the calibrated row uses 60 decisions from two disjoint calibration families. These rows are descriptive because family-level intervals are wide.
- On the held-out LLM test, calibrated IF AUPRC is 0.717 for R2-CTRL versus 0.999 for Direct-IF MLP; selected-policy point estimates must not be described as ranking generalization.
