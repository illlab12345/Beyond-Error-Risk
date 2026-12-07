| Split | Independent units | Unique decisions | Run observations | Max repeats | Error rate | Critical rate | Recoverable given error | Irrecoverable given error | Mean recovery length | Multi-verifier rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Controlled core (all) | 36 task families | 5760 | 5760 | 1 | 0.662 | 0.175 | 0.676 | 0.324 | 1.00 | 0.500 |
| Family-held-out test union | 23 task families | 3680 | 4800 | 3 | 0.688 | 0.152 | 0.724 | 0.276 | 1.00 | 0.522 |
| Long-horizon (B=4) | 100 recovery graphs | 1000 | 1000 | 1 | 0.800 | 0.000 | 0.750 | 0.250 | 2.40 | 1.000 |
| Replayable LLM actions | 7 task families | 300 | 300 | 1 | 0.620 | 0.243 | 0.575 | 0.425 | 1.00 | 0.520 |

- Error and critical rates use all decisions as the denominator; recoverable and irrecoverable rates condition on erroneous decisions. Mean recovery length conditions on recoverable errors, and multi-verifier rate uses all decisions.
- Run observations include repeated seed-level held-out evaluations. Inference uses run-family clusters; unique-decision and hierarchical bootstraps are reported separately.
- The long-horizon row contains constructed recovery graphs for a balanced stress test, not 100 independent natural task families.
