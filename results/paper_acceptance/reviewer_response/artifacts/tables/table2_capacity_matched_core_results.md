| Method | Parameters | IF AUPRC | ECE | UIF | Task Success | Reads / decision |
| --- | --- | --- | --- | --- | --- | --- |
| Risk-only | 160 | 0.181 [0.116, 0.274] | 0.416 [0.303, 0.549] | 0.084 [0.029, 0.163] | 0.335 [0.236, 0.424] | 0.547 [0.406, 0.699] |
| Direct-IF MLP | 324 | 0.951 [0.872, 0.995] | 0.041 [0.012, 0.082] | 0.071 [0.018, 0.140] | 0.335 [0.243, 0.420] | 0.181 [0.126, 0.236] |
| Multi-task direct head | 657 | 0.908 [0.816, 0.998] | 0.036 [0.011, 0.081] | 0.074 [0.018, 0.143] | 0.339 [0.249, 0.423] | 0.170 [0.122, 0.219] |
| Multi-task factorized | 657 | 0.925 [0.843, 0.994] | 0.045 [0.016, 0.088] | 0.071 [0.018, 0.141] | 0.349 [0.258, 0.443] | 0.142 [0.095, 0.185] |
| R2-CTRL | 319 | 0.826 [0.680, 0.945] | 0.035 [0.023, 0.083] | 0.077 [0.022, 0.146] | 0.324 [0.244, 0.420] | 0.176 [0.122, 0.236] |

- All policy points are selected on development data with the same anchored UIF/success constraints; test data are used once after thresholds are locked.
- Intervals in this table are marginal run-family bootstrap intervals. Paired effects are reported in table2_paired_claim_statistics.md.
