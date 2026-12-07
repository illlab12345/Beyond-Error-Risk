| Comparison | Delta AUPRC | Delta ECE | Delta UIF | Delta Success | Delta Defer | Delta Reads / decision | Delta Utility | Inference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R2 vs Risk-only | -- | -- | -0.007 [-0.015, -0.000] | -0.011 [-0.021, -0.002] | -0.016 [-0.049, +0.012] | -0.371 [-0.514, -0.231] | -- | paired run-family bootstrap |
| R2 vs Direct-IF MLP | -0.125 [-0.228, -0.042] | -0.006 [-0.025, +0.028] | +0.005 [-0.001, +0.014] | -0.011 [-0.032, +0.007] | +0.017 [-0.005, +0.040] | -0.005 [-0.053, +0.032] | -- | paired run-family bootstrap |
| R2 vs Multi-task direct head | -0.082 [-0.165, -0.026] | -0.001 [-0.014, +0.029] | +0.003 [-0.005, +0.012] | -0.015 [-0.036, +0.004] | +0.021 [-0.003, +0.045] | +0.006 [-0.042, +0.044] | -- | paired run-family bootstrap |
| R2 vs Multi-task factorized | -- | -- | +0.005 [-0.001, +0.014] | -0.025 [-0.046, -0.008] | +0.030 [+0.008, +0.052] | +0.034 [-0.012, +0.083] | -- | paired run-family bootstrap |
| Multi-task factorized vs Multi-task direct head | +0.018 [-0.005, +0.053] | +0.010 [-0.001, +0.023] | -0.002 [-0.006, +0.000] | +0.010 [+0.000, +0.026] | -0.009 [-0.026, +0.003] | -0.028 [-0.051, -0.007] | -- | paired run-family bootstrap |
| R2 true vs shuffled (fallback-inclusive) | +0.057 (true vs permutation distribution) | -- | +0.003 [+0.002, +0.004] | +0.004 [+0.003, +0.006] | +0.008 [+0.005, +0.011] | -0.259 [-0.276, -0.243] | +0.002 [-0.014, +0.016] | nested permutation and run-family bootstrap |
| R2 true vs shuffled (dev-feasible runs only) | -- | -- | +0.005 [+0.003, +0.007] | +0.003 [+0.001, +0.005] | +0.006 [+0.001, +0.011] | -0.268 [-0.298, -0.238] | -0.023 [-0.051, +0.005] | 129/250 feasible shuffled seed-permutation runs |
| Development-constraint feasibility | -- | -- | -- | -- | -- | -- | -- | true 5/5 (1.000) vs shuffled 129/250 (0.516, 95% CI [0.448, 0.584]) |

- Every delta is target minus baseline. Lower is better for UIF, ECE, defer, and reads; higher is better for AUPRC, success, and utility.
- The fallback-inclusive true-vs-shuffled UIF increase remains within +0.005. Among only dev-feasible shuffled runs, the paired test CI exceeds that margin; the scalar utility interval also crosses zero. Neither is claimed as a significant utility gain.
