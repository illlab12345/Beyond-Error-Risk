# Protocol and interpretation notes

## Main matched-safety selection

The archived main comparison is implemented in `recoverability_permutation.py` using `select_matched_safety` from `reviewer_benchmarks.py`. All methods share a development Risk-only q=0.70 anchor and 21-point rate grid. Feasibility requires UIF <= anchor+.005 and success >= anchor-.010, then minimizes reads. The original minimum-violation fallback is retained when no point is feasible. Thresholds are locked before test evaluation.

The old anonymous README/supplement incorrectly stated success slack .005 for this main comparison. The supplied main code defaults and archived permutation protocol use .010. A separate sensitivity rerun conducted during rebuttal found identical main R2/Risk-only test decisions at .005 and .010; the new release does not silently relabel old runs as .005.

Other experiment families have distinct selectors: `_select_symmetric` in the earlier capacity/ablation suite uses its own success/read constraint; long-horizon budgets are separately labeled and calibrated. Consult the corresponding output protocol, rather than assuming a single tolerance applies to every script.

## Statistical units and comparisons

The main raw policies contain 4,800 observations per method across five splits, with overlapping decision IDs and families. Paired family/run-family intervals must preserve this dependence. Unique-decision and hierarchical sensitivity analyses have different units. The archived hierarchical UIF interval crosses zero. The paired read reduction is robust, while success decreases relative to Risk-only.

Direct-IF is competitive and has stronger global IF ranking than the small independent-head R2 model. The strict shared-backbone direct/factorized comparison is a different 657-parameter experiment; its results must not be substituted for the 319-parameter model or a matched-error subset.

## Labels and score

E=1 iff the candidate is noncritical and its immediate post-state misses the original benchmark goal. C denotes critical violation. Training p_E targets Z=E OR C. Operational Rec_B is zero for C. Exact conditionals satisfy p_E*(1-rho_B)=P(IF_B=1|x); learned class-weighted heads need not be calibrated probabilities.

Core one-step recoveries identify allocation effects under these labels; B sensitivity comes from the diagnostic stress suite. A step budget is not a heterogeneous monetary/latency budget. Independent hypothetical cost sensitivities do not redefine these archived labels.
