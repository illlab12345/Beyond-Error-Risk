# Reproduction guide

Run commands from the repository root with Python 3.10+. No external Python package, hosted model access, external benchmark checkout or API credential is required for the numerical reproduction path.

## 1. Verify the supplied evidence

```bash
python scripts/validate_release.py
```

This verifies the release manifest, checks common credential/local-path patterns, parses the two archived SVGs, checks 300 LLM actions and recomputes the main matched-safety means from 24,000 archived policy rows. It does not prove real-world safety or verify author ownership/licensing.

## 2. Run tests without modifying evidence

```bash
python scripts/run_tests.py
```

The wrapper copies the checkout into a temporary directory before `unittest` discovery. This matters because legacy integration tests write generated datasets and reports. External TAU2 integration and legacy rollout-fixture tests skip when their optional inputs are absent. Skips are reported by unittest.

## 3. Smoke run

```bash
python scripts/reproduce.py --quick --output outputs/smoke
```

Use a new or empty destination. The original capacity/ablation, distribution-shift, LLM replay, permutation, calibration and long-horizon entry points run in an isolated checkout. Logs, raw rows and summaries are copied to the destination. The quick mode reduces seeds, family scale, permutation counts and bootstrap draws. It is not expected to match the paper's final estimates.

## 4. Full numerical experiment pipeline

```bash
python scripts/reproduce.py --output outputs/full
```

The wrapper runs `run_reviewer_experiments.py --bootstrap-samples 1000`, then `run_acceptance_checkpoints.py --permutations 50 --bootstrap-samples 2000`, with full seeds 11,23,37,41,53. Each script's own explicit protocol is recorded in its output. Depending on hardware, the full 50-permutation run can take substantially longer than a smoke run.

Reproduction outputs contain intermediate comparisons as well as the final matched-safety results. For the main table use `recoverability_permutation_core_result_rows.jsonl` and `matched_safety_policy_statistics.json`, rather than treating the earlier capacity experiment's operating points as the final main table.

## 5. Additional numerical analyses

From a disposable checkout, the original `run_multi_verifier_subset.py`, `run_permutation_margin_sensitivity.py` and `audit_paper_split.py` entry points remain available. They write to historical repository-relative locations. Do not run them on the archival checkout if you want its manifest to stay unchanged.

## 6. Archived artifact map

- Raw matched policies: `data/paper_acceptance/reviewer_response/recoverability_permutation_core_result_rows.jsonl`
- Prediction audit: `data/paper_acceptance/reviewer_response/capacity_and_ablation_prediction_rows.jsonl`
- Main policy statistics: `results/paper_acceptance/reviewer_response/matched_safety_policy_statistics.json`
- Permutation results: `recoverability_permutation.json`, `recoverability_permutation_feasibility.json` in the same results directory
- LLM family calibration: `llm_family_disjoint_calibration.json`
- Matched long-horizon results: `long_horizon_matched_safety.json`
- Paper tables: `results/paper_acceptance/reviewer_response/artifacts/tables/`
- SVG sources: `results/paper_acceptance/reviewer_response/artifacts/figures/`

The exact publication plot builder required older intermediate files absent even from the submission archive. Its source is retained in `scripts/legacy/build_publication_artifacts.py` with explicit prerequisite checks. A supported portable plotting path is `python scripts/plot_results.py` after installing `requirements-plot.txt`; it exports new layouts from supplied evidence, not exact paper layouts. See [plotting documentation](docs/PLOTTING.md). The numerical wrapper does not regenerate the old PNG exports or exact publication layout.

The live model-call collection script was not included in the original archive. This release can replay/evaluate its supplied actions, but cannot independently recollect them from hosted APIs. Original dataset hashes are recorded in the release manifest.

## Determinism and integrity

Wrappers set `PYTHONHASHSEED=0`. Floating-point results can still vary across Python versions/platforms; the recorded protocol and archived evidence are the reference. A manual, deliberate release update can rebuild the hash inventory with `python scripts/release_manifest.py --write`; do not use that command to conceal unexplained evidence changes.
