# R²-CTRL

Research code and archived evidence for **Beyond Error Risk: Bounded Recoverability for Selective Control of Stateful Tool Actions**.

Repository: https://github.com/illlab12345/Beyond-Error-Risk

R²-CTRL predicts error risk and conditional bounded recoverability to select **commit**, **read-only verification**, or **defer** before a state-changing tool call. Recovery labels are computed offline in cloned, structured environments; controller inference uses visible features.

## Quick start

Use Python 3.10+ from this repository's root. Numerical experiments and tests require only the standard library; no model API key or network request is needed.

```bash
python scripts/validate_release.py
python scripts/run_tests.py
python scripts/reproduce.py --quick --output outputs/smoke
```

The test and reproduction wrappers use temporary checkouts so generated files do not overwrite the archived evidence. Quick reproduction is a pipeline check, **not** a reproduction of final multi-seed point estimates. See [REPRODUCE.md](REPRODUCE.md) for full numerical runs and limitations.

An optional editable installation is available with `python -m pip install -e .`. Run experiments from the source checkout: the registries and archived datasets are repository-relative resources. Standalone wheel deployment is not supported.

## Plotting

```bash
python -m pip install -r requirements-plot.txt
python scripts/plot_results.py --output outputs/figures
```

The optional Matplotlib entry point generates main-policy and budget-diagnostic figures in SVG, PDF and PNG, plus plotted CSV values. It uses the archived records and creates new layouts, not exact copies of the paper's Figure 2/3. The original SVG sources remain in `results/.../artifacts/figures/`; the original layout-building source is retained in `scripts/legacy/` with explicit missing-input checks. See [plotting details](docs/PLOTTING.md).

## Repository map

| Path | Purpose |
|---|---|
| `r2ctrl/` | Controllers, models, oracle BFS, goal/policy checks, benchmark generators, statistical procedures |
| `configs/` | Task tools and verifier registries |
| `tests/` | Unit/integration tests; legacy fixture-dependent checks explicitly skip if those fixtures are absent |
| `scripts/` | Isolated reproduction/testing, evidence validation, and original numerical experiment entry points |
| `data/paper_acceptance/reviewer_response/` | Recorded LLM action choices and raw records backing the paper statistics |
| `results/paper_acceptance/reviewer_response/` | Archived summaries, tables and editable SVG figure sources |
| `docs/` | Data provenance, protocol details and release changes |
| `RELEASE_MANIFEST.json` | SHA-256 inventory of public source and archived evidence |
| `outputs/` | Ignored local reproduction results; created on demand |

The historical `paper_acceptance`, `reviewer_response` and `stage*` names inside the implementation are retained to preserve imports and archived record paths. They are not separate claims of external validation. Early generated datasets and duplicate snapshots have been removed from this public checkout.

## Evidence and scope

The controlled core has 5,760 synthetic decisions from 36 families. The five main test splits contain 4,800 run observations and 3,680 distinct decision IDs; repeated observations are not independent tasks. Recoverable core errors have one-step legal repairs. The finite long-horizon graphs diagnose budget sensitivity and do not estimate natural task frequencies.

The LLM audit contains 300 constrained candidate selections, with 60 calibration and 240 test decisions split by family. It is not an end-to-end agent rollout benchmark. See [the data card](docs/DATA_CARD.md).

The benchmark error predicate measures immediate goal noncompletion, not general correctness of intermediate plan steps. Critical policy violations are terminal. The original controller evaluation does not execute post-commit repairs; read counts measure pre-commit verification. Full features include synthetic, regime-derived context cues. Recoverability is relative to the searched legal graph and budget, not unrestricted real-world reversibility.

The archived matched-safety comparison uses success tolerance **0.010**, with UIF tolerance **0.005**. Earlier documentation incorrectly described the former as 0.005. See [protocol notes](docs/PROTOCOL.md) for the distinct experiment families and statistical qualifications.

## License, citation and publication

The code is released under the [MIT License](LICENSE). Dataset provenance and third-party model identifiers are documented separately in the data card.

`CITATION.cff` records the software title, paper authors and repository URL. Paper DOI and final bibliographic metadata can be added when available.

Use the actual public GitHub URL in the final manuscript after the repository is published. [Publication notes](docs/PUBLICATION.md) include the sentence and LaTeX format to fill in.
