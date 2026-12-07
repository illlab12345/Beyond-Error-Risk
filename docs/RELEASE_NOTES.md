# Public release preparation

The anonymous supplement was converted into a repository-root source checkout. The controlled algorithms and archived numerical results have not been changed to improve reported metrics.

## Removed from the public checkout

- Python bytecode caches.
- Early generated `data/stage*` records and an exact duplicate rollout snapshot. These are distinct from the retained 300-action constrained LLM audit.
- Development progress notes and superseded top-level result tables.
- Anonymous-submission audit metadata, replaced by a public SHA-256 manifest and credential/path checks.
- Internal paper-positioning notes; numerical results and their qualifications remain available in the JSON evidence and protocol notes.
- The Windows-only Edge exporter and obsolete all-stage validator. The original SVG/layout builder is retained under `scripts/legacy/` with prerequisite checks; the supported Matplotlib plotter uses supplied records.

A complete pre-cleanup backup was made outside this repository. No local backups, review chat or hypothetical rebuttal target numbers belong in the GitHub upload.

## Added or corrected

- MIT license, citation metadata, actual repository URL and manuscript-link instructions.
- Public README, data card, protocol explanation, reproduction guide, ignore rules and GitHub CI configuration.
- Explicit setuptools package discovery; no runtime package dependency was added.
- Isolated test/reproduction wrappers to protect archived data from integration-test side effects.
- A release manifest and evidence validator with independent main-policy count checks.
- Optional Matplotlib plotting of main-policy and budget diagnostics, exported to SVG/PDF/PNG with plotted CSV values and statistical metadata.
- A fresh unittest loader for nested stage0 discovery, avoiding cached project paths on Windows/Python 3.10.
- Corrected main matched-safety success tolerance: .010, rather than the old README's .005. Distinct legacy experiment selectors remain documented.
- Legacy fixture-dependent tests explicitly report missing fixtures. Controlled stage2/stage3 checks still run; missing external-rollout evidence is not converted into a passing validity claim.

## Validation performed locally

- Python 3.11.6: 28 discovered tests, successful with two explicit optional legacy-fixture skips.
- Smoke reproduction: both original numerical entry points completed in an isolated checkout.
- Standard-library release validation and main archived mean/count checks passed.
- A wheel was built without runtime dependencies or network package installation. Experiments still require the source checkout's registries/data; standalone wheel deployment is not supported.

The complete 50-permutation numerical run was not repeated for packaging, and exact publication figure layout regeneration is not claimed. GitHub-hosted CI runs Python 3.10/3.12 on Windows/Linux; its status is available from the repository's Actions tab.
