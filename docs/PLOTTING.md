# Plotting archived evidence

## Supported entry point

Install optional Matplotlib dependencies and run from the repository root:

```bash
python -m pip install -r requirements-plot.txt
python scripts/plot_results.py --output outputs/figures
```

This writes:

- `main_policy_comparison.svg`, `.pdf`, `.png`: UIF, success and verification calls for the five archived policies.
- `budget_diagnostic.svg`, `.pdf`, `.png`: archived B-specific UIF, success and reads for R2/Risk-only.
- `main_policy_points.csv`: the actual plotted values and interval endpoints.
- `plot_metadata.json`: sources, seed, bootstrap draws and interpretation.

Main-policy bars use 95% marginal bootstrap intervals over 23 unique families, preserving repeated split observations. They are not the original paper's run-family intervals or paired effects. Budget lines use archived point estimates with no newly computed error bands. B changes the failure criterion, so the lines do not establish equal absolute safety across budgets.

The new Matplotlib layouts are not advertised as exact reproductions of paper Figure 2/3. They regenerate plots from supplied evidence without depending on the historical private intermediate files.

## Original publication layout source

`scripts/legacy/build_publication_artifacts.py` preserves the original standard-library SVG/table builder, relocated with its repository-root path corrected. It includes the original plotting functions. Its main entry point reports missing inputs before writing anything: the submission did not include all its historical summary/curve files. This source is supplied for inspection and adaptation; it is not the supported end-to-end command.

The originally submitted SVGs are preserved byte-for-byte in `results/paper_acceptance/reviewer_response/artifacts/figures/`. PNG conversion through a fixed Windows Edge path was not restored; the portable plotting entry point exports PNG/PDF/SVG directly.
