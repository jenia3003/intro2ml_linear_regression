# Airbnb Linear Regression project

## Sources and scope

- Read `README.md`, `context/Lab 2.pdf`, `data/README.md` and the relevant notebook before changing analysis or model behavior.
- `notebooks/analysis.ipynb`, section 2.6, specifies M1–M5 and Leave-One-City-Out evaluation. `notebooks/4_modeling.ipynb` implements M4 and compares it with the saved baseline outputs.
- Follow the course brief and README; remove task-created temporary files after use. `context/` contains local reference material and is ignored by Git.

## Environment and layout

- Python >=3.11; dependencies and lockfile are `pyproject.toml` and `uv.lock`.
- README setup commands: `uv sync`, then `uv run jupyter lab`.
- Check `sys.executable` inside the notebook; the local environment is `.venv`.
- `data/raw/` contains 20 source CSVs. `data/processed/` contains merged and processed exports. Modeling reads the processed export without modifying source data.
- Generated model tables and figures belong in `reports/tables/` and `reports/figures/`, with model-specific filenames.

## Data and modeling invariants

- Current processed dataset: 51,707 rows, 20 columns. `realSum` is the EUR price for two people and two nights.
- Cleanliness is already rescaled to 0–100. The two redundant room flags have already been removed; all source observations and unresolved outliers are retained.
- For M4, use the 13 approved inputs, raw accessibility indices and the untransformed target. `city` identifies folds; `id`, `city`, coordinates and normalized indices are excluded from predictors.
- Hold out a complete city per fold, including both day types. Fit preprocessing and calculate constant baselines using training rows only.
- Keep categorical reference levels consistent across folds. Report metrics per city, equal-city summaries and pooled OOF metrics distinctly.
- Interpret coefficients as conditional model associations; conclusions require actual outputs. Comparisons with M3 require matching data and folds.

## Verification

- Validate notebook structure, then execute all cells in order from a fresh project Python kernel.
- Check city separation, one OOF prediction per input id, finite predictions/metrics and generated table schemas. Inspect the generated figures.
- Preserve unrelated changes and the EDA notebook; inspect the final diff and run `git diff --check`.
- No separate test suite or CI configuration is currently present. Do not report notebook execution or model performance until actually verified.
