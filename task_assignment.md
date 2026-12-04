# Task Assignment — Airbnb Prices in European Cities

> **Status**: Initial assignment for the **pre-Modeling phase only**.
> 
> Assignments for Model Construction, Evaluation, Application, Report, and Submission **will be added later**.
> 
> **Members**: Five positions (TV1–TV5) are placeholders; individual members have not been assigned yet. Deadline: TBD.

## 1. Project scope and agreed workflow
- **Dataset**: [Airbnb Prices in European Cities](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities?select=barcelona_weekdays.csv), comprising 20 CSV files (10 cities × weekdays/weekends).
- **Data integration**: Add *city* and *day_type* based on each source filename, then concatenate all 20 files into one unified dataset before EDA and subsequent processing.
- **Regression target**: *realSum*.
- **Research Questions**: Three questions to support exploration and feature-related analysis of the same regression problem (predicting Airbnb prices); these are not three separate regression problems.
- **Team principle**: All five members contribute to EDA and preprocessing. Each sub-task has one accountable owner; cross-checking and methodological decisions are shared.
**Workflow before Modeling**: Data Collection & Integration → EDA → Research Questions & Data Analysis → Preprocessing for Modeling.

## 2. Detailed assignment before Modeling
### Phase 1 — Data Collection & Integration

| Sub-task | Owner | Deliverable / acceptance criterion |
|---|---|---|
| Verify dataset topic, source, authors, publication information, and license on Kaggle (record only what is actually stated) | TV1 | Source information and references |
| Check schema and structure across all 20 CSV files | TV2 | 5 min | Schema compatibility check |
| Add `city` and `day_type` from filenames and merge all 20 CSV files | TV1 | Reproducible merge script and merged dataframe |
| Validate row counts and the `city × day_type` breakdown; save the merged dataset | TV3 | `airbnb_merged.csv` and merge validation summary |
| Write Data Collection & Integration description | TV4 | Short methodology section |

**Integration rules**: Do not clean, impute, or remove outliers during merging. Check that the merged row count equals the sum of input row counts. Preserve the raw files; record any schema inconsistency before proceeding.

### Phase 2 — Exploratory Data Analysis

| Sub-task | Owner | Deliverable / acceptance criterion |
|---|---|---|
| Overview: shape, schema, data types, duplicates | TV2 | Overview tables and initial findings |
| Missing values: counts, ratios, patterns, possible issues | TV2 | Missing-data summary and findings |
| Numerical EDA: descriptive statistics, distributions, outliers | TV3 | Relevant plots and interpretation, including `realSum` |
| Categorical EDA: frequencies, balance, `city`, `day_type`, `room_type` | TV4 | Category summaries and plots |
| Relationships: correlations, scatterplots, grouped statistics | TV5 | Relationship plots and interpretation |
| Cross-review and agree on 3–5 key observations | **All members** | Agreed observations, issues and preprocessing implications |
| Consolidate the EDA notebook and chart captions | TV1 | Unified, reproducible EDA notebook |

### Phase 3 — Research Questions & Data Analysis

| Sub-task | Owner | Deliverable / acceptance criterion |
|---|---|---|
| **RQ1:** How do spatial and temporal factors relate to Airbnb prices? (`city`, `day_type`, `dist`, `metro_dist`) | TV2 | Summary of methods, figures, quantified findings |
| **RQ2:** How do accommodation characteristics relate to Airbnb prices? (`room_type`, `bedrooms`, `person_capacity`) | TV3 | Summary of methods, figures, quantified findings |
| **RQ3:** How do host and review characteristics relate to Airbnb prices? (host features and ratings) | TV4 | Summary of methods, figures, quantified findings |
| Review insights, charts and conclusions | TV5 | Checked conclusions consistent with results |

**Notes**: Reuse EDA outputs to avoid duplicate analysis. These research questions support one regression problem with target realSum. If the separately supplied Data Analysis instructions apply, ensure each RQ includes its preprocessing/method explanation, at least two appropriately labeled figures, numerical evidence and an answer grounded in the findings.

### Phase 4 — Preprocessing for Modeling

| Sub-task | Owner | Deliverable / acceptance criterion |
|---|---|---|
| Propose and coordinate cleaning rules and train/test strategy | TV1 | Documented decisions for group review |
| Missing, invalid and duplicate value treatment | TV2 | Reproducible cleaning transformations |
| Numerical transformations and outlier handling | TV3 | Documented numerical preprocessing steps |
| Categorical encoding and feature handling | TV4 | Reproducible categorical preprocessing steps |
| Integrate preprocessing pipeline, check for data leakage and save necessary artifacts | TV5 | Working, reusable pipeline |

**Safeguards**: Decide cleaning rules based on EDA; track row counts before and after row-removing operations. Split data before fitting statistics used for imputation, scaling, feature selection or other learned transformations. Fit such transformations only on training data. All models should later use an agreed evaluation protocol.

## 3. Shared responsibilities and sign-off
- All members: Check that integration preserved all rows, review the 3–5 EDA observations, discuss cleaning rules and approve the final preprocessing approach.
- Sub-task owner: Implements, documents and submits the assigned output; other members can review or assist.
- Before Modeling: Confirm the unified dataset, reproducible EDA, answers to the three RQs, preprocessing decisions and a reusable pipeline.
- Change tracking: If a task takes longer than estimated or reveals issues, record the actual time and redistribute remaining work as needed.

## 4. To be updated
The following sections are intentionally not assigned in this version:
- Five Linear Regression model designs, owners and detailed tasks.
- Model evaluation and comparison.
- Application development and demo video. The [preliminary application plan](application_plan.md) defines the GitHub Pages demo scope, model inputs and outputs, and acceptance criteria.
- Final report, references, packaging and submission.
- Member names mapped to TV1–TV5, deadlines and milestones.

**Next update**: Assign the remaining phases after the group confirms its members' positions and reviews EDA/preprocessing outcomes.
