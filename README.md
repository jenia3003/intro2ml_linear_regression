# Airbnb Prices in European Cities — Linear Regression
**Machine Learning — Lab 01**: Linear Regression Project
**Status**: Project setup / planning

### 1. Project Overview
This project studies a regression problem: predicting Airbnb accommodation prices across European cities using Linear Regression. We will explore, preprocess, and analyze the dataset, then develop and compare at least five Linear Regression models. The project will also provide a simple application for users to enter property characteristics and obtain price predictions.

#### Problem definition
- Objective: Predict an Airbnb listing's total accommodation price from its available attributes.
- Target variable: realSum (continuous).
- Candidate input features: Property attributes, location, host/review characteristics, city, and day_type. Final features will be selected and justified after EDA.
- Primary approach: Linear Regression; multiple feature sets and/or justified transformations will be compared.
***Note**: Final model configurations, feature selections, and performance claims must be based on actual experiments, not assumed in advance.*

### 2. Dataset
**Name**: Airbnb Prices in European Cities
**Source**: Kaggle — [Airbnb Prices in European Cities](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities?select=barcelona_weekdays.csv)
**Dataset license / authors / publication information**: To be verified and documented from the selected source.

The project uses 20 CSV files, covering 10 European cities and two booking-day categories (weekdays and weekends).

#### Integration plan (confirmed)
1. Read all 20 original CSV files without modifying them.
2. Add city based on the source filename.
3. Add day_type with values weekday or weekend, based on the source filename.
4. Concatenate the 20 files into one unified dataset.
5. Verify file count, schema compatibility, total row count, and counts by city × day_type.
6. Save the merged dataset and document the integration process.
7. Only after integration, perform EDA, data analysis, and preprocessing on the unified dataset.
Do not remove missing values, outliers, or rows during the initial integration step without investigation and documentation.

### 3. Research Questions
The team will investigate three questions to support the single regression problem:
1. Spatial and temporal factors: How do city, day_type, and distance-related features relate to Airbnb prices?
2. Accommodation characteristics: How do room type, bedroom count, and capacity relate to Airbnb prices?
3. Host and review characteristics: How do host attributes and guest ratings relate to Airbnb prices?
These questions guide data exploration and interpretation; they are not separate regression targets.

### 4. Methodology
#### Phase 1 — Data Collection & Integration
- Verify the dataset source, data definitions, authorship, and license.
- Inspect CSV schemas and merge all 20 files.
- Add city and day_type.
- Preserve a row-count/integration log.
#### Phase 2 — Exploratory Data Analysis (EDA)
- Overview: Dimensions, columns, data types, and duplicated records.
- Missing values: Counts, proportions, and patterns.
- Numerical features: Descriptive statistics, distributions, skewness, and outliers.
- Categorical features: Frequencies, imbalances, and comparisons by city and day_type.
- Relationships: Correlations, group summaries, scatter plots, and relationships with realSum.
- Summarize 3–5 key observations supported by the data.
#### Phase 3 — Research Questions & Data Analysis
- Use descriptive statistics and appropriate visualizations to answer the three research questions.
- Record the methods, relevant preprocessing, numeric findings, and limitations.
- Avoid inferring causation from observed associations.
#### Phase 4 — Preprocessing for Modeling
- Review missing, invalid, or duplicated records and justify handling decisions.
- Assess outliers and transformations, if needed.
- Encode categorical features such as city and day_type.
- Establish a shared train/test split and consistent evaluation process.
- Fit data-dependent preprocessing transformations only on training data to avoid leakage.
- Implement a reproducible preprocessing pipeline.
#### Phase 5 — Model Construction
Build at least five Linear Regression models (one primary model per member) using justified design differences, such as feature selection, polynomial/interaction features, or other feature transformations compatible with Linear Regression.

| Model | Initial direction (subject to EDA) | Owner |
|---|---|---|
| M1 | Baseline Linear Regression | TV1 (TBD) |
| M2 | Selected-feature Linear Regression | TV2 (TBD) |
| M3 | Polynomial/interaction-feature Linear Regression | TV3 (TBD) |
| M4 | Alternative feature configuration | TV4 (TBD) |
| M5 | Alternative preprocessing/feature configuration | TV5 (TBD) |

Model differences and decisions must be explained; merely changing a random seed is not a meaningful model-design comparison.
#### Phase 6 — Model Evaluation & Interpretation
- Evaluate all models consistently using relevant regression metrics, e.g. MAE, MSE, RMSE, and R².
- Compare results using tables and visualizations.
- Examine coefficients and error patterns where appropriate.
- Base interpretations on observed model outputs, not unsupported external claims.
#### Phase 7 — Application
Develop a simple application/interface that enables users to:
- Input new data or adjust feature values.
- Generate predictions using a trained model.
- Clearly display prediction results.
- Visualize key trends and relationships in the data.
- Optionally view summary statistics or performance metrics.
Application technology: TBD (e.g. Streamlit, Gradio, or a notebook interface).
#### Phase 8 — Report & Submission
Prepare the required source code, environment specification, application demo video, and final report.

### 5. Team Workflow
The whole team participates in EDA and preprocessing, using the same merged dataset and agreed processing rules. Each member is the primary owner of one model plus supporting work. TV1–`TV5` are placeholders until team members select roles.

| Role | Initial responsibilities |
|---|---|
| TV1 | Data integration; baseline model; report integration/coordination |
| TV2 | Data quality / EDA; selected-feature model; application UI support |
| TV3 | Numerical EDA; feature engineering; model M3 |
| TV4 | Categorical EDA; model M4; evaluation/comparison coordination |
| TV5 | Relationship EDA; model M5; prediction pipeline/application integration |

**Shared reviews**: merged dataset, EDA observations, preprocessing decisions, training/test methodology, final model selection, and submission checks.

### 6. Proposed Repository Structure
```
.
├── data/
│   ├── raw/                     # Original 20 CSV files (unchanged)
│   └── processed/               # Merged / transformed data
├── notebooks/
│   ├── 01_data_integration.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_analysis.ipynb
│   ├── 04_preprocessing.ipynb
│   └── models/
│       ├── model_1.ipynb
│       ├── model_2.ipynb
│       ├── model_3.ipynb
│       ├── model_4.ipynb
│       └── model_5.ipynb
├── src/                         # Reusable data/model code
├── app/                         # Prediction application
├── models/                      # Saved models / pipelines
├── reports/                     # Figures and final PDF report
├── demo/                        # Demo video
├── requirements.txt             # Dependencies (to be populated)
└── README.md
```

This structure is planned; folders and scripts may not exist yet.

### 7. Setup & Reproducibility
Setup instructions will be added after the environment and application framework are finalized.

Expected workflow:
1. Obtain the dataset and place the 20 CSVs in data/raw/.
2. Install dependencies from requirements.txt or environment.yml.
3. Run data integration, EDA, analysis, and preprocessing.
4. Train and evaluate all five models with the same split/evaluation protocol.
5. Run the prediction application and verify example inputs/outputs.
**TBD**: Python version, dependencies, commands, random seed, trained model paths, app launch command, and verified results.

### 8. Required Submission Checklist
As specified in Lab 01: Linear Regression Project:
- [ ] The project defines and motivates a regression problem with a continuous target.
- [ ] At least five Linear Regression models are built and design decisions justified.
- [ ] Models are evaluated, compared, and interpreted using appropriate regression metrics.
- [ ] An application accepts inputs, displays predictions, and visualizes key relationships.
- [ ] Dataset folder or accessible dataset link is included.
- [ ] Source-code folder or GitHub link is included.
- [ ] requirements.txt or environment.yml lists dependencies.
- [ ] A video demonstration of the application is included.
- [ ] A PDF final report is included (recommended length 10–20 pages) containing:
  - [ ] Problem description and motivation
  - [ ] Data source, preprocessing, and visualization
  - [ ] Model design and explanation
  - [ ] Evaluation and comparison
  - [ ] Conclusions and insights drawn from model results
  - [ ] Application description, UI, inputs/outputs, and model integration
  - [ ] References
- [ ] One designated group representative submits Group [Group-ID].zip.
- [ ] Verify all dataset/source links are accessible before submission.
Submission notes from the assignment: If a dataset is too large, it can be hosted externally (e.g. Google Drive), and its public link must remain accessible for at least two years. The code and report must still be submitted on Moodle. Inaccessible dataset/source links may lead to a 50% deduction of the total score.

### 9. Academic Integrity & Use of AI Tools
- All members must participate; non-participation may receive no points.
- Cite all materials used in the report's References section.
- AI assistants (e.g. ChatGPT or GitHub Copilot) may be used as reference/support tools, but generated content and code must be critically reviewed and adapted to this project.
- The assignment warns that excessive or inappropriate/incorrect AI-generated material can result in a deduction of up to 50%.
- Plagiarism or copying existing submissions can result in zero for the entire course.

### 10. References
- Course handout: Machine Learning — Lab 01: Linear Regression Project (provided by the instructor).
- Kaggle dataset citation: TBD — insert exact URL, creator, and applicable license information.
- Additional references: TBD — record sources actually consulted.

---
*This README is an initial project specification. Update it as the team finalizes roles, preprocessing decisions, model variants, results, application commands, and submission details.*
