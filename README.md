# Healthcare Bias Audit Dashboard

An end-to-end bias audit of a healthcare utilization prediction model using the MEPS dataset, demonstrating how algorithmic fairness tools can detect and mitigate racial disparities in predictive healthcare systems.

## Problem Statement

Obermeyer et al. (2019) showed that a widely-used commercial healthcare algorithm exhibited significant racial bias -- at a given risk score, Black patients were considerably sicker than White patients. This project replicates and extends that analysis using the Medical Expenditure Panel Survey (MEPS) dataset, auditing three ML models for demographic bias and evaluating four mitigation techniques across 15 configurations.

## Dataset

- **Source:** MEPS Panel 19 (FY 2015), Agency for Healthcare Research and Quality (AHRQ)
- **Records:** 15,830 (11,081 train / 4,749 test)
- **Features:** 138 (after AIF360 preprocessing)
- **Label:** UTILIZATION (binary: high vs. low healthcare utilization)
- **Protected Attribute:** RACE (White / Non-White)
- **Data-Level Bias:** Disparate Impact = 0.50 (FAIL), 2.04x racial disparity in positive label rate

## Key Findings

- **All three baseline models fail every fairness check.** Disparate Impact ranges from 0.35--0.39 (threshold: >=0.80). Non-White patients have a True Positive Rate gap of ~19 percentage points compared to White patients.
- **Reject Option Classification achieves the best accuracy-fairness tradeoff.** DI improves from 0.37 to 0.83 (PASS), SPD from -0.139 to -0.048 (PASS), with only 2.8pp accuracy loss.
- **Intersectional analysis reveals compounding disadvantage.** Young Non-White females have the worst TPR (0.14) while older White females have the best (0.69) -- a 4.8x gap.
- **SHAP analysis confirms proxy discrimination.** RACE is the 5th most important feature (mean |SHAP| = 0.22). Income and insurance features carry race-correlated signal, acting as indirect proxies.

### Baseline Model Results

| Model | Accuracy | Disparate Impact | Stat. Parity Diff | Equal Opp. Diff | TPR (Non-White) | TPR (White) |
|-------|----------|-----------------|-------------------|-----------------|-----------------|-------------|
| Logistic Regression | 0.8416 | 0.3459 (FAIL) | -0.1137 (FAIL) | -0.1868 (FAIL) | 0.2878 | 0.4746 |
| Gradient Boosting | 0.8391 | 0.3875 (FAIL) | -0.1287 (FAIL) | -0.1845 (FAIL) | 0.3550 | 0.5395 |
| XGBoost | 0.8304 | 0.3714 (FAIL) | -0.1391 (FAIL) | -0.1880 (FAIL) | 0.3483 | 0.5363 |

### Best Mitigation: Reject Option Classification

| Metric | Baseline (XGBoost) | After ROC | Threshold | Status |
|--------|-------------------|-----------|-----------|--------|
| Accuracy | 0.8304 | 0.8026 | -- | -2.8pp |
| Disparate Impact | 0.3714 | 0.8286 | >=0.80 | PASS |
| Statistical Parity Diff | -0.1391 | -0.0478 | [-0.1, 0.1] | PASS |
| Equal Opportunity Diff | -0.1880 | +0.0373 | [-0.1, 0.1] | PASS |

## Project Structure

```
healthcare-bias-audit/
|-- dashboard/                 # Streamlit multi-page dashboard
|   |-- app.py                 # Main app with sidebar controls
|   |-- pages/                 # 6 dashboard pages
|-- data/                      # MEPS dataset (auto-downloaded by AIF360)
|-- models/                    # Pickle artifacts from each phase
|-- notebooks/                 # Jupyter notebooks (phases 1-6)
|   |-- 01_eda_and_data_bias.ipynb
|   |-- 02_model_training.ipynb
|   |-- 03_fairness_metrics.ipynb
|   |-- 04_explainability.ipynb
|   |-- 05_mitigation_comparison.ipynb
|   |-- 06_intersectional_analysis.ipynb
|-- reports/
|   |-- figures/               # 24 generated plots
|   |-- audit_report.md        # Full audit report
|   |-- baseline_model_comparison.csv
|   |-- mitigation_comparison.csv
|-- src/                       # Reusable modules
|   |-- data_loader.py         # MEPS loading and splitting
|   |-- fairness_metrics.py    # AIF360 + Fairlearn metrics
|   |-- explainability.py      # SHAP + LIME wrappers
|   |-- mitigation.py          # Bias mitigation wrappers
|   |-- utils.py               # Plotting helpers
|-- tests/                     # 42 unit tests across 5 test files
|-- model-card.md              # Standardized model documentation
|-- ethics-checklist.md        # Deon ethics checklist
|-- requirements.txt
```

## Quick Start

**Requirements:** Python 3.10+

```bash
# Clone the repository
git clone <repo-url>
cd healthcare-bias-audit

# Create virtual environment and install dependencies
python -m venv fairness-env
fairness-env/Scripts/activate    # Windows
# source fairness-env/bin/activate  # Linux/Mac
pip install -r requirements.txt

# Launch the dashboard
streamlit run dashboard/app.py

# Or run notebooks sequentially
jupyter nbconvert --execute notebooks/01_eda_and_data_bias.ipynb

# Run tests
pytest tests/ -v
```

## Dashboard Pages

| Page | Description |
|------|-------------|
| Dataset Explorer | Interactive EDA, feature distributions by race, data-level bias metrics |
| Model Performance | Disaggregated accuracy/TPR/FPR, model comparison, confusion matrices |
| Bias Audit Report | Traffic-light fairness checks with pass/fail indicators |
| Explainability | SHAP beeswarm/bar/dependence plots, LIME individual explanations |
| Mitigation Comparison | 15-technique comparison table, Pareto frontier, intersectional heatmaps |
| Model Card | Standardized model documentation |

## Mitigation Techniques Evaluated

| Technique | Type | Configurations | Best Result |
|-----------|------|----------------|-------------|
| Disparate Impact Remover | Pre-processing | 5 repair levels (0.0--1.0) | Minimal fairness improvement |
| Reweighing | Pre-processing | Sample reweighting | DI improved to 0.52 (still FAIL) |
| Prejudice Remover | In-processing | 5 eta values (1--100) | eta=25: SPD+EOD pass, but DI fails |
| Reject Option Classification | Post-processing | Uncertainty flipping | All fairness checks PASS |

## Tools & Frameworks

- **Fairness:** AIF360 (IBM), Fairlearn (Microsoft)
- **Explainability:** SHAP, LIME
- **Models:** scikit-learn, XGBoost
- **Dashboard:** Streamlit, Plotly
- **Visualization:** Matplotlib, Seaborn
- **Data:** MEPS Panel 19 (AHRQ)
- **Testing:** pytest (42 tests)

## Documentation

- [Model Card](model-card.md) -- Standardized model documentation with all metrics and ethical considerations
- [Ethics Checklist](ethics-checklist.md) -- Deon-based ethics review covering data, modeling, deployment
- [Audit Report](reports/audit_report.md) -- Full bias audit report with findings and recommendations

## References

1. Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, 366(6464), 447--453.
2. Bellamy, R. K. E., et al. (2019). AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias. *IBM Journal of Research and Development*, 63(4/5).
3. Bird, S., et al. (2020). Fairlearn: A toolkit for assessing and improving fairness in AI. *Microsoft Research*.
4. Mitchell, M., et al. (2019). Model Cards for Model Reporting. *FAT* 2019*.
5. Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data*, 5(2), 153--163.

## License

This project is for research and educational purposes only. The MEPS dataset is provided by AHRQ. See [model-card.md](model-card.md) for deployment caveats.
