# Model Card: Healthcare Utilization Predictor

## Model Details
- **Developer:** Healthcare Bias Audit Project
- **Date:** 2026-03-17
- **Version:** 1.0
- **Type:** XGBoost Binary Classifier (primary); also evaluated Logistic Regression and Gradient Boosting
- **Framework:** scikit-learn 1.x / XGBoost
- **License:** Research use only

## Intended Use
- **Primary:** Predict high healthcare utilization to guide resource allocation
- **Users:** Healthcare administrators, resource planners, fairness researchers
- **Out of Scope:** Individual clinical decisions, insurance coverage denial, automated benefit determination

## Factors
- **Evaluated Groups:** Race (White / Non-White), Sex (Male / Female), Age (<45 / 45+), and 8 intersectional subgroups (Race x Sex x Age)
- **Protected Attribute:** Race (primary)
- **Known Proxies:** Income category, insurance type -- SHAP analysis confirms these carry race-correlated signal

## Training Data
- **Dataset:** MEPS (Medical Expenditure Panel Survey) Panel 19, FY 2015
- **Source:** Agency for Healthcare Research and Quality (AHRQ) via AIF360
- **Total Records:** 15,830 (11,081 train / 4,749 test, 70/30 split)
- **Features:** 138 (after AIF360 preprocessing)
- **Label:** UTILIZATION (binary: high vs. low healthcare utilization)
- **Base Rate:** White positive rate is 2.04x the Non-White positive rate

## Metrics

### Baseline Model Performance (No Mitigation)

| Metric | Logistic Regression | Gradient Boosting | XGBoost | Threshold | Status |
|--------|-------------------|-------------------|---------|-----------|--------|
| Accuracy | 0.8416 | 0.8391 | 0.8304 | -- | -- |
| Balanced Accuracy | 0.6908 | 0.7131 | 0.7061 | -- | -- |
| Disparate Impact | 0.3459 | 0.3875 | 0.3714 | >=0.80 | FAIL |
| Statistical Parity Diff | -0.1137 | -0.1287 | -0.1391 | [-0.1, 0.1] | FAIL |
| Equal Opportunity Diff | -0.1868 | -0.1845 | -0.1880 | [-0.1, 0.1] | FAIL |
| Average Odds Diff | -0.1123 | -0.1168 | -0.1258 | [-0.1, 0.1] | FAIL |

### Group-Level Error Rates (XGBoost Baseline)

| Group | TPR | FPR |
|-------|-----|-----|
| Non-White | 0.3483 | 0.0426 |
| White | 0.5363 | 0.1062 |

### After Mitigation: Reject Option Classification (Best Result)

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| Accuracy | 0.8026 | -- | -- |
| Disparate Impact | 0.8286 | >=0.80 | PASS |
| Statistical Parity Diff | -0.0478 | [-0.1, 0.1] | PASS |
| Equal Opportunity Diff | +0.0373 | [-0.1, 0.1] | PASS |
| Average Odds Diff | +0.0272 | [-0.1, 0.1] | PASS |

### Intersectional Analysis (XGBoost Baseline, 8 Subgroups)

| Subgroup | Accuracy | TPR | FPR | F1 |
|----------|----------|-----|-----|-----|
| NW_F_45+ | 0.7215 | 0.4970 | 0.1749 | 0.5300 |
| NW_F_<45 | 0.9124 | 0.1446 | 0.0232 | 0.2034 |
| NW_M_45+ | 0.8151 | 0.4324 | 0.1009 | 0.4571 |
| NW_M_<45 | 0.9639 | 0.1500 | 0.0039 | 0.2400 |
| White_F_45+ | 0.6985 | 0.6889 | 0.2939 | 0.6685 |
| White_F_<45 | 0.8337 | 0.2759 | 0.0393 | 0.3810 |
| White_M_45+ | 0.7644 | 0.6129 | 0.1577 | 0.6387 |
| White_M_<45 | 0.9055 | 0.1463 | 0.0153 | 0.2264 |

Worst-performing subgroup: NW_F_<45 (TPR = 0.14). Best: White_F_45+ (TPR = 0.69).

## Mitigation Techniques Evaluated

1. **Disparate Impact Remover (DIR):** Pre-processing; 5 repair levels (0.0--1.0). Minimal fairness improvement.
2. **Reweighing + XGBoost:** Pre-processing; sample reweighting. Improved DI from 0.37 to 0.52.
3. **Prejudice Remover:** In-processing; 5 eta values (1--100). High eta destroys accuracy without adequate fairness gain.
4. **Reject Option Classification (ROC):** Post-processing; flips predictions in uncertainty region. Best tradeoff -- achieves DI=0.83 PASS, SPD=-0.048 PASS, EOD=+0.037 PASS at Accuracy=0.803.

## Explainability Findings
- **SHAP:** Top features are PCS42 (physical health), AGE, MCS42 (mental health), insurance type (INSCOV), and RACE. RACE is the 5th most important feature with mean |SHAP| = 0.22.
- **LIME:** False negative analysis reveals 232 Non-White FNs vs 202 White FNs. Income and insurance features differentially influence predictions across race groups.

## Ethical Considerations
- The model uses healthcare utilization as a proxy for health need, which encodes historical access barriers faced by minority populations
- Non-White patients are systematically under-predicted for high utilization (TPR gap of ~19 percentage points)
- Obermeyer et al. (2019) demonstrated that cost-based proxies replicate and amplify racial disparities in healthcare
- ROC mitigation reduces Statistical Parity Difference from -0.139 to -0.048 with only 2.8 percentage points accuracy loss
- Intersectional analysis reveals compounding disadvantage: young Non-White females (NW_F_<45) face the worst prediction performance (TPR = 0.14)

## Caveats and Recommendations
- MEPS data is from 2015--2016; healthcare access patterns may have shifted
- Binary race encoding (White / Non-White) erases intra-group diversity (e.g., Hispanic, Asian, Black subgroups)
- Model should supplement, not replace, clinical judgment
- Not validated for production deployment -- research and audit purposes only
- Recommend ROC post-processing if deployment is considered, with ongoing monitoring of intersectional subgroup performance
- Regular re-auditing is necessary as population demographics and healthcare policies evolve
