# Healthcare Utilization Bias Audit Report

## 1. Executive Summary

This report presents a comprehensive fairness audit of machine learning models trained to predict high healthcare utilization using the Medical Expenditure Panel Survey (MEPS) dataset. Motivated by Obermeyer et al. (2019), which demonstrated significant racial bias in a commercial healthcare algorithm, this audit evaluates three classification models across 15+ fairness metrics, applies four mitigation techniques, and conducts intersectional analysis across 8 demographic subgroups.

**Key finding:** All baseline models exhibit substantial racial bias. Non-White patients are significantly under-predicted for high utilization, with a True Positive Rate gap of approximately 19 percentage points. Reject Option Classification (post-processing) achieves the best fairness-accuracy tradeoff, bringing Disparate Impact from 0.37 to 0.83 (passing the 0.80 threshold) with only 2.8 percentage points of accuracy loss.

---

## 2. Methodology

### 2.1 Dataset
- **Source:** MEPS Panel 19 (FY 2015), via AIF360
- **Size:** 15,830 records, 138 features
- **Label:** UTILIZATION (binary: high vs. low healthcare utilization)
- **Protected attribute:** RACE (1.0 = White, 0.0 = Non-White)
- **Train/test split:** 70/30 (11,081 / 4,749 records)

### 2.2 Models Evaluated
1. Logistic Regression (L2 regularized)
2. Gradient Boosting Classifier
3. XGBoost Classifier

### 2.3 Fairness Metrics
Computed using AIF360 ClassificationMetric and Fairlearn MetricFrame:
- Disparate Impact (threshold: >=0.80)
- Statistical Parity Difference (threshold: |v| <= 0.10)
- Equal Opportunity Difference (threshold: |v| <= 0.10)
- Average Odds Difference (threshold: |v| <= 0.10)
- Theil Index, Predictive Parity, Treatment Equality, Generalized Entropy

### 2.4 Mitigation Techniques
1. **Disparate Impact Remover (DIR):** Pre-processing, 5 repair levels
2. **Reweighing:** Pre-processing, sample weight adjustment
3. **Prejudice Remover:** In-processing, regularized logistic regression, 5 eta values
4. **Reject Option Classification (ROC):** Post-processing, prediction flipping in uncertainty region

### 2.5 Explainability
- SHAP (TreeExplainer for XGBoost, LinearExplainer for Logistic Regression)
- LIME (LimeTabularExplainer for individual patient explanations)

---

## 3. Data Bias Findings

### 3.1 Label Distribution Disparity
The dataset exhibits a 2.04x racial disparity in positive label rates:
- White positive rate: significantly higher than Non-White
- Non-White positive rate: substantially lower

This reflects the fundamental problem identified by Obermeyer et al.: healthcare utilization is a proxy for access, not need.

### 3.2 Data-Level Bias Metrics
| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| Disparate Impact | 0.4983 | >=0.80 | FAIL |
| Statistical Parity Diff | -0.1351 | [-0.1, 0.1] | FAIL |
| Consistency (k=5) | 0.7818 | -- | -- |

The data itself is biased before any model is trained.

---

## 4. Model Fairness Results

### 4.1 Baseline Performance

| Model | Accuracy | Bal. Acc | DI | SPD | EOD | AOD |
|-------|----------|---------|------|--------|--------|--------|
| Logistic Regression | 0.8416 | 0.6908 | 0.3459 | -0.1137 | -0.1868 | -0.1123 |
| Gradient Boosting | 0.8391 | 0.7131 | 0.3875 | -0.1287 | -0.1845 | -0.1168 |
| XGBoost | 0.8304 | 0.7061 | 0.3714 | -0.1391 | -0.1880 | -0.1258 |

All models fail all fairness thresholds. The negative SPD and EOD values indicate systematic under-prediction for Non-White patients.

### 4.2 Group-Level Error Rates (XGBoost)

| Group | TPR | FPR |
|-------|-----|-----|
| Non-White | 0.3483 | 0.0426 |
| White | 0.5363 | 0.1062 |

Non-White patients who truly have high utilization are detected only 35% of the time, vs. 54% for White patients.

---

## 5. Explainability Insights

### 5.1 SHAP Analysis
- **Top features:** AGE, PCS42 (physical health composite), MCS42 (mental health composite), K6SUM42 (psychological distress scale)
- **RACE feature:** Direct contributor; 5th most important feature with mean |SHAP| = 0.22
- **Proxy features:** Income category and insurance type show race-correlated SHAP patterns, acting as indirect proxies for race
- **Dependence plots:** RACE=0 (Non-White) consistently receives lower SHAP values, pushing predictions toward "low utilization"

### 5.2 LIME Analysis
- **False negatives:** 232 Non-White false negatives vs. 202 White false negatives
- **Feature attribution differences:** For Non-White false negatives, income and insurance features more strongly push predictions toward "low utilization"
- **SHAP vs. LIME agreement:** Both methods identify the same top features, increasing confidence in explanations

---

## 6. Mitigation Effectiveness

### 6.1 Summary of All Techniques

| Technique | Accuracy | DI | SPD | EOD | Verdict |
|-----------|----------|------|--------|--------|---------|
| Baseline: XGBoost | 0.8304 | 0.3714 | -0.1391 | -0.1880 | All FAIL |
| DIR (repair=0.5) | 0.8319 | 0.3972 | -0.1243 | -0.1435 | All FAIL |
| Reweighing + XGBoost | 0.8265 | 0.5159 | -0.0996 | -0.1233 | SPD marginal |
| PrejudiceRemover (eta=25) | 0.8159 | 0.6218 | -0.0223 | -0.0106 | SPD+EOD PASS |
| **Reject Option (XGBoost)** | **0.8026** | **0.8286** | **-0.0478** | **+0.0373** | **All PASS** |

### 6.2 Best Technique: Reject Option Classification
ROC is the only technique that passes all key fairness thresholds:
- Disparate Impact: 0.83 (PASS, threshold >=0.80)
- Statistical Parity Diff: -0.048 (PASS, threshold |v|<=0.10)
- Equal Opportunity Diff: +0.037 (PASS, threshold |v|<=0.10)
- Accuracy cost: 2.8 percentage points (0.830 -> 0.803)

### 6.3 Intersectional Impact of ROC
ROC mitigation narrows the intersectional gap:
- NW_F_<45 gained +0.325 TPR (largest improvement)
- Overall subgroup TPR range narrowed significantly
- However, young Non-White females (NW_F_<45) remain the worst-performing subgroup

---

## 7. Recommendations

1. **Use ROC post-processing** if deployment is considered -- it achieves the best fairness-accuracy tradeoff with minimal accuracy loss.

2. **Do not deploy without clinical validation.** The model has not been reviewed by healthcare professionals and should not be used for individual patient decisions.

3. **Monitor intersectional subgroups.** Young Non-White females (NW_F_<45, TPR=0.14) face compounding disadvantage that aggregate metrics can mask.

4. **Address proxy discrimination.** Consider removing or decorrelating income and insurance features, or using causal fairness methods.

5. **Update the dataset.** MEPS 2015 data may not reflect current healthcare access patterns. Re-audit with more recent data.

6. **Expand the race variable.** Binary White/Non-White encoding erases important intra-group variation. Future work should examine Hispanic, Black, Asian, and other subgroups separately.

7. **Implement ongoing monitoring.** If deployed, establish real-time fairness dashboards and alert thresholds for metric drift.

---

## 8. Appendix

### A. Mitigation Techniques Evaluated (Full List)
- 3 Baseline models (LR, GB, XGB)
- 5 DIR repair levels (0.0, 0.25, 0.5, 0.75, 1.0)
- 1 Reweighing + XGBoost
- 5 PrejudiceRemover eta values (1.0, 5.0, 25.0, 50.0, 100.0)
- 1 Reject Option Classification
- **Total: 15 configurations evaluated**

### B. Tools and Libraries
- AIF360 (IBM AI Fairness 360)
- Fairlearn (Microsoft)
- SHAP
- LIME
- scikit-learn, XGBoost
- Streamlit, Plotly, Matplotlib, Seaborn

### C. Generated Artifacts
- 5 Jupyter notebooks with executed outputs
- 4 pickle artifact files (phase2--phase5)
- 20+ visualization figures
- Interactive Streamlit dashboard (6 pages)
- Model card, ethics checklist

---

**Report generated:** 2026-03-17
