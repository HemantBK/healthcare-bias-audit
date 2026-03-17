# Ethics Checklist: Healthcare Bias Audit

Based on the Deon data science ethics checklist framework.

---

## A. Data Collection

- [x] **Informed consent:** MEPS is a federally administered survey with IRB oversight; respondents provide informed consent. Data is publicly available through AHRQ.
- [x] **Collection bias:** MEPS sampling weights account for survey design, but the dataset reflects healthcare *utilization* (access-dependent) rather than healthcare *need* (access-independent). This distinction is central to the bias problem.
- [x] **Limit PII exposure:** MEPS public use files are de-identified. No PII is used in this project.
- [x] **Data provenance documented:** Source is AHRQ MEPS Panel 19 (FY 2015), loaded via AIF360's MEPSDataset19 class.

## B. Data Storage

- [x] **Data security:** Data is stored locally; no cloud uploads of raw data.
- [x] **Right to be forgotten:** Not applicable -- using de-identified public survey data.
- [x] **Data retention plan:** Artifacts (pickle files) contain model outputs and aggregated metrics, not raw patient records.

## C. Analysis

- [x] **Missing data handling:** AIF360 preprocessing handles missing values during dataset construction.
- [x] **Fairness tested beyond single attribute:** Tested Race (primary), Sex, Age, and 8 intersectional subgroups (Race x Sex x Age).
- [x] **Dataset biases documented:** 2.04x racial disparity in positive label rate documented in Phase 1 EDA. Disparate Impact = 0.50 at the data level (pre-model).
- [x] **Proxy variables identified:** SHAP analysis identifies income category and insurance type as race-correlated proxies with significant predictive influence.

## D. Modeling

- [x] **Multiple models evaluated:** Logistic Regression, Gradient Boosting, and XGBoost all tested and compared.
- [x] **Bias metrics comprehensive:** 15+ fairness metrics computed including Disparate Impact, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, Theil Index, Predictive Parity, and generalized entropy.
- [x] **Mitigation techniques applied:** Four techniques from three families -- DIR (pre-processing), Reweighing (pre-processing), Prejudice Remover (in-processing), Reject Option Classification (post-processing).
- [x] **Accuracy-fairness tradeoff documented:** Pareto frontier analysis shows ROC achieves best tradeoff (DI=0.83, Acc=0.80).
- [x] **Explainability provided:** Global (SHAP beeswarm, bar, dependence) and local (LIME) explanations generated and compared.

## E. Deployment

- [ ] **Clinical validation:** Model has NOT been validated by healthcare professionals or in a clinical setting.
- [ ] **Monitoring plan:** No real-time monitoring infrastructure is in place.
- [x] **Deployment caveat documented:** Model card explicitly states this is for research/audit purposes only, not for production deployment.
- [ ] **Feedback mechanism:** No mechanism for patients or clinicians to report or appeal model decisions.

**Deployment recommendation:** This model should NOT be deployed without:
1. Clinical validation with domain experts
2. Real-time fairness monitoring infrastructure
3. An appeals process for affected patients
4. Regular re-auditing as demographics and policies change

## F. Communication

- [x] **Model card created:** Comprehensive model card with all metrics, ethical considerations, and caveats.
- [x] **Results accessible:** Interactive Streamlit dashboard makes findings accessible to non-technical stakeholders.
- [x] **Limitations disclosed:** Binary race encoding, temporal limitations (2015 data), and proxy discrimination clearly documented.
- [x] **Stakeholder audience considered:** Dashboard designed for healthcare administrators, fairness researchers, and audit reviewers.

---

**Last updated:** 2026-03-17
