# Dataset: MEPS (Medical Expenditure Panel Survey)

## Source
- **Provider:** Agency for Healthcare Research and Quality (AHRQ)
- **URL:** https://meps.ahrq.gov
- **Access via:** AIF360 library (`aif360.datasets.MEPSDataset19`)

## Details
- **Records:** ~15,000 per panel (after preprocessing)
- **Panels:** 19 (2015) and 21 (2016)
- **Task:** Binary classification — predict high healthcare utilization (total visits > threshold)

## Features
- **Demographics:** Age, race, sex, marital status
- **Socioeconomic:** Income (POVCAT), education, employment
- **Health Status:** PCS (Physical Component Summary), MCS (Mental Component Summary)
- **Health Conditions:** Diabetes, heart disease, stroke, asthma indicators
- **Insurance:** Private, Medicaid, Medicare, uninsured
- **Utilization:** Office visits, ER visits, inpatient visits, prescriptions

## Protected Attributes
- Primary: RACE (White vs Non-White)
- Secondary: SEX (Male vs Female), AGE (binned groups)

## Known Biases
Cost-based utilization labels encode systemic access barriers. Non-white patients
historically underuse healthcare due to cost, geographic, and trust barriers, creating
a feedback loop: low historical utilization -> low risk scores -> fewer resources allocated.

## How to Load
```python
from aif360.datasets import MEPSDataset19
dataset = MEPSDataset19()
```

No manual download needed — AIF360 handles it automatically on first run.
