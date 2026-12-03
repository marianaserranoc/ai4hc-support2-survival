# Model card: 30-day in-hospital death risk on day 3, palliative-care screening (SUPPORT2)

A light model card focused on Responsible AI, written for a clinician with five minutes. **Generated automatically by the notebook (Step 15)**, so every number matches the analysis. CI = 95 % bootstrap confidence interval (1,000 resamples); n = patients.

| Field | Value |
|---|---|
| Version and date | v1.1, 2026-12-03 |
| Authors and contact | Karim, Yacine, Yassin, Khaled and Mariana (AI4HC group, IE University); contact via https://github.com/marianaserranoc/ai4hc-support2-survival |
| Notebook and saved model | `AI4HC_SUPPORT2_survival.ipynb`; `artifacts/final_model.joblib` (sha256 `33d862f3c47b299c…`) |
| Data and split fingerprints | data sha256 `8ed43980742a18e1…` (Step 3); split manifest sha256 `0fff95bf902ffd72…` (Step 5) |
| Software | Python 3.11.18, scikit-learn 1.6.1, lifelines 0.30.0, scikit-survival 0.24.1 |

## 1. Model details (Transparency)

- **Model type and inputs:** logistic regression (settings {'C': 0.1}, tuned by 5-fold cross-validation on training patients) on 26 variables available on day 3: age, sex, diagnosis group, cancer status, comorbidities, diabetes, dementia, days in hospital before study entry, APACHE III acute physiology score, coma score, vital signs, blood gases, laboratory values, urine output and two daily-function scores. Missing values are filled with the training median plus a "was missing" flag, inside the pipeline. Not recalibrated (no recalibration method gave a proven improvement, Step 11)
- **Outcome and horizon:** death in hospital within 30 days of study entry (prediction made on day 3)
- **Time origin and what ends follow-up:** study entry. Discharge alive is a **competing event**: a patient discharged before day 30 is a known "no". Every stay ends in death or discharge, so there is no censoring
- **Reference model:** two cause-specific Cox models combined into a cumulative incidence (plus a Fine-Gray model), used to explain risk factors over time

*Notebook source: Steps 2, 5, 7, 8 and 10*

## 2. Intended use (Usefulness)

- **Decision supported and action triggered:** on day 3, an alert asks the palliative-care team to see the patient within 48 hours for a goals-of-care conversation. It **never** limits or withdraws treatment
- **Intended users and setting:** palliative-care consult team and attending physicians caring for seriously ill adults in acute hospitals, after local validation
- **Out-of-scope uses:** withholding or rationing treatment, ICU triage, DNR decisions, insurance decisions; patients under 18 or in the first 3 days of a stay; conditions outside the nine SUPPORT disease groups; death *after* discharge; any hospital without local validation and recalibration; using the score as the **only** route to palliative care for the groups listed in Section 5
- **Human oversight:** the palliative-care clinician reviews every alert and decides whether and how to approach the patient and family; any clinician can dismiss an alert or refer a patient who was not flagged; patients and families can decline

*Notebook source: Step 1*

## 3. Data (Security and privacy, Transparency)

- **Source:** SUPPORT2, 9,105 seriously ill adults, 5 US teaching hospitals, 1989-1994. Public and de-identified (UCI Machine Learning Repository id 880; Vanderbilt Department of Biostatistics)
- **Cohort:** 9,105 patients in the source file; died or discharged on or before day 3: 347 excluded -> **8,758 patients** in the analysis cohort
- **Split (60/20/20, one row per patient, stratified):** train 5254, validation 1752, test 1752. Test: 379 deaths in hospital by day 30 (21.6 %)
- **Known gaps:** heavy, informative missingness (patient-reported daily function 62 %, urine 53 %, glucose 49 %); few Hispanic, Asian and "other" patients; data are 30+ years old; the outcome is death *in hospital*, so patients discharged to die at home or in hospice count as "no"

*Notebook source: Steps 3, 4 and 5*

## 4. Performance on the test set (opened once) (Usefulness)

| Metric (30 days, n = 1752, 379 deaths) | Final model, value (95 % CI) | Reference |
|---|---|---|
| AUROC (ranking) | 0.847 (0.825-0.869) | APACHE III alone 0.765 (0.735-0.791); Cox CIF 0.847 (0.825-0.868) |
| AUPRC | 0.614 (0.563-0.664) | prevalence 0.216 |
| Brier score / Brier skill score | 0.121 (0.111-0.131) / 0.286 (0.236-0.333) | average-risk baseline (skill 0) |
| Calibration | mean predicted 21.8 % vs observed 21.6 %; slope 0.94 (0.84-1.06); ECE 0.019 | perfect: slope 1, ECE 0 |
| Cox model C-index (whole stay) | 0.790 (0.767-0.812) | |
| Versus human and published judgement | Doctors' own estimate AUROC 0.832 vs final model 0.833 (difference +0.001, 95 % CI -0.023 to +0.028, n = 1473); Published SUPPORT model AUROC 0.821 vs final model 0.833 (difference +0.011, 95 % CI -0.009 to +0.030, n = 1473) | ranking only; benchmarks estimate 2-month survival |

*Notebook source: Steps 10, 11 and 14*

## 5. Fairness and subgroups (Fairness)

Test set, at the locked threshold. Observed vs predicted risk; AUROC / sensitivity (share of deaths flagged). Groups with fewer than 10 deaths are **too small to judge**, never "fair".

| Subgroup | n | Deaths | Observed vs predicted | AUROC / sensitivity | Flag |
|---|---|---|---|---|---|
| sex: female | 770 | 157 | 20.4 % vs 22.3 % | 0.84 / 66 % |  |
| sex: male | 982 | 222 | 22.6 % vs 21.4 % | 0.85 / 64 % |  |
| age_band: <50 | 384 | 77 | 20.1 % vs 20.1 % | 0.88 / 65 % |  |
| age_band: 50-64 | 479 | 93 | 19.4 % vs 19.4 % | 0.84 / 57 % |  |
| age_band: 65-79 | 681 | 156 | 22.9 % vs 22.6 % | 0.83 / 67 % |  |
| age_band: 80+ | 208 | 53 | 25.5 % vs 27.7 % | 0.86 / 75 % |  |
| race: black | 300 | 75 | 25.0 % vs 21.7 % | 0.85 / 65 % | under-predicted by 3 points |
| race: white | 1364 | 285 | 20.9 % vs 21.3 % | 0.85 / 64 % |  |
| race: asian, hispanic, other, missing | 88 | 19 | each group < 10 deaths | – | too small to judge (<10 events) |
| income: $11-$25k | 304 | 62 | 20.4 % vs 18.7 % | 0.81 / 53 % |  |
| income: $25-$50k | 209 | 37 | 17.7 % vs 18.2 % | 0.89 / 68 % |  |
| income: >$50k | 119 | 23 | 19.3 % vs 21.1 % | 0.84 / 70 % |  |
| income: missing | 548 | 134 | 24.5 % vs 25.7 % | 0.86 / 72 % |  |
| income: under $11k | 572 | 123 | 21.5 % vs 21.1 % | 0.85 / 63 % |  |
| dzclass: ARF/MOSF | 838 | 237 | 28.3 % vs 29.7 % | 0.79 / 67 % |  |
| dzclass: COPD/CHF/Cirrhosis | 527 | 51 | 9.7 % vs 9.6 % | 0.86 / 39 % |  |
| dzclass: Cancer | 271 | 27 | 10.0 % vs 9.1 % | 0.82 / 41 % |  |
| dzclass: Coma | 116 | 64 | 55.2 % vs 49.5 % | 0.68 / 89 % | under-predicted; weaker ranking |
| ca: metastatic | 357 | 56 | 15.7 % vs 15.4 % | 0.84 / 57 % |  |
| ca: no | 1168 | 249 | 21.3 % vs 21.2 % | 0.84 / 62 % |  |
| ca: yes | 227 | 74 | 32.6 % vs 34.8 % | 0.83 / 82 % |  |

- **Clear gaps (sensitivity more than 15 points below the overall 65 %, at least 10 deaths):** dzclass = COPD/CHF/Cirrhosis: sensitivity 39 % (51 deaths, n = 527); dzclass = Cancer: sensitivity 41 % (27 deaths, n = 271). Their deaths are rarer and look less abnormal on day 3, so few cross a single threshold. **Mitigation:** keep criteria-based palliative referral for these groups alongside the alert, and track sensitivity by diagnosis group
- **Calibration gaps to watch:** risk is under-predicted for Black patients (25.0 % observed vs 21.7 % predicted) and coma patients (55.2 % vs 49.5 %; AUROC 0.68 within the group). Neither changes who is flagged much (sensitivity 65 % and 89 %), but both are tracked monthly (Section 8)
- **Too small to judge:** race = asian (1 death), hispanic (9), other (6), missing (3). Full table: `artifacts/test_subgroups.csv`

*Notebook source: Steps 13 and 14*

## 6. Decision threshold and workload (Safety)

- **Threshold 0.313**, locked before the test set: the agreed 0.25 produced more alerts than the capacity of 25 per 100 on validation, so it was raised to the capacity limit by the rule agreed in Step 1. The agreed trade-off allowed **up to** 3 conversations with patients who survive for every 1 with a patient who dies; at 0.313 the real ratio is about 1 to 1 (54 % of alerts are patients who die). In practice the threshold flags about the top 25 patients per 100
- **Per 100 patients on day 3 (test):** 26.1 (24.0-28.2) alerts; 14.1 (12.6-15.8) deaths flagged; 7.5 (6.4-8.8) deaths missed; sensitivity 65 %; 54 % of alerts are patients who die
- **Net benefit:** 0.086 for the model versus -0.141 for referring everyone and 0 for referring no one

*Notebook source: Steps 12 and 14*

## 7. Limitations and risks (Safety, Transparency)

- **Shortcut:** "patient-reported daily function is missing" is one of the strongest inputs. It means the patient could not be interviewed (too sick), not a biological effect. A hospital that records function differently could shift the model. Replace it with an explicit item such as "able to communicate" before deployment
- **Associations, not causes:** no input should be read as something to change. Diabetes lowers predicted risk only after adjusting for APACHE III and glucose (chronic high values inflate the score in diabetic patients) and partly because of who SUPPORT enrolled
- **Straight-line inputs:** vital signs enter as straight lines, so the model cannot show that both very low and very high temperature (or blood pressure, heart rate, sodium) are dangerous. That danger is captured through APACHE III, which scores abnormal values in both directions; read single-input effects with care
- **Day 3 only:** do not re-run this score later in the stay. On day 14 it over-predicts (26.1 % predicted vs 20.4 % observed) and ranks poorly (AUROC 0.69); a later check needs its own model and fresh measurements (`extra_landmarking.ipynb`)
- **Harms and mitigation:** missed deaths (keep other referral routes); unnecessary, possibly distressing conversations (frame alerts as offers to talk); alert fatigue (threshold tied to capacity); self-fulfilling prophecy if a score leads to less treatment (the alert never limits care); unequal coverage (Section 5)
- **Old data from one country:** care and palliative practice have changed since 1994

*Notebook source: Steps 6, 7, 9 and 14; `extra_landmarking.ipynb`*

## 8. Monitoring and maintenance (Safety)

- **Track monthly:** in-hospital death rate, case mix (diagnosis, age, APACHE III), share of missing daily-function interviews, calibration-in-the-large, alerts per 100, sensitivity by diagnosis group, sex, age band and race, and calibration in Black and coma patients
- **Triggers:** recalibrate if observed and mean predicted risk differ by more than 3 percentage points, or alerts exceed capacity, for 2 consecutive months; retrain if AUROC on recent data falls below 0.80 or practice changes (e.g. a new palliative pathway). The palliative-care clinical lead and the hospital AI governance group decide
- **Next validation step:** temporal or external validation and recalibration on recent local data, then a silent (shadow-mode) pilot before any live use

*Notebook source: Step 14*

---
Based on Mitchell et al. (2019) Model Cards for Model Reporting, Sendak et al. (2020) Model Facts labels and the CHAI Applied Model Card (2024 draft), as adapted for the AI4HC group assignment.
