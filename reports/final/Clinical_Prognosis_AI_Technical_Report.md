# Clinical Prognosis AI — Technical Evaluation and Gap Report

**Project status:** Research prototype  
**Evaluation snapshot:** 30 December 2026  
**Use restriction:** Research and educational use only. Not for diagnosis, triage, treatment, or patient-care decisions.

## Executive summary

The project combines a static SUPPORT2 Cox proportional-hazards model, an exploratory LSTM survival model trained on a small MIMIC-IV Demo-derived landmark cohort, and a hybrid clinical-guideline retrieval pipeline. A FastAPI service and browser dashboard expose the components.

The static CoxPH baseline achieved a test concordance index (C-index) of **0.8285** on 1,366 SUPPORT2 test records. The sequential LSTM achieved an exploratory C-index of **0.6296** on only 17 MIMIC-IV Demo test sequences (3 observed events). These results are not a head-to-head comparison because the cohorts, outcome construction, and time scales differ.

The RAG evaluation returned evidence for all five test queries and produced traceable citations for 5/5 queries. Citation traceability is not the same as semantic citation faithfulness. The preliminary manual review contains 13 “Supports” and 2 “Review” labels, but those labels have not been reviewer-verified and must not be reported as a validated faithfulness score.

A data-quality and predictor-timing investigation identified a potentially outcome-adjacent SUPPORT2 feature (`sfdm2`) and a DNR feature whose timing needs clarification. A sensitivity experiment excluding these fields is therefore required before the CoxPH score is presented as evidence of prospective prediction.

## 1. System overview

### 1.1 Components

- **Static survival model:** CoxPH trained on SUPPORT2 tabular variables.
- **Sequential survival model:** PyTorch LSTM over 24-hour sequences derived from MIMIC-IV Demo ICU observations.
- **Clinical retrieval:** Sentence-transformer dense retrieval, FAISS, BM25, Reciprocal Rank Fusion, and cross-encoder reranking.
- **Explanation layer:** Template-based, retrieval-grounded summaries with evidence passages and citations. This is not a validated clinical reasoning model.
- **API and UI:** FastAPI endpoints for CoxPH, LSTM, and clinical explanation, with an HTML/CSS/JavaScript dashboard.
- **Deployment:** Docker and Docker Compose.

### 1.2 Important separation

The CoxPH, LSTM, and RAG components have been evaluated separately. The current evidence does **not** demonstrate an end-to-end multimodal survival-plus-RAG model in which RAG changes survival predictions. Do not describe the combined system as jointly trained or jointly benchmarked.

## 2. Data and preprocessing

### 2.1 SUPPORT2

- Original records used in the project: 9,105.
- Deterministic split: 6,373 train, 1,366 validation, 1,366 test.
- Test records: 1,366; 930 observed events and 436 censored records.
- Duration unit: days (`d.time`).
- Model input: 90 encoded features in the current baseline.
- Numerical processing: training-set median imputation with missingness indicators, then standardization.
- Categorical processing: training-set most-frequent imputation and one-hot encoding.
- Split seed: `random_state=42`.

The current feature set excludes `hospdead`, `surv2m`, `surv6m`, `prg2m`, `prg6m`, `slos`, and `dnrday`, but it retains `sfdm2` and `dnr`.

### 2.2 MIMIC-IV Demo

The extracted ICU data produced 5,140 hourly records across 140 ICU stays. The landmark cohort contains 125 sequences of shape 24 × 14, with 14 observed events and 111 non-events. The LSTM test subset contains 17 sequences and 3 events. This is a very small exploratory sample and cannot support stable clinical-performance claims.

### 2.3 RAG corpus

The RAG corpus is a separate clinical-guideline text collection. MIMIC-IV Demo does not provide the clinical notes required for a notes-based RAG evaluation in this project. The guideline corpus must not be described as patient notes.

## 3. Current model results

### 3.1 CoxPH baseline

| Metric | Result |
|---|---:|
| Validation C-index | 0.8216 |
| Test C-index | 0.8285 |
| Test sample size | 1,366 |
| Test observed events | 930 |
| Test censored | 436 |

Horizon metrics previously computed using the current feature set:

| Horizon | AUROC | Complete-case Brier score |
|---|---:|---:|
| 30 days | 0.9561 | 0.0824 |
| 90 days | 0.9558 | 0.0855 |
| 180 days | 0.9091 | 0.1191 |
| 365 days | 0.8805 | 0.1406 |

The Brier scores are complete-case estimates, not IPCW-adjusted estimates. Integrated Brier Score (IBS) has not been calculated. These figures are preliminary and should be revisited after the feature-timing audit.

### 3.2 LSTM baseline

| Metric | Result |
|---|---:|
| Test C-index | 0.6296 |
| Test sample size | 17 |
| Test observed events | 3 |
| Device used | CUDA |

At 24 and 48 hours, the test cohort has zero observed events. Therefore AUROC is undefined at those horizons; do not report it as zero. At 48 hours, two records are censored before the horizon and cannot be labelled as event-free at 48 hours.

### 3.3 RAG evaluation

| Measure | Result |
|---|---:|
| Queries | 5 |
| Successful queries | 5 |
| Queries with traceable citations | 5/5 (100%) |
| Retrieved passages | 15 |
| Mean retrieval latency | 1,072.09 ms |
| Mean end-to-end latency | 978.74 ms |

The latency values were recorded in separate measurements and may be affected by warm-up/caching and measurement boundaries. The apparent end-to-end value being lower than retrieval latency means these averages should not be combined or interpreted as a controlled latency decomposition.

**Citation faithfulness:** Not yet validated. Traceability confirms that a citation points to retrieved evidence, not that the cited passage semantically supports every claim. Two of 15 preliminary manual labels were marked “Review”; none were reviewer-verified.

## 4. SUPPORT2 predictor-timing and leakage audit

### 4.1 SFD M2 finding

The observed category counts were:

| `sfdm2` category | No observed death | Death | Total |
|---|---:|---:|---:|
| `<2 mo. follow-up` | 0 | 3,123 | 3,123 |
| `Coma or Intub` | 9 | 32 | 41 |
| `SIP>=30` | 268 | 296 | 564 |
| `adl>=4 (>=5 if sur)` | 358 | 558 | 916 |
| `no(M2 and SIP pres)` | 1,673 | 1,388 | 3,061 |
| Missing | 596 | 804 | 1,400 |

All 3,123 records in the `<2 mo. follow-up` category have an observed death event. This is a strong warning that the field may encode follow-up/outcome-adjacent information. The exact definition and timing must be confirmed from the authoritative SUPPORT2 data dictionary before calling it definitive leakage. Until then, treat it as a high-priority leakage candidate and run a sensitivity analysis excluding it.

### 4.2 DNR timing

Counts: `no dnr` 5,880; `dnr after sadm` 2,956; `dnr before sadm` 239; missing 30. DNR after admission may occur after the intended prediction time. The prediction landmark must be specified, and post-landmark information must not be used as an input. Excluding `dnr` is a conservative sensitivity analysis until timing is verified.

### 4.3 Zero-valued vital signs

There are 34 original SUPPORT2 records where `meanbp`, `hrt`, and `resp` are all zero: 29 have an observed death event and 5 do not. CASE_005 is one such record. These values were present in the raw source and were not created by preprocessing. Their meaning is unverified; do not automatically recode them as missing without checking the data dictionary.

### 4.4 CASE_005 explanation

CASE_005's correct processed test row is index 1083. Its model partial hazard (106.1615639) matches the stored predicted risk score (106.1615639). The largest positive linear-predictor contributions were:

| Feature | Mapped variable | Contribution |
|---|---|---:|
| x007 | SPS | +1.444745 |
| x006 | AVTISST | +1.099452 |
| x085 | SFD M2 `<2 mo. follow-up` | +0.693649 |
| x008 | APS | +0.614083 |
| x082 | DNR after admission | +0.496467 |
| x002 | SCOMA | +0.237316 |

These are additive contributions to the CoxPH linear predictor, not causal effects. Their exponentiated sum, with the model's centering convention, corresponds to the partial hazard. The SFD M2 and DNR contributions strengthen the case for timing review.

## 5. Ten illustrative SUPPORT2 test cases

These ten anonymised records were selected from the SUPPORT2 test split (five with observed death events and five without), spread across predicted 30-day risk within each outcome group.

| Case | Disease group | Observed event | Follow-up days | 30-day predicted risk | 90-day predicted risk |
|---|---|---:|---:|---:|---:|
| CASE_001 | ARF/MOSF with Sepsis | 1 | 504 | 2.65% | 5.69% |
| CASE_002 | ARF/MOSF with Sepsis | 1 | 527 | 11.90% | 24.12% |
| CASE_003 | ARF/MOSF with Sepsis | 1 | 14 | 30.86% | 55.25% |
| CASE_004 | ARF/MOSF with Sepsis | 1 | 12 | 63.15% | 88.64% |
| CASE_005 | ARF/MOSF with Sepsis | 1 | 3 | ~100% | ~100% |
| CASE_006 | CHF | 0 | 1,825 | 1.33% | 2.88% |
| CASE_007 | COPD | 0 | 1,605 | 4.24% | 9.02% |
| CASE_008 | ARF/MOSF with Sepsis | 0 | 650 | 5.84% | 12.29% |
| CASE_009 | Lung Cancer | 0 | 590 | 9.79% | 20.12% |
| CASE_010 | CHF | 0 | 447 | 64.20% | 89.33% |

Interpretation cautions:
- CASE_001 and CASE_002 died during later follow-up, not within the 30-day horizon. They are not 30-day false negatives.
- CASE_010 had a high predicted 30-day risk but no observed death during 447 days of follow-up. It is a useful discordant example, not proof of a systematic false-positive rate.
- CASE_005's predicted probability is numerically close to 1; this is not certainty.
- The cases are examples and cannot replace cohort-level calibration or discrimination analysis.

## 6. Failure modes and limitations

1. **Potential outcome-adjacent predictors:** `sfdm2` and post-admission DNR timing may not be available at a valid prediction landmark.
2. **Small sequential cohort:** Only 17 LSTM test cases and 3 events.
3. **Cross-dataset comparability:** SUPPORT2 days and MIMIC-derived hours are different tasks/cohorts; scores are not directly comparable.
4. **Zero-event horizon evaluation:** AUROC is undefined when there are no positive events.
5. **Incomplete censoring adjustment:** Existing Brier scores are complete-case; IBS and IPCW-adjusted metrics are not available.
6. **RAG faithfulness:** Citation traceability is measured, semantic support is not yet reviewer-verified.
7. **RAG latency protocol:** Measurement boundaries and warm-up need standardization.
8. **Data quality:** Zero-valued vital signs need dictionary-based interpretation.
9. **Extreme probabilities:** Very large partial hazards can numerically saturate survival probabilities near zero.
10. **No clinical validation:** No external validation, prospective evaluation, calibration study, fairness audit, or clinical workflow evaluation has been performed.

## 7. Work still missing before final submission

### Required next technical experiment
Run the provided `scripts/run_support2_sensitivity_audit.py` in the project's Python environment. It trains three models on the same deterministic split:
- Current features (existing baseline).
- Excluding `sfdm2`.
- Excluding both `sfdm2` and `dnr`.

It saves `reports/support2_sensitivity_audit.csv` and `.json`. This is a sensitivity analysis, not a definitive correction, until variable timing is confirmed.

### Additional metrics still missing
- IPCW-adjusted time-dependent C-index.
- Integrated Brier Score (IBS).
- Properly defined 24h/48h LSTM AUROC on a larger cohort with events at those horizons.
- Reviewer-verified citation-faithfulness precision/recall with a written annotation protocol.
- Standardized latency measurements with repeated runs and warm-up policy.
- A true multimodal survival-plus-RAG ablation, if the assignment requires a joint model rather than separate components.

### Documentation still missing
- Authoritative data-dictionary citations for `sfdm2`, DNR timing, and zero-valued vital signs.
- A precise prediction landmark and feature-availability table.
- External validation and calibration plan.
- Model card describing intended use, prohibited use, training data, limitations, and monitoring.

## 8. Recommended conclusion

The prototype demonstrates an end-to-end engineering workflow for static survival modelling, sequential risk modelling, clinical guideline retrieval, API serving, and dashboard integration. The SUPPORT2 CoxPH baseline achieved a test C-index of 0.8285, while the MIMIC-IV Demo LSTM produced an exploratory C-index of 0.6296 on a very small test cohort. The hybrid RAG system returned traceable guideline citations for five evaluation queries.

These results are preliminary. The SUPPORT2 feature audit identified `sfdm2` as a high-priority outcome-adjacent predictor candidate and DNR as a timing-sensitive feature. The next step is a same-split sensitivity experiment and verification against the authoritative data dictionary. The LSTM cohort is too small for reliable performance conclusions, and RAG citation traceability is not a substitute for semantic faithfulness review. The system should remain research-only and must not be used for clinical decisions.


## 9. Completed SUPPORT2 sensitivity analysis

The three CoxPH variants were trained and evaluated using the same deterministic SUPPORT2 split (1,366 test records; 930 observed events). This makes the results comparable as a feature-ablation sensitivity experiment.

| Model variant | Features | Validation C-index | Test C-index | AUROC 30d | AUROC 90d | AUROC 180d | AUROC 365d |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current features | 90 | 0.8216 | 0.8285 | 0.9561 | 0.9558 | 0.9091 | 0.8805 |
| Exclude `sfdm2` | 85 | 0.7947 | 0.7991 | 0.9170 | 0.8953 | 0.8698 | 0.8547 |
| Exclude `sfdm2` and `dnr` | 82 | 0.7635 | 0.7580 | 0.8704 | 0.8324 | 0.8130 | 0.8039 |

At the 365-day horizon, 1,360 of 1,366 test records had known binary status; six records were censored before the horizon and excluded. At 30, 90, and 180 days, all 1,366 records had known status under the evaluation rule. These AUROCs exclude records censored before each horizon and are not IPCW-adjusted.

### Interpretation

- Excluding `sfdm2` reduced test C-index from 0.8285 to 0.7991 (a decrease of approximately 0.0294).
- Excluding both `sfdm2` and `dnr` reduced test C-index to 0.7580 (a decrease of approximately 0.0705 from the original model).
- The AUROC values also declined after these exclusions at each reported horizon.
- The observed performance drop shows that these fields contain substantial predictive information for this dataset and split. It does **not**, by itself, prove that either field is leakage. The exact field definitions and whether each value is available at the intended prediction landmark still need to be verified against the authoritative SUPPORT2 documentation.
- The `sfdm2` `<2 mo. follow-up` category is especially concerning because all 3,123 records in that category had an observed death event. This is a strong outcome-adjacent signal and must not be used in a prospective prediction claim unless the data dictionary confirms it is legitimately available at prediction time.
- DNR after admission may also be post-landmark information. Excluding it is a conservative sensitivity analysis, not a claim that DNR is intrinsically invalid.

### Recommended reporting decision

Keep the original 90-feature CoxPH result as the **reproduced baseline**, but label it as potentially affected by predictor-timing concerns. Report the 85-feature and 82-feature results as sensitivity analyses. Do not select the model with the highest C-index as the preferred prospective model until predictor availability and timing have been verified.

### Sensitivity analysis conclusion

The ablation demonstrates that `sfdm2` and `dnr` materially influence the measured performance of the SUPPORT2 CoxPH model. The results strengthen the need for a documented prediction landmark and a feature-availability audit. They do not establish causal effects or definitively prove leakage without the authoritative variable definitions and timing.

## 10. Updated remaining-work checklist

1. Verify the exact definitions and timing of `sfdm2`, `dnr`, and zero-valued vital signs from the official SUPPORT2 data dictionary.
2. Define the prediction landmark and document which predictors are available at that time.
3. Decide which feature set is valid for the intended prediction task, then rerun the final model and all metrics using that prespecified feature set.
4. Calculate IPCW-adjusted time-dependent metrics and Integrated Brier Score.
5. Expand the LSTM evaluation cohort; the current 17-patient test subset is too small for reliable conclusions.
6. Complete reviewer-verified semantic citation-faithfulness evaluation for RAG.
7. Standardize latency measurement with warm-up and repeated runs.
8. Clarify whether the assignment requires a genuinely integrated survival-plus-RAG model or permits separately evaluated components. Current results are separate component evaluations.
9. Update the README and final benchmark table with the completed sensitivity results.
10. Keep the system clearly marked as research-only and not for clinical use.
