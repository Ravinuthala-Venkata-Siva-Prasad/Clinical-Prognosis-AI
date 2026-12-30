# SUPPORT2 Data Quality Investigation

## 1. Objective

Investigate unusual numerical values in the SUPPORT2 dataset and determine whether they originate from the source data or the preprocessing pipeline.

## 2. Finding: Zero-valued vital signs

An investigation identified 34 records in the original SUPPORT2 dataset where all three measurements were zero:

- Mean blood pressure (meanbp)
- Heart rate (hrt)
- Respiratory rate (resp)

Among these records, 29 had an observed death event and 5 had no observed death event.

## 3. CASE_005 investigation

CASE_005 was found to match an original SUPPORT2 record.

Its characteristics included:

- Age: 80.27 years
- Disease group: ARF/MOSF with Sepsis
- Mean blood pressure: 0
- Heart rate: 0
- Respiratory rate: 0
- SCOMA: 44
- SPS: 91.09
- APS: 109
- Observed outcome: Death
- Follow-up duration: 3 days

The CoxPH model generated a predicted 30-day death risk of approximately 100%.

## 4. Interpretation

The zero values were present in the original dataset and were not introduced by preprocessing.

Their precise clinical or coding meaning has not been established. The preprocessing pipeline currently treats numerical zeros as valid measurements rather than missing values.

Consequently, these observations may influence model predictions and should be investigated in future data-quality experiments.

## 5. Limitations and future work

1. Verify zero-value semantics using the original dataset documentation.
2. Compare model predictions before and after a justified missing-value treatment.
3. Investigate extreme CoxPH risk scores.
4. Evaluate sensitivity to unusual and potentially invalid measurements.
5. Avoid interpreting predicted probabilities as clinical certainty.

## 6. Conclusion

This investigation demonstrates why source-data validation is essential in survival modelling. Unusual values should be traced to their original source before modifying preprocessing or interpreting individual predictions.