# CASE_005: CoxPH Explainability Analysis

## Prediction verification

The CoxPH model's partial hazard prediction was 106.1615639, matching the previously recorded prediction of 106.1615639.

The predicted 30-day death risk was approximately 100%. The observed SUPPORT2 outcome was death after three days.

## Feature contribution analysis

The largest positive contributions to the model's linear predictor were:

| Feature | Clinical variable | Contribution |
|---|---|---:|
| x007 | SPS | +1.444745 |
| x006 | AVTISST | +1.099452 |
| x085 | SFD M2 category | +0.693649 |
| x008 | APS | +0.614083 |
| x082 | DNR after admission | +0.496467 |
| x002 | SCOMA | +0.237316 |

These contributions are calculated as the product of each standardized or encoded feature value and its fitted CoxPH coefficient.

## Interpretation

SPS, AVTISST, APS and the SFD M2 category contributed substantially to the model's linear predictor for this record.

The model's output is a statistical risk estimate, not a clinical diagnosis or certainty of death.

The SFD M2 variable requires additional investigation to establish its precise definition and timing relative to prediction.

## Limitations

1. Feature contributions represent model behaviour, not causal effects.
2. The prediction is based on the SUPPORT2 dataset and its preprocessing assumptions.
3. Extreme risk scores require additional numerical and data-quality investigation.
4. Zero-valued vital signs were present in the original dataset.
5. This individual example does not establish model calibration or clinical validity.

## Conclusion

The feature contribution analysis verified the CASE_005 prediction and identified the strongest contributors to its CoxPH linear predictor. It also highlighted the importance of investigating potentially influential clinical and follow-up variables.