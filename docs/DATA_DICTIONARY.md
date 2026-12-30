# Data and outcome definitions

## SUPPORT2
- `death`: all-cause death indicator.
- `d.time`: follow-up duration in days.
- `hospdead`: hospital mortality indicator; excluded from all-cause mortality predictors.
- Derived prognosis variables such as `surv2m`, `surv6m`, `prg2m`, `prg6m` are excluded to reduce target leakage.
- `slos` and `dnrday` are excluded because they may encode post-baseline information.

## MIMIC-IV Demo
Selected chart item IDs (verify against the local `d_items.csv.gz`):
- 220045: Heart Rate
- 220179: Non-invasive systolic BP
- 220180: Non-invasive diastolic BP
- 220181: Non-invasive mean BP
- 220210: Respiratory Rate
- 223762: Temperature Celsius
- 223761: Temperature Fahrenheit
- 228232: PAR-Oxygen saturation (candidate; validate the actual observed values and units)

The MIMIC sequence target is hospital mortality after a 24-hour landmark. It is not equivalent to SUPPORT2 all-cause follow-up.
