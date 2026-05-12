# Kappa Analysis

- Cohen's kappa: 0.583
- Interpretation: Moderate agreement - usable for monitoring
- Sample size: 10 manually calibrated labels

## Root Cause Notes
Kappa is slightly below the 0.60 target because the local fallback judge uses lightweight lexical signals.
A production judge should use rubric examples, stronger model-based judging, and a larger calibration set.