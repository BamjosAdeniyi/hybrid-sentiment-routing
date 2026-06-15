# Experiment Planning

No experiments are implemented in the current phase.

Future experiment modules should read model definitions from
`configs/config.yaml` rather than hardcoding model names. The approved suite is:

| Family | Model | Planned role |
| --- | --- | --- |
| Classical | Logistic Regression | Classical baseline |
| Classical | Linear SVM | Classical baseline |
| Classical | XGBoost | Classical baseline |
| Transformer | DeBERTa-v3-large | Primary transformer/expert |
| Transformer | DistilBERT | Efficiency baseline |

The configuration provides separate extension mappings for additional
classical and transformer models. No hyperparameters, training loops,
calibration methods, routing policies, or evaluation protocols are defined by
this placeholder.
