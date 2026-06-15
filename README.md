# Hybrid Sentiment Routing

Confidence-aware hybrid sentiment analysis using classical machine learning and
transformer models.

## Current Scope

The implemented repository scope is Phase 1: dataset acquisition, freezing, and
inventory generation. Model training, calibration, routing, evaluation, and
statistical testing are not implemented yet.

## Approved Model Suite

### Classical Models

1. Logistic Regression
2. Linear SVM
3. XGBoost

### Transformer Models

1. DeBERTa-v3-large (`microsoft/deberta-v3-large`) as the primary
   transformer/expert model
2. DistilBERT (`distilbert-base-uncased`) as the efficiency baseline

Model identities and roles are declared in `configs/config.yaml`. The
configuration separates classical and transformer registries and includes
empty extension mappings so future models can be added without changing the
dataset acquisition code.

Hyperparameters, training procedures, confidence measures, and routing rules
remain intentionally unspecified until their respective research phases are
approved.

## Phase 1 Entry Points

- `src/data/download_datasets.py`: downloads and freezes configured datasets.
- `notebooks/01_dataset_inventory.ipynb`: audits local frozen datasets and
  generates inventory statistics.
- `configs/config.yaml`: stores the reproducibility seed, dataset registry, and
  approved future model registry.
