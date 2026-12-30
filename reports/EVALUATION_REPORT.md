# Evaluation Report - Predictive Analytics Framework for Cybercrime Complaints

Generated on 2026-12-30 by `evaluation_report.py`.
Machine-readable version: [`metrics.json`](metrics.json).

## Headline: dataset generator v1 -> v2

| Metric | v1 (uniform zones + 20% noise) | v2 (calibrated generator) | Change |
|---|---|---|---|
| Zone accuracy (hold-out) | 0.2010 | 0.7490 | **+54.8 pp** |
| Zone top-3 hit rate | 0.5850 | 0.9320 | +34.7 pp |
| Region accuracy | 0.7650 | 0.8600 | +9.5 pp |
| Random Forest accuracy | 0.1930 | 0.7130 | +52.0 pp |

![v1 vs v2 baselines](baseline_v1_vs_v2.png)

The v1 generator drew the target ATM zone with `random.choice` (uniform) and
then corrupted 20% of labels, so no complaint attributes could survive - the
zone task was capped at ~20% accuracy. The v2 generator samples the zone from
feature-dependent affinities (fraud type, time of day, amount bracket, victim
district) with a small label-noise term, which is what makes the task
learnable while staying inside the reference-calibrated marginals of the
I4C/NCRP complaint statistics cited in `dataset/dataset.py`.

## Setup

- Dataset: `dataset/jaipur_ml_ready_manual_features.csv` - 5,000 rows, 4,000 train / 1,000 test
- Split: 80/20, stratified on the zone label, `random_state=42` (same as training scripts)
- Features: Fraud_Type_Code, Victim_District_Code, Time_of_Day_Code, Amount_Bracket_Code
- Leakage columns **excluded** by policy (see `LEAKAGE_NOTES` in `atm_zone_config.py`): `Specific_ATM_Location` and `Time_to_Withdraw` would each leak the answer and are never used.
- Hold-out numbers come from the deployed artifacts `models/xgboost_atm_zone.joblib` and `models/xgboost_risk_region.joblib` - this script never retrains them.

## Stage 2 - Zone model (deployed XGBoost)

| Metric | Value |
|---|---|
| Accuracy | 0.7490 |
| Balanced accuracy | 0.7054 |
| Cohen's kappa | 0.7104 |
| MCC | 0.7110 |
| Macro F1 | 0.7065 |
| Weighted F1 | 0.7460 |
| Top-1 accuracy | 0.7490 |
| Top-3 hit rate | 0.9320 |
| Top-5 hit rate | 0.9650 |
| MRR | 0.8469 |
| ROC-AUC (OvR, macro) | 0.9378 |
| Log loss | 0.8319 |
| Brier score (lower better) | 0.3686 |

### Per-zone breakdown

| Zone | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Mansarovar | 0.805 | 0.915 | 0.856 | 199 |
| Sitapura Industrial | 0.901 | 0.830 | 0.864 | 88 |
| Vaishali Nagar | 0.827 | 0.723 | 0.771 | 119 |
| Malviya Nagar | 0.619 | 0.578 | 0.598 | 45 |
| Jhotwara | 0.583 | 0.368 | 0.452 | 38 |
| C-Scheme | 0.804 | 0.771 | 0.787 | 175 |
| Pratap Nagar | 0.732 | 0.867 | 0.794 | 60 |
| Bani Park | 0.652 | 0.631 | 0.641 | 160 |
| Jagatpura | 0.611 | 0.660 | 0.635 | 50 |
| Vidyadhar Nagar | 0.627 | 0.712 | 0.667 | 66 |

| Overall | Value |
|---|---|
| **Macro avg F1** | 0.706 |
| **Weighted avg F1** | 0.746 |

### Confusion matrix (rows = actual, cells = % of that zone)

![Zone confusion matrix](zone_confusion_matrix.png)

### Precision and recall per zone

![Per-zone precision and recall](zone_precision_recall.png)

### Feature importances

![Feature importances](zone_feature_importance.png)

### Shortlist quality

![Top-k curve](zone_topk_curve.png)

## Stage 1 - Region model (deployed XGBoost)

| Metric | Value |
|---|---|
| Accuracy | 0.8600 |
| Balanced accuracy | 0.8448 |
| Cohen's kappa | 0.7705 |
| MCC | 0.7706 |
| Macro F1 | 0.8472 |
| ROC-AUC (OvR, macro) | 0.9468 |
| Log loss | 0.3961 |
| Brier score (lower better) | 0.2093 |

### Per-region breakdown

| Region | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| West & NW Residential | 0.883 | 0.897 | 0.890 | 523 |
| South & East Industrial | 0.850 | 0.833 | 0.842 | 252 |
| Central & Outlying Mixed | 0.815 | 0.804 | 0.810 | 225 |

### Confusion matrix

![Region confusion matrix](region_confusion_matrix.png)

## Cross-validation (5-fold x 2 repeats, stratified on the zone label)

Hold-out numbers can be lucky; these come from two repeats of 5-fold CV (10
retrainings) on the full 5,000-row dataset. Folds within a repeat are
disjoint; the second repeat reuses the same rows with a different partition.
The main spread is the 10-fold std; the repeat-mean std is shown alongside it
as a coarse stability check, since it is computed from only two repeat means.

### Zone model

| Repeat | Fold | Rows | Accuracy | Macro F1 |
|---|---|---|---|---|
| 1 | 1 | 1000 | 0.7230 | 0.6741 |
| 1 | 2 | 1000 | 0.7300 | 0.6808 |
| 1 | 3 | 1000 | 0.7310 | 0.6694 |
| 1 | 4 | 1000 | 0.7420 | 0.7134 |
| 1 | 5 | 1000 | 0.7240 | 0.6816 |
| 2 | 6 | 1000 | 0.7320 | 0.6959 |
| 2 | 7 | 1000 | 0.7370 | 0.6958 |
| 2 | 8 | 1000 | 0.7290 | 0.6820 |
| 2 | 9 | 1000 | 0.7350 | 0.6907 |
| 2 | 10 | 1000 | 0.7360 | 0.6928 |
| **All folds** | **Mean +/- std** | - | **0.7319 +/- 0.0056** | **0.6877 +/- 0.0121** |
| **Across repeats** | **Std of repeat means** | - | **0.0019** | **0.0038** |

### Region model

| Repeat | Fold | Rows | Accuracy | Macro F1 |
|---|---|---|---|---|
| 1 | 1 | 1000 | 0.8470 | 0.8350 |
| 1 | 2 | 1000 | 0.8570 | 0.8459 |
| 1 | 3 | 1000 | 0.8510 | 0.8404 |
| 1 | 4 | 1000 | 0.8480 | 0.8343 |
| 1 | 5 | 1000 | 0.8420 | 0.8316 |
| 2 | 6 | 1000 | 0.8490 | 0.8358 |
| 2 | 7 | 1000 | 0.8380 | 0.8262 |
| 2 | 8 | 1000 | 0.8420 | 0.8320 |
| 2 | 9 | 1000 | 0.8630 | 0.8483 |
| 2 | 10 | 1000 | 0.8350 | 0.8246 |
| **All folds** | **Mean +/- std** | - | **0.8472 +/- 0.0081** | **0.8354 +/- 0.0073** |
| **Across repeats** | **Std of repeat means** | - | **0.0018** | **0.0020** |

## Baselines

| Baseline | Zone accuracy | Zone top-3 |
|---|---|---|
| Majority class | 0.1990 | 0.1990 |
| Uniform random | 0.1000 | 0.3000 |
| Random Forest (100 trees) | 0.7080 | 0.9140 |
| Random Forest (tuned) | 0.7130 | 0.9280 |
| XGBoost deployed (v2) | 0.7490 | 0.9320 |
| XGBoost on v1 generator | 0.2010 | 0.5850 |
| Random Forest on v1 generator | 0.1930 | n/a |

Reading: the deployed zone model beats the strongest classical baseline
(Random Forest, tuned) and sits far above chance. The gap between it and the
~0.10 uniform / ~0.20 majority floor is the value the feature engineering adds.

## Honest limitations

1. **The data is synthetic.** Generator parameters are calibrated against
   public Indian cybercrime complaint patterns, but every row is simulated;
   real deployment needs a real complaint corpus.
2. **Region stage does not currently improve the zone top-3** (it changes the
   hit rate by under a point); its value is the interpretable ~86% belt
   call for the control room, as documented in `risk_cluster_model.py`.
3. **Class imbalance remains.** The largest zone holds
   20% of the test set; the weighted variant trades ~3 points of
   accuracy for minority recall and is kept as a comparison, not shipped.
4. Both leakage columns are excluded by policy, not by accident - accuracy
   obtained from them would be meaningless.

## Reproduce

```text
py -3.13 dataset/dataset.py
py -3.13 data_preprocessing.py
py -3.13 feature_engineering.py
py -3.13 risk_cluster_model.py
py -3.13 xgboost_model.py
py -3.13 random_forest_model.py
py -3.13 evaluation_report.py
```
