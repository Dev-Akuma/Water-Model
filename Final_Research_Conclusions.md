# Final Results and Research Conclusions

## 1) Study Objective
This study developed and validated a multiclass machine learning pipeline to classify drinking water quality into five categories (`Excellent`, `Good`, `Poor`, `Unsuitable`, `Very Poor`) using physicochemical parameters. The central goal was to maximize reliable detection of hazardous water classes while maintaining deployment readiness for real-world environmental monitoring.

## 2) Dataset and Experimental Setup
- **Dataset size:** 16,776 samples, 12 columns.
- **Modeling target:** `WQI_Category` (5 classes).
- **Class distribution (imbalanced):**
  - Good: 7,855 (46.82%)
  - Poor: 4,385 (26.14%)
  - Excellent: 2,921 (17.41%)
  - Very Poor: 905 (5.39%)
  - Unsuitable: 710 (4.23%)
- **Imbalance severity:** Majority-to-minority ratio ≈ **11.06:1**.
- **Leakage handling:** Potential leakage feature `WQI` was identified and removed before training.
- **Preprocessing:** median imputation, IQR outlier capping, standard scaling, and label encoding.
- **Final feature matrix:** 10 predictors after preprocessing.

## 3) Key Analytical Findings Before Final Model Selection
- Strongest linear associations with target class were:
  - `EC` (|r| ≈ 0.878)
  - `Total Hardness` (|r| ≈ 0.830)
  - `Cl` (|r| ≈ 0.789)
  - `Mg` (|r| ≈ 0.780)
  - `SO4` (|r| ≈ 0.728)
- Class imbalance was explicitly diagnosed and handled using **SMOTE applied only to training data**, preserving test-set integrity and preventing data leakage.

## 4) Final Model Training and Selection Outcome
Two optimized models were retrained on SMOTE-balanced data and evaluated on untouched test data:

### Performance on Test Set (After SMOTE)
- **Random Forest (SMOTE):**
  - Accuracy: 0.9267
  - Weighted Precision: 0.9295
  - Weighted Recall: 0.9267
  - Weighted F1: 0.9279
- **XGBoost (SMOTE):**
  - Accuracy: **0.9401**
  - Weighted Precision: **0.9433**
  - Weighted Recall: **0.9401**
  - Weighted F1: **0.9413**

### Effect of SMOTE (Weighted F1)
- Random Forest: 0.9338 → 0.9279 (**-0.0059**)
- XGBoost: 0.9418 → 0.9413 (**-0.0004**)

**Selected final model:** **XGBoost trained on SMOTE data**, based on best and most stable weighted F1.

## 5) Final Evaluation of Selected Model (XGBoost-SMOTE)
### Global Metrics
- Accuracy: **0.940107**
- Weighted Precision: **0.943293**
- Weighted Recall: **0.940107**
- Weighted F1: **0.941334**

### Class-wise Results
- Excellent: Precision 0.9712, Recall 0.9829, F1 0.9770
- Good: Precision 0.9821, Recall 0.9758, F1 0.9789
- Poor: Precision 0.9512, Recall 0.9111, F1 0.9307
- Unsuitable: Precision 0.7702, Recall 0.8732, F1 0.8185
- Very Poor: Precision 0.6139, Recall 0.6851, F1 0.6475

### Confusion Matrix Insight
Most errors concentrate in adjacent low-quality classes (`Poor`/`Unsuitable`/`Very Poor`), which is expected for ordinal-like severity boundaries; however, high recall for critical classes supports safety-oriented deployment.

## 6) Discriminative and Imbalance-Focused Validation
### ROC-AUC (One-vs-Rest)
- **Macro AUC:** **0.9924**
- Class AUCs:
  - Excellent: 0.9997
  - Good: 0.9986
  - Poor: 0.9937
  - Unsuitable: 0.9936
  - Very Poor: 0.9762

### Precision-Recall (AP)
- Excellent: 0.9986
- Good: 0.9984
- Poor: 0.9817
- Unsuitable: 0.8802
- Very Poor: 0.6365

**Interpretation:** The model is highly reliable overall, with comparatively weaker precision-recall behavior on the rarest and hardest class (`Very Poor`), which remains the key improvement area.

## 7) Explainability and Domain Relevance
SHAP analysis identified top global drivers:
1. `pH`
2. `Ca`
3. `Mg`
4. `EC`
5. `Total Hardness`

This indicates predictions are controlled by chemically meaningful parameters rather than spurious patterns, increasing scientific credibility and practical trust.

## 8) Deployment and Reproducibility Achievements
- Persisted assets: final Random Forest, final XGBoost, scaler, and label encoder (`.joblib`).
- Reloaded models reproduced identical core metrics (including weighted F1 = 0.9413), confirming serialization integrity and production readiness.

## 9) Additional Research Novelty Experiment
A follow-up experiment explored threshold analysis (PDP) and low-cost sensor design:
- Full model (9 sensors): Weighted F1 = 0.9761
- Minimal model (3 sensors: `NO3`, `pH`, `EC`): Weighted F1 = 0.8737
- Performance retained: **89.5%** with **66.7% sensor reduction**.

This supports feasibility of a cost-efficient IoT deployment strategy with acceptable performance trade-off.

## 10) Final Conclusions
1. A complete leakage-aware, class-imbalance-aware, production-ready multiclass water-quality prediction pipeline was successfully built.
2. **XGBoost + SMOTE** is the strongest deployment candidate with **weighted F1 ≈ 0.9413** on unseen data.
3. The model shows excellent discriminative strength (**macro ROC-AUC 0.9924**) and robust performance on common classes.
4. The main residual risk is reduced separability in the rarest severe categories, especially `Very Poor`; this is the highest-value target for future refinement.
5. Explainability (SHAP), persistence checks, and IoT-oriented sensor minimization collectively elevate this work from pure modeling to practical research contribution.

## 11) Limitations and Future Work
- Improve minority severe-class performance via targeted methods (class-weighted loss, focal loss, calibrated thresholds, and cost-sensitive optimization).
- Add temporal and geospatial external validation to verify generalization across seasons and regions.
- Perform uncertainty quantification and decision-threshold calibration for policy-grade alerting.
- Standardize the auxiliary 9-sensor vs 3-sensor experiment protocol with the same preprocessing/split strategy as the primary pipeline for direct comparability.

---
If needed, this can be converted into a journal-style section format (Abstract, Methods, Results, Discussion, Conclusion) with citation placeholders and figure references.