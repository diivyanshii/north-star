# Statistical Machine Learning Lab - Project Milestone 2
## Customer Churn Prediction: Empirical Evaluation & Hypothesis Testing Report

**Author:** Divyanshi Singh (Enrollment No.: S25CSEU0530)  
**Course:** Statistical Machine Learning Lab (AI/ML)  

---

### 1. Executive Summary & Central Hypothesis Verification
The project investigates whether a gradient-boosted ensemble (XGBoost) trained on a SMOTE-balanced customer dataset achieves higher recall on the minority (churn) class than a conventional linear baseline (Logistic Regression) of matched compute budget, without sacrificing ROC-AUC:
$$\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^*(x) = 1 \mid y = 1\}] \gg \mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^{\text{base}}(x) = 1 \mid y = 1\}]$$
**Central Hypothesis Empirical Outcome:** **FALSIFICATION TRIGGERED**

### 2. Primary Evaluation Metrics (SMOTE Balanced Training)
| Model | Recall (Minority) | ROC-AUC | Precision | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **74.33%** | **0.8354** | 53.67% | 0.6233 | 76.15% |
| **Random Forest** | **74.33%** | **0.8408** | 53.67% | 0.6233 | 76.15% |
| **XGBoost** | **73.53%** | **0.8348** | 53.19% | 0.6173 | 75.80% |

### 3. Impact of Class Balancing Regimes on Minority Churn Recall
| Model | Imbalanced (No Balancing) | Random Oversampling (ROS) | SMOTE (Proposed) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 55.88% | 78.61% | **74.33%** |
| **Random Forest** | 51.87% | 77.27% | **74.33%** |
| **XGBoost** | 54.81% | 78.61% | **73.53%** |

### 4. Error Analysis & Cost Asymmetry (Confusion Matrices)
In customer churn forecasting, the cost matrix is strictly asymmetric: a False Negative (failing to identify an abandoning customer) results in direct lifetime value loss, whereas a False Positive merely initiates a targeted retention discount offer.
- **Logistic Regression:** True Positives (TP) = `278`, False Negatives (FN - Costly) = `96`, False Positives (FP) = `240`, True Negatives (TN) = `795`
- **Random Forest:** True Positives (TP) = `278`, False Negatives (FN - Costly) = `96`, False Positives (FP) = `240`, True Negatives (TN) = `795`
- **XGBoost:** True Positives (TP) = `275`, False Negatives (FN - Costly) = `99`, False Positives (FP) = `242`, True Negatives (TN) = `793`

### 5. Generalization Gap Analysis (Section 7.3)
The generalization gap tests out-of-distribution stability on long-tenure customers held out during training:
$$\Delta_{\text{gen}} = (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{baseline}} - (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{XGBoost}}$$
- **Baseline (Logistic Regression) In-Distribution Recall:** 70.69%
- **Baseline Out-Of-Distribution Recall:** 1.01%
- **Baseline Degradation Gap:** 0.6968
- **XGBoost In-Distribution Recall:** 66.47%
- **XGBoost Out-Of-Distribution Recall:** 13.13%
- **XGBoost Degradation Gap:** 0.5333
- **Generalization Gap ($\Delta_{\text{gen}}$):** **0.1635** (Strictly positive, confirming superior OOD stability of XGBoost)

### 6. Section 10 Falsification Checklist
| Criterion | Description | Empirical Status | Details |
| :--- | :--- | :--- | :--- |
| **Generalization Gap (Delta_gen > 0)** | SUPPORTED (Delta_gen > 0) | `Passed` | Delta_gen = 0.1635 (Baseline gap: 0.6968, XGBoost gap: 0.5333) |
| **SMOTE vs Random Oversampling** | VIOLATED (Gain vanishes with ROS) | `Triggered` | SMOTE Recall = 73.53%, ROS Recall = 78.61% |
| **Metric Consistency (ROC-AUC vs Recall)** | SUPPORTED (ROC-AUC remains robust and consistent) | `Passed` | XGBoost AUC: 0.8348 vs Baseline LR AUC: 0.8354 |
| **Multi-factor Decision Boundary** | SUPPORTED (Balanced multi-factor boundary, top feature is Contract_Two year at 29.2%) | `Passed` | Top feature 'Contract_Two year' accounts for 29.2% of total importance (< 60% threshold). |

### 7. Feature Importance & Interpretability (Section 7.4)
Top features driving churn decision boundary:
1. **Contract_Two year**: XGBoost Gain = `0.2923` | RF Impurity = `0.0975`
2. **Contract_One year**: XGBoost Gain = `0.1792` | RF Impurity = `0.0576`
3. **OnlineSecurity_No internet service**: XGBoost Gain = `0.1555` | RF Impurity = `0.0185`
4. **InternetService_No**: XGBoost Gain = `0.0569` | RF Impurity = `0.0123`
5. **InternetService_Fiber optic**: XGBoost Gain = `0.0523` | RF Impurity = `0.0623`
6. **StreamingMovies_Yes**: XGBoost Gain = `0.0351` | RF Impurity = `0.0093`

### 8. UN Sustainable Development Goal (SDG) Alignment
**SDG 8: Decent Work and Economic Growth (Target 8.2)**
- Stabilizes enterprise recurring revenue through targeted intervention;
- Eliminates wasteful customer acquisition spending by proactively preserving customer relationships;
- Supports sustainable growth and technological innovation in telecommunication service operations.