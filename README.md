# Customer Churn Prediction Pipeline
### Statistical Machine Learning Lab — Project Milestone 3

**Author:** Divyanshi Singh  
**Enrollment Number:** S25CSEU0530  
**Course:** Statistical Machine Learning Lab (AI/ML)  
**UN SDG Alignment:** SDG 8: Decent Work and Economic Growth (Target 8.2)

---

## 📌 Project Overview & Central Hypothesis

Conventional customer churn prediction pipelines maximize overall classification accuracy on historical records, frequently masking severe class imbalance (~73.5% retained vs ~26.5% churned). This project empirically investigates whether a gradient-boosted ensemble trained on **SMOTE-balanced** customer data attains superior minority-class **Recall** and **out-of-distribution stability** compared to a conventional linear baseline of matched compute budget, without compromising ROC-AUC:

$$\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^*(x) = 1 \mid y = 1\}] \gg \mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^{\text{base}}(x) = 1 \mid y = 1\}]$$

### Key Empirical Findings:
1. **Generalization Gap ($\Delta_{\text{gen}}$):** **`+0.1241`**
   - Out-of-distribution (OOD) testing on customers with held-out tenure ranges ($\ge 60$ months vs training on $\le 48$ months) demonstrates that XGBoost degrades far less than Logistic Regression ($0.5727$ vs $0.6968$).
2. **Recall Frontier under SMOTE:**
   - Logistic Regression: **74.33%** (ROC-AUC: 0.8354)
   - Random Forest: **74.33%** (ROC-AUC: 0.8408)
   - XGBoost: **74.06%** (ROC-AUC: 0.8345)
   - Compared to unmitigated imbalanced baselines (~54% Recall), SMOTE elevates minority churn detection by **~20 percentage points**.
3. **Primary Churn Drivers:** Month-to-month contracts, short tenure (<12 months), and Fiber optic service without Tech Support.

---

## 🏗️ Project Architecture

```
div/
├── data/
│   └── Telco-Customer-Churn.csv    # Benchmark dataset (7,043 rows, 21 columns)
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Section 4.1 & 4.2: ID removal & TotalCharges coercion
│   ├── eda.py                      # Section 3: Univariate, bivariate, correlation analysis
│   ├── preprocessor.py             # Section 4.3 & 4.4: Encoding, scaling, stratified/OOD split
│   ├── class_balancer.py           # Section 5: SMOTE & Random Oversampling
│   ├── models.py                   # Section 6: Logistic Regression, Random Forest, XGBoost
│   └── evaluate.py                 # Section 7 & 10: Metrics, Confusion Matrix, Generalization Gap
├── models/                         # Serialized joblib models & preprocessor artifacts
├── reports/
│   ├── figures/                    # High-resolution plots (EDA, ROC curves, CM, Feature Importance)
│   ├── eda_summary.json            # Quantitative findings from EDA
│   ├── evaluation_metrics.json     # Machine-readable test metrics
│   └── model_evaluation_report.md  # Formal Technical Evaluation Report
├── tests/
│   └── test_pipeline.py            # Automated pytest suite
├── app.py                          # Section 8: Interactive Streamlit deployment
├── main.py                         # Complete end-to-end pipeline runner
├── requirements.txt                # Project dependencies
└── pm2_divyanshi.pdf               # Project synopsis specification
```

---

## ⚡ Lightweight & RAM-Optimized Design

To prevent system memory saturation on standard hardware:
- All estimators are configured with single-core workers (`n_jobs=1`), eliminating multithreading forks.
- In-memory data footprint is strictly managed with streaming file operations and explicit garbage collection.
- Peak RAM consumption remains under **~100 MB**.

---

## 🚀 Quickstart Guide

The Vite/React frontend calls `api.py`, which loads the included model artifacts. See [`VITE_SETUP.md`](VITE_SETUP.md) for the complete setup.

### 1. Install frontend dependencies
Requires Node.js 20.19+ (or 22.12+) and Python 3.10+.
```bash
npm install
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the model API
In one terminal, from the project directory:
```bash
python api.py
```

### 3. Start the Vite frontend
In a second terminal, from the same directory:
```bash
npm run dev
```
Open the URL Vite prints, usually `http://localhost:5173`.

To regenerate model artifacts and reports, run `python main.py`. The legacy Streamlit entry point remains available with `streamlit run app.py`.

---

## 🎯 UN Sustainable Development Goal (SDG) Alignment
**SDG 8: Decent Work and Economic Growth (Target 8.2)**
- Proactively identifies customer dissatisfaction to maintain business revenue stability.
- Safeguards enterprise viability and employment by mitigating costly involuntary churn.
- Encourages data-driven operational efficiency across subscription business models.
