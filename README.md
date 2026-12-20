# 🩺 TB-Classifier — Real NCBI GEO `GSE19491` Host Blood Microarray Classifier

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/TB-Classifier&branch=main&mainModule=streamlit_app.py)
[![CI](https://github.com/Shreya-M19/TB-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreya-M19/TB-Classifier/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TB-Classifier (`v2.0`)** distinguishes **Active Pulmonary Tuberculosis (`PTB`)** from **Latent Tuberculosis Infection (`LTBI`)** using **untreated human whole-blood Illumina HumanHT-12 v3 (`GPL6947`) microarray transcriptomic profiles** from **NCBI GEO `GSE19491`** (*Berry et al., Nature 2010*) mapped to official **HGNC gene symbols**.

---

## ✨ Key Engineering & Scientific Features

- **100% Real Clinical GEO Microarray Data (`158` Untreated Patients, Zero Synthetic Samples)**:
  - **Discovery / Cross-Validation Cohort (`data/GSE19491_PTB_vs_LTBI_train.csv.gz`)**: `138` untreated clinical patients (`79` Active PTB, `59` Latent TB) across `300` differentially expressed HGNC genes (`GBP5`, `VAMP5`, `GSDMD`, `MS4A1`, `CD19`, `CD79A`, `CD79B`, `BANK1`, `BLK`).
  - **Unseen Held-Out Clinical Evaluation Cohort (`sample_data/GSE19491_heldout_patients.csv`)**: `20` held-out `GSM` patient samples (`10` PTB / `10` LTBI) excluded prior to feature selection (**95.0% unseen accuracy / 0.970 ROC-AUC**).
- **Leak-Free `scikit-learn` Pipelines (`tb_classifier/engine.py`)**:
  - Wraps `StandardScaler()` inside every `Pipeline` so feature standardization is fit **strictly within each training fold** during 5-fold Stratified Cross-Validation—eliminating validation-fold scaling leakage.
- **8 Benchmarked Classifiers with Full Clinical Metrics**:
  - Evaluates **Support Vector Machine**, **Logistic Regression**, **Random Forest**, **K-Nearest Neighbors**, **AdaBoost**, **Gaussian Naive Bayes**, **Gradient Boosting**, and **Decision Tree** across Holdout Accuracy, Balanced Accuracy, Sensitivity, Specificity, ROC-AUC, PR-AUC, interactive multi-model ROC curves, and 5-fold Stratified CV.
- **Per-Patient Biomarker Attribution & Session-Isolated Re-Training**:
  - Visualizes each `GSM` patient's transcriptomic z-score shifts relative to the Latent TB reference cohort, and isolates custom split/seed re-training inside `st.session_state` so concurrent users never overwrite shared disk artifacts.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Run Unit & Pipeline Leakage Tests

```bash
python -m unittest discover -s tests -v
```

---

## ⚠️ Disclaimer

Intended strictly for **academic bioinformatics research and educational demonstrations**—not for clinical diagnosis or patient management.
