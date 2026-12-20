# 🩺 Tuberculosis_classifier — Real GEO GSE19491 Blood Transcriptomic Classifier

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/Tuberculosis_classifier&branch=main&mainModule=streamlit_app.py)

**Tuberculosis_classifier** distinguishes **Active Pulmonary Tuberculosis (`PTB`)** from **Latent Tuberculosis Infection (`LTBI`)** using **real untreated human whole-blood transcriptomic profiles** from **NCBI GEO `GSE19491`** (*Berry et al., Nature 2010*) mapped via **Illumina HumanHT-12 (`GPL6947`)** to official **HGNC gene symbols**.

---

## ✨ Key Features

- **100% Real Clinical GEO Data (Zero Synthetic Samples)**:
  - **Training / CV Cohort (`data/GSE19491_PTB_vs_LTBI_train.csv.gz`)**: 138 untreated clinical patients (79 Active PTB, 59 Latent TB) across 300 differentially expressed HGNC genes (`MS4A1`, `CD19`, `CD79A`, `CD79B`, `VAMP5`, `BANK1`, `BLK`, etc.).
  - **Unseen Held-Out Clinical Evaluation Cohort (`sample_data/GSE19491_heldout_patients.csv`)**: 20 held-out `GSM` patient samples excluded prior to feature selection (**95% unseen accuracy / 0.970 ROC-AUC**).
- **8 Benchmarked Classifiers**: Support Vector Machine (`97.1%` holdout acc), Logistic Regression (`94.3%`), K-Nearest Neighbors (`94.3%`), Random Forest (`91.4%`), AdaBoost (`91.4%`), Gaussian Naive Bayes (`91.4%`), Gradient Boosting (`85.7%`), and Decision Tree (`82.9%`).
- **Real `GSM` Patient Inspector & Batch Cohort Screening**: Inspect individual unseen clinical patients, perturb top HGNC biomarker intensities, or screen custom patient CSVs.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
