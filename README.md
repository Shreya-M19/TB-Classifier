# 🩺 TB-Classifier — RNA-Seq Active vs. Latent Tuberculosis AutoML

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Shreya-M19/TB-Classifier&branch=main&mainModule=streamlit_app.py)

**TB-Classifier** is an end-to-end machine learning web application for distinguishing **Active Pulmonary Tuberculosis** from **Latent Tuberculosis Infection (LTBI)** using whole-blood host RNA-Seq gene expression signatures modeled on **NCBI GEO GSE19491** (Berry et al., *Nature*).

---

## ✨ Key Features

- **Zero-Config Startup**: Automatically verifies or trains 8 scikit-learn classifiers (`Random Forest`, `Support Vector Machine`, `Logistic Regression`, `Gradient Boosting`, `AdaBoost`, `K-Nearest Neighbors`, `Decision Tree`, `Gaussian Naive Bayes`) on first launch—immune to Python / `scikit-learn` pickle version mismatches across environments.
- **Single-Patient Transcriptomic Diagnosis**: Load **Active TB** or **Latent TB (LTBI)** patient presets and fine-tune top host-response IFN-γ biomarkers (`GBP5`, `GBP1`, `BATF2`, `FCGR1A`, `IFITM3`, `ANKRD22`, `SERPING1`, `STAT1`, `CXCL10`, `AIM2`).
- **One-Click Batch Cohort CSV Screening**: Screen the bundled 12-patient `GSE19491_sample_cohort.csv` dataset with one click or upload custom patient expression CSVs and export predictions.
- **Interactive 8-Model Benchmark**: Compare test accuracy, ROC-AUC, 5-fold cross-validation scores, and holdout confusion matrices with Plotly charts.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Connect `Shreya-M19/TB-Classifier` on [share.streamlit.io](https://share.streamlit.io)
2. Set **Main file path** to `streamlit_app.py`
3. Click **Deploy**
