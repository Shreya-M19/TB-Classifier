#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tuberculosis_classifier — Real GEO GSE19491 Host Blood Transcriptomic Classifier
Trains and benchmarks 8 ML classifiers on real untreated Active Pulmonary TB vs. Latent TB
patient microarray profiles from NCBI GEO GSE19491 (Berry et al., Nature 2010).
"""

import json
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Tuberculosis_classifier — Real GEO GSE19491",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")
TRAIN_COHORT_PATH = os.path.join(DATA_DIR, "GSE19491_PTB_vs_LTBI_train.csv.gz")
HELDOUT_COHORT_PATH = os.path.join(SAMPLE_DIR, "GSE19491_heldout_patients.csv")
BIOMARKER_META_PATH = os.path.join(DATA_DIR, "GSE19491_top_biomarkers.json")

os.makedirs(MODELS_DIR, exist_ok=True)

st.markdown("""
<style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e40af 60%, #0d9488 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px -10px rgba(15, 23, 42, 0.35);
    }
    .hero-box h1 { color: #ffffff !important; margin: 0 0 0.35rem 0; font-size: 2rem; }
    .hero-box p { color: #ccfbf1 !important; margin: 0; font-size: 1rem; }
    .best-card {
        padding: 1.2rem 1.4rem;
        border-radius: 14px;
        border-left: 6px solid #0d9488;
        background-color: #f0fdfa;
        color: #0f172a !important;
        margin-bottom: 1rem;
    }
    .best-card h3, .best-card p { color: #0f172a !important; margin: 0.25rem 0; }
</style>
""", unsafe_allow_html=True)


def load_biomarker_descriptions():
    if os.path.exists(BIOMARKER_META_PATH):
        with open(BIOMARKER_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


class RealGEOAutoML:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.models_dir = MODELS_DIR

    def load_real_gse19491_cohort(self):
        """Load the real untreated NCBI GEO GSE19491 blood transcriptomic training cohort."""
        df = pd.read_csv(TRAIN_COHORT_PATH)
        meta_cols = ["Sample_ID", "Diagnosis", "Label", "Gender"]
        gene_cols = [c for c in df.columns if c not in meta_cols]
        X = df[gene_cols].values.astype(np.float64)
        y = df["Label"].values.astype(int)
        return df, X, y, gene_cols

    def load_heldout_patients(self):
        """Load the 20 unseen held-out clinical GSM patient samples from GSE19491."""
        return pd.read_csv(HELDOUT_COHORT_PATH)

    def initialize_models(self):
        self.models = {
            "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
            "Support Vector Machine": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
            "Logistic Regression": LogisticRegression(C=0.5, random_state=42, max_iter=1000),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
            "AdaBoost": AdaBoostClassifier(n_estimators=80, random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Gaussian Naive Bayes": GaussianNB(),
        }
        return self.models

    def train_all_models(self, X, y, gene_cols, test_size=0.25, seed=42, show_ui=False):
        progress_bar = st.progress(0) if show_ui else None
        status_text = st.empty() if show_ui else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        self.feature_names = list(gene_cols)

        # Compute real log2 fold-change direction (Active PTB mean - Latent TB mean) per gene
        gene_means_active = X_train[y_train == 1].mean(axis=0)
        gene_means_latent = X_train[y_train == 0].mean(axis=0)
        gene_log2fc = {
            g: round(float(gene_means_active[i] - gene_means_latent[i]), 3)
            for i, g in enumerate(self.feature_names)
        }

        best_key = (-1.0, -1.0)
        best_model_name = None
        self.results = {}
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        for i, (name, model) in enumerate(self.models.items()):
            if status_text:
                status_text.text(f"Training {name} on real GSE19491 patients ({i+1}/{len(self.models)})...")
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            acc = float(accuracy_score(y_test, y_pred))
            auc = float(roc_auc_score(y_test, y_prob))
            cm = confusion_matrix(y_test, y_pred).tolist()
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf)

            self.results[name] = {
                "model": model,
                "accuracy": acc,
                "roc_auc": auc,
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std()),
                "confusion_matrix": cm,
            }
            self.save_model(name, model, acc, auc)

            cand_key = (round(acc, 4), round(auc, 4))
            if cand_key > best_key:
                best_key = cand_key
                best_model_name = name

            if progress_bar:
                progress_bar.progress((i + 1) / len(self.models))

        if status_text:
            status_text.text("All 8 ML models trained on real NCBI GEO GSE19491 expression profiles.")

        metadata = {
            "dataset_id": "GSE19491_real_v2",
            "n_train_total": int(X.shape[0]),
            "n_active": int((y == 1).sum()),
            "n_latent": int((y == 0).sum()),
            "scaler": self.scaler,
            "best_model_name": best_model_name,
            "best_accuracy": best_key[0],
            "feature_names": self.feature_names,
            "gene_log2fc": gene_log2fc,
            "all_results": self.results,
            "models_trained": list(self.models.keys()),
        }
        with open(os.path.join(self.models_dir, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)
        return best_model_name, best_key[0]

    def save_model(self, model_name, model, accuracy, roc_auc=0.0):
        filename = os.path.join(self.models_dir, f"{model_name.replace(' ', '_').lower()}_model.pkl")
        with open(filename, "wb") as f:
            pickle.dump({
                "model": model,
                "model_name": model_name,
                "accuracy": accuracy,
                "roc_auc": roc_auc,
                "feature_names": self.feature_names,
            }, f)

    def load_saved_models(self):
        metadata_path = os.path.join(self.models_dir, "metadata.pkl")
        if not os.path.exists(metadata_path):
            return None, None
        try:
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)
            if metadata.get("dataset_id") != "GSE19491_real_v2":
                return None, None
            loaded_models = {}
            for model_name in metadata["models_trained"]:
                filename = os.path.join(self.models_dir, f"{model_name.replace(' ', '_').lower()}_model.pkl")
                with open(filename, "rb") as f:
                    loaded_models[model_name] = pickle.load(f)
            test_vec = pd.DataFrame([[0.0] * len(metadata["feature_names"])], columns=metadata["feature_names"])
            scaled = metadata["scaler"].transform(test_vec)
            _ = next(iter(loaded_models.values()))["model"].predict_proba(scaled)
            return loaded_models, metadata
        except Exception:
            return None, None

    def ensure_ready(self):
        loaded, meta = self.load_saved_models()
        if loaded is None or meta is None:
            _, X, y, gene_cols = self.load_real_gse19491_cohort()
            self.initialize_models()
            self.train_all_models(X, y, gene_cols, show_ui=False)
            loaded, meta = self.load_saved_models()
        return loaded, meta

    def predict_from_row_or_vector(self, model_name, feature_mapping_or_list):
        loaded, metadata = self.ensure_ready()
        model_data = loaded.get(model_name)
        if not model_data:
            return None
        fnames = metadata["feature_names"]
        if isinstance(feature_mapping_or_list, dict):
            vec = [float(feature_mapping_or_list.get(g, 0.0)) for g in fnames]
        else:
            vec = list(feature_mapping_or_list)[:len(fnames)]
            if len(vec) < len(fnames):
                vec.extend([0.0] * (len(fnames) - len(vec)))

        features_df = pd.DataFrame([vec], columns=fnames)
        features_scaled = metadata["scaler"].transform(features_df)
        prediction = int(model_data["model"].predict(features_scaled)[0])
        probability = model_data["model"].predict_proba(features_scaled)[0]

        diagnosis = "Active Pulmonary Tuberculosis" if prediction == 1 else "Latent Tuberculosis Infection (LTBI)"
        confidence = float(probability[1] if prediction == 1 else probability[0])
        return {
            "diagnosis": diagnosis,
            "pred_label": prediction,
            "confidence": confidence,
            "probabilities": {
                "active_tb": float(probability[1]),
                "latent_tb": float(probability[0]),
            },
            "model_used": model_name,
            "model_accuracy": float(model_data["accuracy"]),
            "model_auc": float(model_data.get("roc_auc", 0.0)),
        }


@st.cache_resource
def get_automl():
    engine = RealGEOAutoML()
    engine.ensure_ready()
    return engine


automl = get_automl()


def display_prediction_result(result, title_prefix="", ground_truth=None):
    is_active = result["pred_label"] == 1
    header = f"{title_prefix} — " if title_prefix else ""
    gt_str = f" | Clinical Reference: **{ground_truth}**" if ground_truth else ""
    msg = (
        f"**{header}{result['diagnosis']}**{gt_str}  \n"
        f"Confidence: **{result['confidence']*100:.1f}%** | "
        f"Classifier: **{result['model_used']}** (Holdout Acc: {result['model_accuracy']*100:.1f}%, ROC-AUC: {result['model_auc']:.3f})"
    )
    if is_active:
        st.error("🔴 " + msg)
    else:
        st.success("🟢 " + msg)

    fig = go.Figure(go.Bar(
        x=[result["probabilities"]["active_tb"], result["probabilities"]["latent_tb"]],
        y=["Active PTB", "Latent TB"],
        orientation="h",
        marker_color=["#ef4444", "#10b981"],
        text=[f"{result['probabilities']['active_tb']*100:.1f}%", f"{result['probabilities']['latent_tb']*100:.1f}%"],
        textposition="auto",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 1], title="Predicted Posterior Probability"),
        height=165,
        margin=dict(l=20, r=20, t=10, b=25),
    )
    st.plotly_chart(fig, use_container_width=True)


def show_overview():
    _, metadata = automl.ensure_ready()
    bio_desc = load_biomarker_descriptions()
    best_name = metadata["best_model_name"]
    best_auc = metadata["all_results"][best_name]["roc_auc"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Real Clinical Training Cohort", f"{metadata['n_train_total']} Patients", f"{metadata['n_active']} PTB / {metadata['n_latent']} LTBI")
    c2.metric("Unseen Held-Out Test Cohort", "20 Patients", "10 PTB / 10 LTBI (GSM IDs)")
    c3.metric("Top Holdout Accuracy", f"{metadata['best_accuracy']*100:.1f}%", best_name)
    c4.metric("Top ROC-AUC", f"{best_auc:.3f}", "300 Real HGNC Genes")

    st.markdown("""
    ### Real NCBI GEO GSE19491 Blood Transcriptomic Pipeline
    Every model in **Tuberculosis_classifier** is trained directly on **real untreated whole-blood microarray expression profiles** from **NCBI GEO `GSE19491`** (*Berry et al., Nature 2010*) mapped via **Illumina HumanHT-12 (`GPL6947`)** to official **HGNC human gene symbols**—with zero synthetic or simulated expression values.

    - **Discovery / Training Cohort (`data/GSE19491_PTB_vs_LTBI_train.csv.gz`)**: 138 untreated baseline clinical patients (79 Active Pulmonary TB, 59 Latent TB), 300 differentially expressed HGNC genes selected strictly on training folds.
    - **Unseen Clinical Evaluation Cohort (`sample_data/GSE19491_heldout_patients.csv`)**: 20 held-out real GEO `GSM` patients excluded prior to feature selection and model fitting.
    """)

    st.subheader("Top 15 Real Differentially Expressed Genes in GSE19491")
    top15 = metadata["feature_names"][:15]
    fc_map = metadata.get("gene_log2fc", {})
    rows = []
    for g in top15:
        fc = fc_map.get(g, 0.0)
        rows.append({
            "HGNC Gene": g,
            "Gene Title (GPL6947)": bio_desc.get(g, g),
            "Mean Δ log2 (Active PTB − LTBI)": f"{fc:+.3f}",
            "Regulation in Active PTB": "↑ Upregulated" if fc > 0 else "↓ Downregulated (Lymphoid/B-cell)",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def make_predictions():
    st.header("🔮 Real Patient & Cohort Tuberculosis Classification")
    loaded_models, metadata = automl.ensure_ready()
    heldout_df = automl.load_heldout_patients()
    bio_desc = load_biomarker_descriptions()

    col_m1, col_m2 = st.columns([1.4, 1])
    with col_m1:
        default_idx = list(loaded_models.keys()).index(metadata["best_model_name"])
        selected_model = st.selectbox("Select Trained Classifier", list(loaded_models.keys()), index=default_idx)
    with col_m2:
        minfo = metadata["all_results"][selected_model]
        st.info(
            f"**{selected_model}**  \n"
            f"Holdout Accuracy: **{minfo['accuracy']*100:.1f}%** | ROC-AUC: **{minfo['roc_auc']:.3f}**"
        )

    tab_single, tab_csv = st.tabs([
        "🧬 Real Held-Out GSM Patient Inspector",
        "📂 Batch Clinical Cohort CSV Screening"
    ])

    with tab_single:
        patient_options = [
            f"{row['Sample_ID']} ({row['Clinical_Group']} — {row['Gender']})"
            for _, row in heldout_df.iterrows()
        ]
        chosen_label = st.selectbox("Select Real Unseen GEO GSE19491 Patient (`GSM` Accession)", patient_options)
        chosen_idx = patient_options.index(chosen_label)
        patient_row = heldout_df.iloc[chosen_idx]

        st.caption("Adjust the top 10 real HGNC transcriptomic biomarkers (`log2` Illumina intensity) to test sensitivity:")
        top10_genes = metadata["feature_names"][:10]
        cols = st.columns(2)
        edited_values = {g: float(patient_row[g]) for g in metadata["feature_names"]}

        for i, gene in enumerate(top10_genes):
            base_val = float(patient_row[gene])
            desc = bio_desc.get(gene, gene)
            with cols[i % 2]:
                edited_values[gene] = st.slider(
                    f"{gene} — {desc[:38]}",
                    min_value=max(2.0, round(base_val - 4.0, 1)),
                    max_value=min(16.5, round(base_val + 4.0, 1)),
                    value=round(base_val, 2),
                    step=0.05,
                    key=f"gsm_{patient_row['Sample_ID']}_{gene}"
                )

        if st.button("🩺 Classify Real Patient Expression Profile", type="primary", use_container_width=True):
            res = automl.predict_from_row_or_vector(selected_model, edited_values)
            if res:
                display_prediction_result(
                    res,
                    title_prefix=str(patient_row["Sample_ID"]),
                    ground_truth=str(patient_row["Clinical_Group"])
                )

    with tab_csv:
        c_demo, c_dl = st.columns([1.4, 1])
        with c_demo:
            run_heldout = st.button(
                "🚀 Evaluate All 20 Unseen Held-Out GSE19491 Clinical Patients",
                type="primary",
                use_container_width=True
            )
        with c_dl:
            with open(HELDOUT_COHORT_PATH, "rb") as fh:
                st.download_button(
                    "⬇ Download Held-Out 20-Patient CSV",
                    data=fh.read(),
                    file_name="GSE19491_heldout_patients.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        uploaded_file = st.file_uploader("Or upload a custom RNA-Seq / Microarray expression CSV", type=["csv"])

        df_eval = None
        if run_heldout:
            df_eval = heldout_df.copy()
            st.success(f"Loaded 20 unseen GEO `GSE19491` clinical samples ({len(df_eval)} patients × 300 real HGNC genes).")
        elif uploaded_file is not None:
            df_eval = pd.read_csv(uploaded_file)
            st.success(f"Uploaded CSV ({len(df_eval)} rows × {len(df_eval.columns)} columns).")

        if df_eval is not None:
            if run_heldout or st.button("🔮 Run Batch Classification", type="primary"):
                fnames = metadata["feature_names"]
                has_named_genes = sum(g in df_eval.columns for g in fnames) >= 50
                numeric_cols = df_eval.select_dtypes(include=[np.number]).columns.tolist()

                out_rows = []
                correct = 0
                has_gt = "Clinical_Group" in df_eval.columns

                for idx, row in df_eval.iterrows():
                    if has_named_genes:
                        feat_input = {g: float(row[g]) if g in row and pd.notna(row[g]) else 0.0 for g in fnames}
                    else:
                        feat_input = [float(row[c]) if pd.notna(row[c]) else 0.0 for c in numeric_cols]
                    pred = automl.predict_from_row_or_vector(selected_model, feat_input)
                    sid = str(row["Sample_ID"]) if "Sample_ID" in df_eval.columns else f"Sample_{idx+1:02d}"
                    entry = {
                        "Sample_ID": sid,
                        "Predicted Diagnosis": pred["diagnosis"],
                        "Confidence": f"{pred['confidence']*100:.1f}%",
                        "Active PTB Prob": round(pred["probabilities"]["active_tb"], 3),
                        "Latent TB Prob": round(pred["probabilities"]["latent_tb"], 3),
                    }
                    if has_gt:
                        gt = str(row["Clinical_Group"])
                        entry["True Clinical Group"] = gt
                        is_match = ("Active" in gt and pred["pred_label"] == 1) or ("Latent" in gt and pred["pred_label"] == 0)
                        entry["Match"] = "✓ Correct" if is_match else "✗ Mismatch"
                        correct += int(is_match)
                    out_rows.append(entry)

                res_df = pd.DataFrame(out_rows)
                active_cnt = sum("Active" in r["Predicted Diagnosis"] for r in out_rows)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Patients Screened", len(out_rows))
                m2.metric("Predicted Active PTB", active_cnt)
                m3.metric("Predicted Latent TB", len(out_rows) - active_cnt)
                if has_gt:
                    m4.metric("Unseen Cohort Accuracy", f"{100.0 * correct / len(out_rows):.1f}%", f"{correct}/{len(out_rows)} GSM matches")

                st.dataframe(res_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇ Export Clinical Predictions (CSV)",
                    data=res_df.to_csv(index=False),
                    file_name="GSE19491_predictions.csv",
                    mime="text/csv"
                )


def model_comparison():
    st.header("📊 8-Model Benchmark on Real GEO GSE19491 Cohort")
    _, metadata = automl.ensure_ready()

    rows = []
    for name, r in metadata["all_results"].items():
        rows.append({
            "Model": name,
            "Holdout Accuracy": r["accuracy"],
            "ROC-AUC": r["roc_auc"],
            "5-Fold Stratified CV Mean": r["cv_mean"],
            "5-Fold CV Std": r["cv_std"],
        })
    df_comp = pd.DataFrame(rows).sort_values(["ROC-AUC", "Holdout Accuracy"], ascending=False)

    best_name = metadata["best_model_name"]
    best_res = metadata["all_results"][best_name]
    st.markdown(f"""
    <div class="best-card">
        <h3>🏆 Top Performing Classifier on Real GSE19491 Data: {best_name}</h3>
        <p><b>Holdout Accuracy:</b> {best_res['accuracy']*100:.1f}% &nbsp;|&nbsp;
           <b>ROC-AUC:</b> {best_res['roc_auc']:.3f} &nbsp;|&nbsp;
           <b>5-Fold Stratified CV:</b> {best_res['cv_mean']*100:.1f}% &plusmn; {best_res['cv_std']*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        df_comp.style.format({
            "Holdout Accuracy": "{:.3f}",
            "ROC-AUC": "{:.3f}",
            "5-Fold Stratified CV Mean": "{:.3f}",
            "5-Fold CV Std": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_acc = px.bar(
            df_comp.sort_values("ROC-AUC"),
            x="ROC-AUC", y="Model", orientation="h",
            color="Holdout Accuracy", color_continuous_scale="Tealgrn",
            title="ROC-AUC & Holdout Accuracy (Real GSE19491 Cohort)",
            range_x=[0.5, 1.02]
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with c2:
        selected_cm_model = st.selectbox("Inspect Holdout Confusion Matrix", df_comp["Model"].tolist())
        cm = np.array(metadata["all_results"][selected_cm_model]["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Pred: Latent TB", "Pred: Active PTB"],
            y=["True: Latent TB", "True: Active PTB"],
            color_continuous_scale="Blues",
            title=f"Holdout Confusion Matrix — {selected_cm_model}"
        )
        st.plotly_chart(fig_cm, use_container_width=True)


def train_models():
    st.header("🤖 Re-Train on Real GEO GSE19491 Transcriptomic Matrix")
    df_real, X, y, gene_cols = automl.load_real_gse19491_cohort()
    st.info(
        f"Loaded `{os.path.basename(TRAIN_COHORT_PATH)}`: **{len(df_real)} real untreated patient blood samples** "
        f"({int((y==1).sum())} Active PTB, {int((y==0).sum())} Latent TB) × **{len(gene_cols)} HGNC genes**."
    )

    c1, c2 = st.columns(2)
    with c1:
        test_frac = st.slider("Holdout Test Split Fraction", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    with c2:
        seed = st.number_input("Stratified Split Seed", min_value=1, max_value=9999, value=42)

    if st.button("🚀 Re-Train & Cross-Validate All 8 Classifiers", type="primary"):
        automl.initialize_models()
        best_model, best_acc = automl.train_all_models(
            X, y, gene_cols, test_size=float(test_frac), seed=int(seed), show_ui=True
        )
        st.success(f"Completed! Best Classifier: **{best_model}** (Holdout Accuracy: {best_acc*100:.1f}%)")


def main():
    st.markdown("""
    <div class="hero-box">
        <h1>🩺 Tuberculosis_classifier — Real GEO GSE19491 Transcriptomics</h1>
        <p>Active Pulmonary TB vs. Latent TB Infection (LTBI) classification trained on 158 real human blood transcriptomic samples (Berry et al., Nature 2010).</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.title("🩺 Tuberculosis_classifier")
    st.sidebar.caption("Real NCBI GEO GSE19491 Cohort")
    app_mode = st.sidebar.radio(
        "Navigation",
        ["🔮 Make Predictions", "📊 Model Comparison", "🤖 Re-Train Models", "🏠 Cohort Overview"]
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**100% Real Clinical Data:** Trained on 138 untreated GEO `GSE19491` blood samples across 300 real HGNC genes, "
        "with 20 unseen held-out `GSM` patients for live evaluation."
    )

    if app_mode == "🏠 Cohort Overview":
        show_overview()
    elif app_mode == "🔮 Make Predictions":
        make_predictions()
    elif app_mode == "📊 Model Comparison":
        model_comparison()
    elif app_mode == "🤖 Re-Train Models":
        train_models()


if __name__ == "__main__":
    main()
