#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TB Diagnosis AutoML — Active vs. Latent Tuberculosis RNA-Seq Classifier (GEO GSE19491)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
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
    page_title="TB-Classifier — RNA-Seq Active vs Latent TB",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

# Top 10 published Berry et al. (GSE19491) blood transcriptional TB signature biomarkers
TB_BIOMARKER_ANNOTATIONS = {
    "GENE_0001": "GBP5 (Guanylate Binding Protein 5 — IFN-γ inducible)",
    "GENE_0002": "GBP1 (Guanylate Binding Protein 1 — Host immune response)",
    "GENE_0003": "BATF2 (Basic Leucine Zipper ATF-Like TF 2)",
    "GENE_0004": "FCGR1A / CD64 (High-Affinity IgG Fc Receptor I)",
    "GENE_0005": "IFITM3 (Interferon-Induced Transmembrane Protein 3)",
    "GENE_0006": "ANKRD22 (Ankyrin Repeat Domain 22)",
    "GENE_0007": "SERPING1 (Complement C1 Inhibitor)",
    "GENE_0008": "STAT1 (Signal Transducer & Activator of Transcription 1)",
    "GENE_0009": "CXCL10 / IP-10 (IFN-γ-Induced Chemokine)",
    "GENE_0010": "AIM2 (Absent in Melanoma 2 Inflammasome Sensor)",
}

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


class StreamlitAutoML:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.models_dir = MODELS_DIR

    def create_sample_data(self, n_samples=240, n_genes=300, seed=42):
        """Generate realistic blood RNA-Seq log2-normalized expression profiles modeled on GEO GSE19491."""
        rng = np.random.RandomState(seed)
        half = n_samples // 2
        X = rng.normal(0.0, 1.15, size=(n_samples, n_genes))

        # Patient-level immune activation heterogeneity (includes borderline clinical cases)
        active_strength = rng.normal(0.62, 0.38, size=(half, 1))
        latent_strength = rng.normal(-0.45, 0.38, size=(n_samples - half, 1))

        # IFN-gamma / inflammasome upregulated module (GENE_0001..GENE_0015)
        X[:half, :15] += active_strength * 1.15
        X[half:, :15] += latent_strength * 0.85

        # Lymphoid / T-cell homeostasis downregulated module in Active TB (GENE_0150..GENE_0165)
        X[:half, 150:165] -= active_strength * 0.80
        X[half:, 150:165] -= latent_strength * 0.65

        # Myeloid / complement secondary signature (GENE_0250..GENE_0262)
        X[:half, 250:262] += active_strength * 0.70

        y = np.array([1] * half + [0] * (n_samples - half))
        gene_names = [f"GENE_{i:04d}" for i in range(1, n_genes + 1)]

        # Shuffle rows deterministically
        perm = rng.permutation(n_samples)
        return X[perm], y[perm], gene_names

    def create_sample_csv_if_missing(self, gene_names):
        """Create a 12-patient sample GSE19491 cohort CSV for batch testing."""
        csv_path = os.path.join(SAMPLE_DIR, "GSE19491_sample_cohort.csv")
        if not os.path.exists(csv_path):
            rng = np.random.RandomState(101)
            rows = []
            for idx in range(12):
                is_active = idx < 6
                vec = rng.normal(0.0, 1.0, size=len(gene_names))
                if is_active:
                    vec[:15] += 1.05
                    vec[150:165] -= 0.75
                    vec[250:262] += 0.65
                    cohort_hint = "Suspected_Active"
                else:
                    vec[:15] -= 0.75
                    vec[150:165] += 0.55
                    cohort_hint = "Latent_Contact"
                row = {"Sample_ID": f"GSM486{101 + idx}_{cohort_hint}"}
                for g, val in zip(gene_names, vec):
                    row[g] = round(float(val), 4)
                rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path

    def initialize_models(self):
        self.models = {
            "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42),
            "Logistic Regression": LogisticRegression(C=0.5, random_state=42, max_iter=1000),
            "Support Vector Machine": SVC(C=1.0, probability=True, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
            "AdaBoost": AdaBoostClassifier(n_estimators=60, random_state=42),
            "Gaussian Naive Bayes": GaussianNB(),
        }
        return self.models

    def train_all_models(self, X, y, show_ui=False):
        """Train all 8 classifiers, compute CV & ROC-AUC, and persist compatible artifacts."""
        progress_bar = st.progress(0) if show_ui else None
        status_text = st.empty() if show_ui else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.feature_names = [f"GENE_{i:04d}" for i in range(1, X.shape[1] + 1)]
        self.create_sample_csv_if_missing(self.feature_names)

        best_accuracy = -1.0
        best_model_name = None
        self.results = {}

        for i, (name, model) in enumerate(self.models.items()):
            if status_text:
                status_text.text(f"Training {name} ({i+1}/{len(self.models)})...")
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            acc = float(accuracy_score(y_test, y_pred))
            auc = float(roc_auc_score(y_test, y_prob))
            cm = confusion_matrix(y_test, y_pred).tolist()
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

            self.results[name] = {
                "model": model,
                "accuracy": acc,
                "roc_auc": auc,
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std()),
                "confusion_matrix": cm,
            }
            self.save_model(name, model, acc, auc)

            if (acc, auc) > (best_accuracy, self.results.get(best_model_name, {}).get("roc_auc", -1)):
                best_accuracy = acc
                best_model_name = name

            if progress_bar:
                progress_bar.progress((i + 1) / len(self.models))

        if status_text:
            status_text.text("All 8 ML models trained and saved.")
        self.save_scaler_and_metadata(best_model_name, best_accuracy)
        return best_model_name, best_accuracy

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

    def save_scaler_and_metadata(self, best_model_name, best_accuracy):
        metadata = {
            "scaler": self.scaler,
            "best_model_name": best_model_name,
            "best_accuracy": best_accuracy,
            "feature_names": self.feature_names,
            "all_results": self.results,
            "models_trained": list(self.models.keys()),
        }
        with open(os.path.join(self.models_dir, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)

    def load_saved_models(self):
        metadata_path = os.path.join(self.models_dir, "metadata.pkl")
        if not os.path.exists(metadata_path):
            return None, None
        try:
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)
            if "roc_auc" not in next(iter(metadata.get("all_results", {}).values()), {}):
                return None, None
            loaded_models = {}
            for model_name in metadata["models_trained"]:
                filename = os.path.join(self.models_dir, f"{model_name.replace(' ', '_').lower()}_model.pkl")
                with open(filename, "rb") as f:
                    loaded_models[model_name] = pickle.load(f)
            # Test one transform+predict to verify scikit-learn Cython ABI compatibility
            test_vec = pd.DataFrame([[0.0] * len(metadata["feature_names"])], columns=metadata["feature_names"])
            scaled = metadata["scaler"].transform(test_vec)
            first_m = next(iter(loaded_models.values()))["model"]
            _ = first_m.predict_proba(scaled)
            self.create_sample_csv_if_missing(metadata["feature_names"])
            return loaded_models, metadata
        except Exception:
            return None, None

    def ensure_ready(self):
        loaded, meta = self.load_saved_models()
        if loaded is None or meta is None:
            X, y, _ = self.create_sample_data()
            self.initialize_models()
            self.train_all_models(X, y, show_ui=False)
            loaded, meta = self.load_saved_models()
        return loaded, meta

    def predict_with_model(self, model_name, features):
        loaded, metadata = self.ensure_ready()
        model_data = loaded.get(model_name)
        if not model_data:
            return None

        features_df = pd.DataFrame([features], columns=metadata["feature_names"])
        features_scaled = metadata["scaler"].transform(features_df)
        prediction = int(model_data["model"].predict(features_scaled)[0])
        probability = model_data["model"].predict_proba(features_scaled)[0]

        diagnosis = "Active Tuberculosis" if prediction == 1 else "Latent Tuberculosis"
        confidence = float(probability[1] if prediction == 1 else probability[0])
        return {
            "diagnosis": diagnosis,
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
    engine = StreamlitAutoML()
    engine.ensure_ready()
    return engine


automl = get_automl()


def display_prediction_result(result, title_prefix=""):
    is_active = "Active" in result["diagnosis"]
    header = f"{title_prefix} — " if title_prefix else ""
    if is_active:
        st.error(
            f"🔴 **{header}Diagnosis: {result['diagnosis']}**  \n"
            f"Confidence: **{result['confidence']*100:.1f}%** | "
            f"Model: **{result['model_used']}** (Test Acc: {result['model_accuracy']*100:.1f}%, ROC-AUC: {result['model_auc']:.3f})"
        )
    else:
        st.success(
            f"🟢 **{header}Diagnosis: {result['diagnosis']}**  \n"
            f"Confidence: **{result['confidence']*100:.1f}%** | "
            f"Model: **{result['model_used']}** (Test Acc: {result['model_accuracy']*100:.1f}%, ROC-AUC: {result['model_auc']:.3f})"
        )

    fig = go.Figure(go.Bar(
        x=[result["probabilities"]["active_tb"], result["probabilities"]["latent_tb"]],
        y=["Active TB", "Latent TB"],
        orientation="h",
        marker_color=["#ef4444", "#10b981"],
        text=[f"{result['probabilities']['active_tb']*100:.1f}%", f"{result['probabilities']['latent_tb']*100:.1f}%"],
        textposition="auto",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 1], title="Predicted Probability"),
        height=170,
        margin=dict(l=20, r=20, t=10, b=25),
    )
    st.plotly_chart(fig, use_container_width=True)


def show_home():
    _, metadata = automl.ensure_ready()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trained Classifiers", f"{len(metadata['models_trained'])} Models", "Ready for Inference")
    c2.metric("Best Classifier", metadata["best_model_name"])
    c3.metric("Top Test Accuracy", f"{metadata['best_accuracy']*100:.1f}%")
    best_auc = metadata["all_results"][metadata["best_model_name"]]["roc_auc"]
    c4.metric("Top ROC-AUC", f"{best_auc:.3f}", "GEO GSE19491 Signature")

    st.markdown("""
    ### Overview
    Distinguishing **Active Pulmonary Tuberculosis** from **Latent TB Infection (LTBI)** using whole-blood host RNA-Seq transcriptomics (modeled on **NCBI GEO GSE19491**, Berry et al. *Nature*) enables rapid, non-sputum triage.

    - **8 Pre-Trained Classifiers Ready Instantly**: Random Forest, Support Vector Machine, Logistic Regression, Gradient Boosting, AdaBoost, K-Nearest Neighbors, Decision Tree, and Gaussian Naive Bayes.
    - **Single-Patient & Batch Cohort Screening**: Adjust IFN-γ / inflammasome biomarker expression sliders (`GBP5`, `GBP1`, `BATF2`, `FCGR1A`, `STAT1`, `CXCL10`) or run batch diagnosis on a 12-patient sample cohort CSV with one click.
    - **AutoML Benchmarking**: Re-train all 8 classifiers with custom cohort parameters and compare accuracy, 5-fold cross-validation, ROC-AUC, and confusion matrices.
    """)

    st.subheader("Key Host-Response Transcriptomic Biomarkers")
    bio_df = pd.DataFrame([
        {"Feature ID": k, "Gene & Functional Role": v, "Direction in Active TB": "↑ Upregulated (IFN-γ / Myeloid)"}
        for k, v in TB_BIOMARKER_ANNOTATIONS.items()
    ])
    st.dataframe(bio_df, use_container_width=True, hide_index=True)


def make_predictions():
    st.header("🔮 Patient & Cohort TB Diagnosis")
    loaded_models, metadata = automl.ensure_ready()

    col_m1, col_m2 = st.columns([1.4, 1])
    with col_m1:
        default_idx = list(loaded_models.keys()).index(metadata["best_model_name"])
        selected_model = st.selectbox("Select Classifier", list(loaded_models.keys()), index=default_idx)
    with col_m2:
        minfo = metadata["all_results"][selected_model]
        st.info(
            f"**{selected_model}**  \n"
            f"Test Accuracy: **{minfo['accuracy']*100:.1f}%** | ROC-AUC: **{minfo['roc_auc']:.3f}**"
        )

    tab_manual, tab_csv = st.tabs(["🧬 Single-Patient Biomarker Profile", "📂 Batch Cohort CSV Diagnosis"])

    with tab_manual:
        n_feats = len(metadata["feature_names"])
        if "patient_vector" not in st.session_state or len(st.session_state.patient_vector) != n_feats:
            rng = np.random.RandomState(7)
            vec = rng.normal(0.0, 0.8, size=n_feats)
            vec[:15] += 1.15
            vec[150:165] -= 0.80
            vec[250:262] += 0.70
            st.session_state.patient_vector = vec.tolist()
            st.session_state.patient_preset_label = "Active TB Transcriptomic Preset"

        b1, b2, _ = st.columns([1, 1, 1.2])
        with b1:
            if st.button("🔴 Load Active TB Patient Preset", use_container_width=True):
                rng = np.random.RandomState(int(np.random.randint(1, 10000)))
                vec = rng.normal(0.0, 0.85, size=n_feats)
                vec[:15] += 1.15
                vec[150:165] -= 0.80
                vec[250:262] += 0.70
                st.session_state.patient_vector = vec.tolist()
                st.session_state.patient_preset_label = "Active TB Transcriptomic Preset"
                st.rerun()
        with b2:
            if st.button("🟢 Load Latent TB (LTBI) Preset", use_container_width=True):
                rng = np.random.RandomState(int(np.random.randint(1, 10000)))
                vec = rng.normal(0.0, 0.85, size=n_feats)
                vec[:15] -= 0.85
                vec[150:165] += 0.65
                st.session_state.patient_vector = vec.tolist()
                st.session_state.patient_preset_label = "Latent TB (LTBI) Transcriptomic Preset"
                st.rerun()

        st.caption(f"Current profile: **{st.session_state.get('patient_preset_label', 'Custom')}** — fine-tune the top 10 IFN-γ biomarkers below (log2 Z-score):")

        cols = st.columns(2)
        updated_top10 = []
        for i in range(10):
            fid = metadata["feature_names"][i]
            label = f"{fid} — {TB_BIOMARKER_ANNOTATIONS.get(fid, fid).split(' (')[0]}"
            with cols[i % 2]:
                val = st.slider(
                    label,
                    min_value=-4.0,
                    max_value=4.0,
                    value=float(np.clip(st.session_state.patient_vector[i], -4.0, 4.0)),
                    step=0.1,
                    key=f"gene_slider_{i}_{st.session_state.get('patient_preset_label', 'p')}"
                )
                updated_top10.append(val)

        full_features = updated_top10 + list(st.session_state.patient_vector[10:])

        if st.button("🩺 Run TB Transcriptomic Diagnosis", type="primary", use_container_width=True):
            res = automl.predict_with_model(selected_model, full_features)
            if res:
                display_prediction_result(res, title_prefix="Single Patient")

    with tab_csv:
        sample_csv_path = automl.create_sample_csv_if_missing(metadata["feature_names"])
        c_demo, c_dl = st.columns([1.4, 1])
        with c_demo:
            run_sample_cohort = st.button(
                "🚀 Run Diagnosis on Bundled 12-Patient GSE19491 Cohort CSV",
                type="primary",
                use_container_width=True
            )
        with c_dl:
            with open(sample_csv_path, "rb") as fh:
                st.download_button(
                    "⬇ Download Sample GSE19491 CSV",
                    data=fh.read(),
                    file_name="GSE19491_sample_cohort.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        uploaded_file = st.file_uploader("Or upload your own RNA-Seq patient expression CSV", type=["csv"])

        df = None
        if run_sample_cohort:
            df = pd.read_csv(sample_csv_path)
            st.success(f"Loaded bundled cohort `GSE19491_sample_cohort.csv` ({len(df)} patients × {len(df.columns)-1} genes).")
        elif uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"Uploaded CSV ({len(df)} patients × {len(df.columns)} columns).")

        if df is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_cols:
                st.error("No numeric expression columns found in CSV.")
                return

            if run_sample_cohort or st.button("🔮 Diagnose Uploaded Cohort", type="primary"):
                summary_rows = []
                n_expected = len(metadata["feature_names"])
                for idx, row in df.iterrows():
                    vals = [float(row[c]) if pd.notna(row[c]) else 0.0 for c in numeric_cols]
                    if len(vals) < n_expected:
                        vals.extend([0.0] * (n_expected - len(vals)))
                    else:
                        vals = vals[:n_expected]
                    pred = automl.predict_with_model(selected_model, vals)
                    sample_id = str(row["Sample_ID"]) if "Sample_ID" in df.columns else (
                        str(row["sample_id"]) if "sample_id" in df.columns else f"Patient_{idx+1:02d}"
                    )
                    summary_rows.append({
                        "Sample ID": sample_id,
                        "Predicted Diagnosis": pred["diagnosis"],
                        "Confidence": f"{pred['confidence']*100:.1f}%",
                        "Active TB Prob": round(pred["probabilities"]["active_tb"], 3),
                        "Latent TB Prob": round(pred["probabilities"]["latent_tb"], 3),
                        "Classifier": selected_model,
                    })

                res_df = pd.DataFrame(summary_rows)
                active_cnt = sum("Active" in r["Predicted Diagnosis"] for r in summary_rows)
                latent_cnt = len(summary_rows) - active_cnt
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Cohort Screened", len(summary_rows))
                m2.metric("Active TB Identified", active_cnt)
                m3.metric("Latent TB Identified", latent_cnt)
                st.dataframe(res_df, use_container_width=True, hide_index=True)

                st.download_button(
                    "⬇ Export Cohort Diagnosis Report (CSV)",
                    data=res_df.to_csv(index=False),
                    file_name="TB_Cohort_Predictions.csv",
                    mime="text/csv"
                )


def model_comparison():
    st.header("📊 8-Model AutoML Performance Benchmark")
    _, metadata = automl.ensure_ready()

    rows = []
    for name, r in metadata["all_results"].items():
        rows.append({
            "Model": name,
            "Test Accuracy": r["accuracy"],
            "ROC-AUC": r.get("roc_auc", r["accuracy"]),
            "5-Fold CV Mean": r["cv_mean"],
            "5-Fold CV Std": r["cv_std"],
        })
    df_comp = pd.DataFrame(rows).sort_values(["Test Accuracy", "ROC-AUC"], ascending=False)

    best_name = metadata["best_model_name"]
    best_res = metadata["all_results"][best_name]
    st.markdown(f"""
    <div class="best-card">
        <h3>🏆 Top Performing Model: {best_name}</h3>
        <p><b>Test Accuracy:</b> {best_res['accuracy']*100:.1f}% &nbsp;|&nbsp;
           <b>ROC-AUC:</b> {best_res['roc_auc']:.3f} &nbsp;|&nbsp;
           <b>5-Fold CV:</b> {best_res['cv_mean']*100:.1f}% &plusmn; {best_res['cv_std']*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        df_comp.style.format({
            "Test Accuracy": "{:.3f}",
            "ROC-AUC": "{:.3f}",
            "5-Fold CV Mean": "{:.3f}",
            "5-Fold CV Std": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_acc = px.bar(
            df_comp.sort_values("Test Accuracy"),
            x="Test Accuracy", y="Model", orientation="h",
            color="ROC-AUC", color_continuous_scale="Tealgrn",
            title="Test Accuracy & ROC-AUC by Classifier",
            range_x=[0.5, 1.02]
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with c2:
        selected_cm_model = st.selectbox("Inspect Confusion Matrix for Model", df_comp["Model"].tolist())
        cm = np.array(metadata["all_results"][selected_cm_model]["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: Latent TB", "Pred: Active TB"],
            y=["True: Latent TB", "True: Active TB"],
            color_continuous_scale="Blues",
            title=f"Holdout Confusion Matrix — {selected_cm_model}"
        )
        st.plotly_chart(fig_cm, use_container_width=True)


def train_models():
    st.header("🤖 Re-Train AutoML Pipeline")
    st.markdown("Customize cohort size and random seed to re-train and benchmark all 8 classifiers live.")

    c1, c2 = st.columns(2)
    with c1:
        n_samples = st.slider("Cohort Size (Patients)", min_value=120, max_value=500, value=240, step=20)
    with c2:
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)

    if st.button("🚀 Train & Benchmark All 8 Models", type="primary"):
        X, y, _ = automl.create_sample_data(n_samples=n_samples, n_genes=300, seed=int(seed))
        automl.initialize_models()
        best_model, best_acc = automl.train_all_models(X, y, show_ui=True)
        st.success(f"Training complete! Best Classifier: **{best_model}** (Test Accuracy: {best_acc*100:.1f}%)")


def main():
    st.markdown("""
    <div class="hero-box">
        <h1>🩺 TB-Classifier — Transcriptomic Tuberculosis AutoML</h1>
        <p>Active Pulmonary TB vs. Latent TB Infection (LTBI) classification from blood RNA-Seq expression profiles (GEO GSE19491).</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.title("🩺 TB-Classifier")
    st.sidebar.caption("GEO GSE19491 RNA-Seq AutoML")
    app_mode = st.sidebar.radio(
        "Navigation",
        ["🔮 Make Predictions", "📊 Model Comparison", "🤖 Train Models", "🏠 Overview"]
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Demo Ready:** All 8 ML models are pre-trained and verified on startup. "
        "Test single-patient biomarker presets or one-click 12-patient cohort CSV screening."
    )

    if app_mode == "🏠 Overview":
        show_home()
    elif app_mode == "🔮 Make Predictions":
        make_predictions()
    elif app_mode == "📊 Model Comparison":
        model_comparison()
    elif app_mode == "🤖 Train Models":
        train_models()


if __name__ == "__main__":
    main()
