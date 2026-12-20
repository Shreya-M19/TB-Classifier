#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TB-Classifier — Real NCBI GEO GSE19491 Host Blood Microarray Transcriptomic Classifier
Benchmarks 8 leak-free scikit-learn Pipelines on untreated Active Pulmonary TB (PTB) vs.
Latent TB Infection (LTBI) whole-blood profiles (Berry et al., Nature 2010; Illumina HumanHT-12 v3 GPL6947).
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tb_classifier import (
    GEOTranscriptomicAutoML,
    HELDOUT_COHORT_PATH,
    TRAIN_COHORT_PATH,
    load_biomarker_descriptions,
)


@st.cache_resource
def get_baseline_bundle() -> dict:
    """Train and cache the canonical seed=42 leak-free 8-pipeline benchmark once in memory."""
    engine = GEOTranscriptomicAutoML()
    return engine.train_benchmark_bundle(test_size=0.25, seed=42)


def get_active_bundle() -> dict:
    """Return user's session-isolated retrained bundle if present, else the canonical baseline."""
    if "custom_automl_bundle" in st.session_state and st.session_state["custom_automl_bundle"] is not None:
        return st.session_state["custom_automl_bundle"]
    return get_baseline_bundle()


def inject_styles() -> None:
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


def display_prediction_result(result: dict, bio_desc: dict, title_prefix: str = "", ground_truth: str | None = None) -> None:
    is_active = result["pred_label"] == 1
    header = f"{title_prefix} — " if title_prefix else ""
    gt_str = f" | Clinical Reference: **{ground_truth}**" if ground_truth else ""
    msg = (
        f"**{header}{result['diagnosis']}**{gt_str}  \n"
        f"Confidence: **{result['confidence']*100:.1f}%** | "
        f"Pipeline: **{result['model_used']}** (Holdout Acc: {result['model_accuracy']*100:.1f}%, ROC-AUC: {result['model_auc']:.3f})"
    )
    if is_active:
        st.error("🔴 " + msg)
    else:
        st.success("🟢 " + msg)

    c_prob, c_bio = st.columns([1, 1.35])
    with c_prob:
        fig = go.Figure(go.Bar(
            x=[result["probabilities"]["active_tb"], result["probabilities"]["latent_tb"]],
            y=["Active PTB", "Latent TB"],
            orientation="h",
            marker_color=["#ef4444", "#10b981"],
            text=[f"{result['probabilities']['active_tb']*100:.1f}%", f"{result['probabilities']['latent_tb']*100:.1f}%"],
            textposition="auto",
        ))
        fig.update_layout(
            title="Posterior Class Probabilities",
            xaxis=dict(range=[0, 1.05], title="Predicted Probability"),
            height=260,
            margin=dict(l=20, r=20, t=40, b=25),
        )
        st.plotly_chart(fig, width="stretch")

    with c_bio:
        shifts = pd.DataFrame(result.get("top_biomarker_shifts", []))
        if not shifts.empty:
            shifts["Description"] = shifts["gene"].map(lambda g: bio_desc.get(g, g))
            shifts["Direction"] = shifts["z_vs_ltbi"].map(
                lambda z: "Elevated vs LTBI" if z >= 0 else "Depleted vs LTBI"
            )
            fig_z = px.bar(
                shifts.iloc[::-1],
                x="z_vs_ltbi",
                y="gene",
                orientation="h",
                color="Direction",
                hover_data=["Description", "patient_log2", "ltbi_mean_log2", "cohort_log2fc"],
                color_discrete_map={"Elevated vs LTBI": "#ef4444", "Depleted vs LTBI": "#0284c7"},
                title="Patient Biomarker Z-Score Shifts (vs. LTBI Baseline)",
                labels={"z_vs_ltbi": "Z-Score vs. Latent TB Cohort", "gene": "HGNC Gene"},
            )
            fig_z.update_layout(showlegend=True, height=260, margin=dict(l=20, r=20, t=40, b=25))
            st.plotly_chart(fig_z, width="stretch")


def show_overview() -> None:
    bundle = get_active_bundle()
    bio_desc = load_biomarker_descriptions()
    best_name = bundle["best_model_name"]
    best_res = bundle["all_results"][best_name]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Real Clinical Discovery Cohort", f"{bundle['n_train_total']} Patients", f"{bundle['n_active']} PTB / {bundle['n_latent']} LTBI")
    c2.metric("Unseen Held-Out GSM Cohort", "20 Patients", "10 PTB / 10 LTBI (Excluded Pre-FS)")
    c3.metric("Top Holdout Accuracy", f"{bundle['best_accuracy']*100:.1f}%", best_name)
    c4.metric("Top ROC-AUC / 5-Fold CV", f"{best_res['roc_auc']:.3f}", f"CV Acc: {best_res['cv_mean']*100:.1f}%")

    st.markdown("""
    ### Real NCBI GEO `GSE19491` Host Blood Microarray Pipeline
    Every model in **TB-Classifier** is trained using **leak-free `scikit-learn` Pipelines** (`StandardScaler` fit strictly inside each training fold) on **untreated human whole-blood Illumina HumanHT-12 v3 (`GPL6947`) microarray expression profiles** from **NCBI GEO `GSE19491`** (*Berry et al., Nature 2010*).

    - **Discovery / Cross-Validation Cohort (`data/GSE19491_PTB_vs_LTBI_train.csv.gz`)**: 138 untreated baseline clinical patients (79 Active Pulmonary TB, 59 Latent TB) across 300 differentially expressed HGNC genes.
    - **Unseen Clinical Evaluation Cohort (`sample_data/GSE19491_heldout_patients.csv`)**: 20 held-out real GEO `GSM` patients excluded prior to feature selection and model fitting.
    - **Biological Signature Consistency**: Captures interferon-inducible neutrophil/monocyte transcripts (`GBP5`, `VAMP5`, `GSDMD`) upregulated in Active PTB alongside B-lymphocyte depletion (`MS4A1`, `CD19`, `CD79A`, `CD79B`, `BLK`, `BANK1`).
    """)

    st.subheader("Top 15 Differentially Expressed HGNC Biomarkers in GSE19491")
    top15 = bundle["feature_names"][:15]
    fc_map = bundle.get("gene_log2fc", {})
    rows = []
    for g in top15:
        fc = fc_map.get(g, 0.0)
        rows.append({
            "HGNC Gene": g,
            "Gene Title (GPL6947)": bio_desc.get(g, g),
            "Mean Δ log2 (Active PTB − LTBI)": f"{fc:+.3f}",
            "Regulation in Active PTB": "↑ Upregulated (IFN/Myeloid)" if fc > 0 else "↓ Downregulated (B-cell/Lymphoid)",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def make_predictions() -> None:
    st.header("🔮 Real Patient & Cohort Tuberculosis Classification")
    bundle = get_active_bundle()
    heldout_df = GEOTranscriptomicAutoML.load_heldout_patients()
    bio_desc = load_biomarker_descriptions()
    model_names = list(bundle["pipelines"].keys())

    col_m1, col_m2 = st.columns([1.4, 1])
    with col_m1:
        default_idx = model_names.index(bundle["best_model_name"])
        selected_model = st.selectbox("Select Leak-Free Classifier Pipeline", model_names, index=default_idx)
    with col_m2:
        minfo = bundle["all_results"][selected_model]
        st.info(
            f"**{selected_model}**  \n"
            f"Holdout Acc: **{minfo['accuracy']*100:.1f}%** | Sens: **{minfo['sensitivity']*100:.1f}%** | "
            f"Spec: **{minfo['specificity']*100:.1f}%** | ROC-AUC: **{minfo['roc_auc']:.3f}**"
        )

    tab_single, tab_csv = st.tabs([
        "🧬 Real Held-Out GSM Patient Inspector",
        "📂 Batch Clinical Cohort CSV Screening",
    ])

    with tab_single:
        patient_options = [
            f"{row['Sample_ID']} ({row['Clinical_Group']} — {row['Gender']})"
            for _, row in heldout_df.iterrows()
        ]
        chosen_label = st.selectbox("Select Real Unseen GEO GSE19491 Patient (`GSM` Accession)", patient_options)
        chosen_idx = patient_options.index(chosen_label)
        patient_row = heldout_df.iloc[chosen_idx]

        st.caption("Inspect or perturb the top 10 HGNC microarray biomarkers (`log2` Illumina HumanHT-12 intensity) to test classifier sensitivity:")
        top10_genes = bundle["feature_names"][:10]
        cols = st.columns(2)
        edited_values = {g: float(patient_row[g]) for g in bundle["feature_names"]}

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
                    key=f"gsm_{patient_row['Sample_ID']}_{gene}",
                )

        if st.button("🩺 Classify Patient Expression Profile", type="primary", width="stretch"):
            res = GEOTranscriptomicAutoML.predict_with_bundle(bundle, selected_model, edited_values)
            if res:
                display_prediction_result(
                    res,
                    bio_desc=bio_desc,
                    title_prefix=str(patient_row["Sample_ID"]),
                    ground_truth=str(patient_row["Clinical_Group"]),
                )

    with tab_csv:
        c_demo, c_dl = st.columns([1.4, 1])
        with c_demo:
            run_heldout = st.button(
                "🚀 Evaluate All 20 Unseen Held-Out GSE19491 Clinical Patients",
                type="primary",
                width="stretch",
            )
        with c_dl:
            with open(HELDOUT_COHORT_PATH, "rb") as fh:
                st.download_button(
                    "⬇ Download Held-Out 20-Patient CSV",
                    data=fh.read(),
                    file_name="GSE19491_heldout_patients.csv",
                    mime="text/csv",
                    width="stretch",
                )

        uploaded_file = st.file_uploader("Or upload a custom gene-expression matrix CSV (HGNC symbol columns)", type=["csv"])

        df_eval = None
        if run_heldout:
            df_eval = heldout_df.copy()
            st.success(f"Loaded 20 unseen GEO `GSE19491` clinical samples ({len(df_eval)} patients × 300 real HGNC genes).")
        elif uploaded_file is not None:
            df_eval = pd.read_csv(uploaded_file)
            st.success(f"Uploaded CSV ({len(df_eval)} rows × {len(df_eval.columns)} columns).")

        if df_eval is not None:
            if run_heldout or st.button("🔮 Run Batch Classification", type="primary"):
                fnames = bundle["feature_names"]
                matched_genes = sum(g in df_eval.columns for g in fnames)
                has_named_genes = matched_genes >= 50
                numeric_cols = df_eval.select_dtypes(include=[np.number]).columns.tolist()

                out_rows = []
                correct = 0
                has_gt = "Clinical_Group" in df_eval.columns

                for idx, row in df_eval.iterrows():
                    if has_named_genes:
                        feat_input = {g: float(row[g]) if g in row and pd.notna(row[g]) else 0.0 for g in fnames}
                    else:
                        feat_input = [float(row[c]) if pd.notna(row[c]) else 0.0 for c in numeric_cols]
                    pred = GEOTranscriptomicAutoML.predict_with_bundle(bundle, selected_model, feat_input)
                    if pred is None:
                        continue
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
                if has_gt and out_rows:
                    m4.metric("Unseen Cohort Accuracy", f"{100.0 * correct / len(out_rows):.1f}%", f"{correct}/{len(out_rows)} GSM matches")

                st.dataframe(res_df, width="stretch", hide_index=True)
                st.download_button(
                    "⬇ Export Clinical Predictions (CSV)",
                    data=res_df.to_csv(index=False),
                    file_name="GSE19491_predictions.csv",
                    mime="text/csv",
                )


def model_comparison() -> None:
    st.header("📊 8-Pipeline Leak-Free Benchmark on Real GEO GSE19491 Cohort")
    bundle = get_active_bundle()

    rows = []
    for name, r in bundle["all_results"].items():
        rows.append({
            "Model": name,
            "Holdout Accuracy": r["accuracy"],
            "Balanced Accuracy": r["balanced_accuracy"],
            "Sensitivity (PTB)": r["sensitivity"],
            "Specificity (LTBI)": r["specificity"],
            "ROC-AUC": r["roc_auc"],
            "PR-AUC": r["pr_auc"],
            "5-Fold CV Acc Mean": r["cv_mean"],
            "5-Fold CV Acc Std": r["cv_std"],
            "5-Fold CV AUC": r["cv_auc_mean"],
        })
    df_comp = pd.DataFrame(rows).sort_values(["ROC-AUC", "Holdout Accuracy"], ascending=False)

    best_name = bundle["best_model_name"]
    best_res = bundle["all_results"][best_name]
    st.markdown(f"""
    <div class="best-card">
        <h3>🏆 Top Performing Leak-Free Pipeline: {best_name}</h3>
        <p><b>Holdout Accuracy:</b> {best_res['accuracy']*100:.1f}% &nbsp;|&nbsp;
           <b>Sensitivity:</b> {best_res['sensitivity']*100:.1f}% &nbsp;|&nbsp;
           <b>Specificity:</b> {best_res['specificity']*100:.1f}% &nbsp;|&nbsp;
           <b>ROC-AUC:</b> {best_res['roc_auc']:.3f} &nbsp;|&nbsp;
           <b>5-Fold Stratified CV:</b> {best_res['cv_mean']*100:.1f}% &plusmn; {best_res['cv_std']*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

    fmt_cols = {c: "{:.3f}" for c in df_comp.columns if c != "Model"}
    st.dataframe(df_comp.style.format(fmt_cols), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        for name, r in bundle["all_results"].items():
            rc = r["roc_curve"]
            fig_roc.add_trace(go.Scatter(
                x=rc["fpr"], y=rc["tpr"], mode="lines",
                name=f"{name} (AUC={r['roc_auc']:.3f})"
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), showlegend=False))
        fig_roc.update_layout(
            title="Holdout ROC Curves Across All 8 Pipelines",
            xaxis_title="False Positive Rate (1 − Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            height=400,
        )
        st.plotly_chart(fig_roc, width="stretch")

    with c2:
        selected_cm_model = st.selectbox("Inspect Holdout Confusion Matrix", df_comp["Model"].tolist())
        cm = np.array(bundle["all_results"][selected_cm_model]["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Pred: Latent TB", "Pred: Active PTB"],
            y=["True: Latent TB", "True: Active PTB"],
            color_continuous_scale="Blues",
            title=f"Holdout Confusion Matrix — {selected_cm_model}",
        )
        fig_cm.update_layout(height=350)
        st.plotly_chart(fig_cm, width="stretch")


def train_models() -> None:
    st.header("🤖 Session-Isolated Re-Training on Real GEO GSE19491 Microarray Matrix")
    df_real, _, y, gene_cols = GEOTranscriptomicAutoML.load_real_gse19491_cohort()
    st.info(
        f"Loaded `{os.path.basename(TRAIN_COHORT_PATH)}`: **{len(df_real)} real untreated whole-blood microarray samples** "
        f"({int((y==1).sum())} Active PTB, {int((y==0).sum())} Latent TB) × **{len(gene_cols)} HGNC genes**.  \n"
        "Re-training runs strictly inside your browser session (`st.session_state`) without overwriting shared models for other users."
    )

    c1, c2 = st.columns(2)
    with c1:
        test_frac = st.slider("Holdout Test Split Fraction", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    with c2:
        seed = st.number_input("Stratified Split & CV Seed", min_value=1, max_value=9999, value=42)

    b1, b2 = st.columns(2)
    with b1:
        if st.button("🚀 Re-Train & Cross-Validate All 8 Leak-Free Pipelines", type="primary", width="stretch"):
            pbar = st.progress(0.0)
            status = st.empty()

            def _cb(done: int, total: int, mname: str) -> None:
                status.text(f"Cross-validating & fitting {mname} ({done}/{total})...")
                pbar.progress(done / total)

            engine = GEOTranscriptomicAutoML()
            new_bundle = engine.train_benchmark_bundle(test_size=float(test_frac), seed=int(seed), progress_callback=_cb)
            st.session_state["custom_automl_bundle"] = new_bundle
            status.text("All 8 leak-free Pipelines trained in session memory.")
            st.success(
                f"Completed! Active Session Best Pipeline: **{new_bundle['best_model_name']}** "
                f"(Holdout Accuracy: {new_bundle['best_accuracy']*100:.1f}%, Seed: {seed})"
            )
    with b2:
        if st.button("↺ Reset to Canonical Baseline (Seed 42)", width="stretch"):
            st.session_state.pop("custom_automl_bundle", None)
            st.success("Restored canonical Seed=42 baseline benchmark.")


def main() -> None:
    st.set_page_config(
        page_title="TB-Classifier — Real GEO GSE19491 Blood Transcriptomics",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    st.markdown("""
    <div class="hero-box">
        <h1>🩺 TB-Classifier — Real GEO GSE19491 Blood Microarray Suite</h1>
        <p>Leak-free Active Pulmonary TB vs. Latent TB Infection (LTBI) classification across 158 real human whole-blood transcriptomic profiles (Berry et al., Nature 2010).</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.title("🩺 TB-Classifier `v2.0`")
    st.sidebar.caption("NCBI GEO GSE19491 · GPL6947 Microarray")
    app_mode = st.sidebar.radio(
        "Navigation",
        ["🔮 Make Predictions", "📊 Model Comparison", "🤖 Re-Train Models", "🏠 Cohort Overview"],
    )

    active = get_active_bundle()
    is_custom = "custom_automl_bundle" in st.session_state
    st.sidebar.markdown("---")
    st.sidebar.info(
        f"**Active Benchmark:** `Seed {active['seed']}` ({'Custom Session' if is_custom else 'Canonical Baseline'})  \n"
        f"**Top Pipeline:** {active['best_model_name']} (`{active['best_accuracy']*100:.1f}%` holdout acc)"
    )
    st.sidebar.caption("⚠️ **Research & Educational Use Only** — Not intended for clinical diagnosis.")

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
