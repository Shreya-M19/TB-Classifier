"""
Leak-free scikit-learn Pipeline training, stratified cross-validation, held-out GSM evaluation,
and per-patient transcriptomic z-score biomarker attribution on NCBI GEO GSE19491.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")
TRAIN_COHORT_PATH = os.path.join(DATA_DIR, "GSE19491_PTB_vs_LTBI_train.csv.gz")
HELDOUT_COHORT_PATH = os.path.join(SAMPLE_DIR, "GSE19491_heldout_patients.csv")
BIOMARKER_META_PATH = os.path.join(DATA_DIR, "GSE19491_top_biomarkers.json")


def load_biomarker_descriptions() -> Dict[str, str]:
    if os.path.exists(BIOMARKER_META_PATH):
        with open(BIOMARKER_META_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def build_classifier_pipelines(seed: int = 42) -> Dict[str, Pipeline]:
    """
    Construct 8 leak-free scikit-learn Pipelines where StandardScaler is fit strictly
    inside each training fold (preventing validation-fold mean/variance leakage during CV).
    """
    raw_estimators = {
        "Support Vector Machine": CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", random_state=seed)),
        "Logistic Regression": LogisticRegression(random_state=seed, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=seed),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "AdaBoost": AdaBoostClassifier(n_estimators=80, random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("clf", est)])
        for name, est in raw_estimators.items()
    }


class GEOTranscriptomicAutoML:
    """In-memory, thread/session-safe AutoML benchmark engine for NCBI GEO GSE19491."""

    def __init__(self) -> None:
        self.bundle: Optional[Dict] = None

    @staticmethod
    def load_real_gse19491_cohort() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
        """Load untreated whole-blood Illumina HumanHT-12 v3 (GPL6947) microarray profiles from GSE19491."""
        df = pd.read_csv(TRAIN_COHORT_PATH)
        meta_cols = {"Sample_ID", "Diagnosis", "Label", "Gender"}
        gene_cols = [c for c in df.columns if c not in meta_cols]
        X = df[gene_cols].values.astype(np.float64)
        y = df["Label"].values.astype(int)
        return df, X, y, gene_cols

    @staticmethod
    def load_heldout_patients() -> pd.DataFrame:
        """Load the 20 unseen held-out clinical GSM patient profiles excluded before feature selection."""
        return pd.read_csv(HELDOUT_COHORT_PATH)

    def train_benchmark_bundle(
        self,
        test_size: float = 0.25,
        seed: int = 42,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict:
        """Train and cross-validate all 8 leak-free Pipelines in memory without mutating shared disk state."""
        _, X, y, gene_cols = self.load_real_gse19491_cohort()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )

        # Reference cohort statistics computed strictly on X_train
        active_mask = y_train == 1
        latent_mask = y_train == 0
        gene_means_active = X_train[active_mask].mean(axis=0)
        gene_means_latent = X_train[latent_mask].mean(axis=0)
        gene_stds_latent = np.where(X_train[latent_mask].std(axis=0) > 1e-6, X_train[latent_mask].std(axis=0), 1.0)

        gene_log2fc = {
            g: round(float(gene_means_active[i] - gene_means_latent[i]), 3)
            for i, g in enumerate(gene_cols)
        }
        latent_ref_stats = {
            g: (float(gene_means_latent[i]), float(gene_stds_latent[i]))
            for i, g in enumerate(gene_cols)
        }

        pipelines = build_classifier_pipelines(seed=seed)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        results: Dict[str, Dict] = {}
        trained_pipelines: Dict[str, Pipeline] = {}
        best_key = (-1.0, -1.0)
        best_model_name = ""

        total = len(pipelines)
        for idx, (name, pipe) in enumerate(pipelines.items()):
            if progress_callback:
                progress_callback(idx + 1, total, name)

            # Leak-free 5-fold CV on X_train (scaler fit inside each fold)
            cv_out = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=skf,
                scoring={"acc": "accuracy", "auc": "roc_auc"},
            )

            # Fit pipeline on full X_train and evaluate on stratified holdout X_test
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            acc = float(accuracy_score(y_test, y_pred))
            bal_acc = float(balanced_accuracy_score(y_test, y_pred))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            auc = float(roc_auc_score(y_test, y_prob))
            pr_auc = float(average_precision_score(y_test, y_prob))
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()
            sensitivity = float(tp / max(1, tp + fn))
            specificity = float(tn / max(1, tn + fp))
            fpr, tpr, _ = roc_curve(y_test, y_prob)

            trained_pipelines[name] = pipe
            results[name] = {
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "f1": f1,
                "roc_auc": auc,
                "pr_auc": pr_auc,
                "cv_mean": float(cv_out["test_acc"].mean()),
                "cv_std": float(cv_out["test_acc"].std()),
                "cv_auc_mean": float(cv_out["test_auc"].mean()),
                "confusion_matrix": cm.tolist(),
                "roc_curve": {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]},
            }

            cand_key = (round(acc, 4), round(auc, 4))
            if cand_key > best_key:
                best_key = cand_key
                best_model_name = name

        bundle = {
            "dataset_id": "GSE19491_GPL6947_Microarray_v2",
            "seed": seed,
            "test_size": test_size,
            "n_train_total": int(X.shape[0]),
            "n_active": int((y == 1).sum()),
            "n_latent": int((y == 0).sum()),
            "best_model_name": best_model_name,
            "best_accuracy": best_key[0],
            "feature_names": list(gene_cols),
            "gene_log2fc": gene_log2fc,
            "latent_ref_stats": latent_ref_stats,
            "all_results": results,
            "pipelines": trained_pipelines,
        }
        self.bundle = bundle
        return bundle

    def ensure_ready(self) -> Dict:
        if self.bundle is None:
            self.train_benchmark_bundle()
        return self.bundle  # type: ignore[return-value]

    @staticmethod
    def predict_with_bundle(
        bundle: Dict,
        model_name: str,
        feature_mapping_or_list: Union[Dict[str, float], List[float]],
    ) -> Optional[Dict]:
        pipe: Optional[Pipeline] = bundle["pipelines"].get(model_name)
        if pipe is None:
            return None

        fnames: List[str] = bundle["feature_names"]
        if isinstance(feature_mapping_or_list, dict):
            vec = [float(feature_mapping_or_list.get(g, 0.0)) for g in fnames]
        else:
            vec = [float(x) for x in list(feature_mapping_or_list)[: len(fnames)]]
            if len(vec) < len(fnames):
                vec.extend([0.0] * (len(fnames) - len(vec)))

        X_row = np.asarray([vec], dtype=np.float64)
        pred_label = int(pipe.predict(X_row)[0])
        probs = pipe.predict_proba(X_row)[0]

        diagnosis = (
            "Active Pulmonary Tuberculosis (PTB)"
            if pred_label == 1
            else "Latent Tuberculosis Infection (LTBI)"
        )
        confidence = float(probs[1] if pred_label == 1 else probs[0])

        # Compute per-patient biomarker deviation relative to LTBI reference distribution
        ref_stats = bundle["latent_ref_stats"]
        fc_map = bundle["gene_log2fc"]
        biomarker_shifts = []
        for idx, gene in enumerate(fnames[:40]):
            mean_ltbi, std_ltbi = ref_stats[gene]
            z_vs_ltbi = (vec[idx] - mean_ltbi) / std_ltbi
            fc = fc_map[gene]
            # Positive active_alignment_score means patient's shift aligns with Active PTB signature
            active_alignment = z_vs_ltbi * np.sign(fc if fc != 0 else 1.0)
            biomarker_shifts.append({
                "gene": gene,
                "patient_log2": round(vec[idx], 2),
                "ltbi_mean_log2": round(mean_ltbi, 2),
                "z_vs_ltbi": round(float(z_vs_ltbi), 2),
                "cohort_log2fc": fc,
                "active_signal": round(float(active_alignment), 2),
            })
        biomarker_shifts.sort(key=lambda d: abs(d["z_vs_ltbi"]), reverse=True)

        minfo = bundle["all_results"][model_name]
        return {
            "diagnosis": diagnosis,
            "pred_label": pred_label,
            "confidence": confidence,
            "probabilities": {
                "active_tb": float(probs[1]),
                "latent_tb": float(probs[0]),
            },
            "model_used": model_name,
            "model_accuracy": float(minfo["accuracy"]),
            "model_auc": float(minfo["roc_auc"]),
            "top_biomarker_shifts": biomarker_shifts[:12],
        }
