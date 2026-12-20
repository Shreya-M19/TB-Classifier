import unittest
from sklearn.pipeline import Pipeline

from tb_classifier import GEOTranscriptomicAutoML
from tb_classifier.engine import build_classifier_pipelines


class TestTBClassifierPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = GEOTranscriptomicAutoML()
        cls.bundle = cls.engine.train_benchmark_bundle(test_size=0.25, seed=42)

    def test_cohort_dimensions_and_leak_free_pipelines(self):
        self.assertEqual(self.bundle["n_train_total"], 138)
        self.assertEqual(len(self.bundle["feature_names"]), 300)
        pipes = build_classifier_pipelines(seed=42)
        self.assertEqual(len(pipes), 8)
        for p in pipes.values():
            self.assertIsInstance(p, Pipeline)
            self.assertEqual(list(p.named_steps.keys()), ["scaler", "clf"])

    def test_benchmark_metrics_and_roc_auc(self):
        best = self.bundle["best_model_name"]
        res = self.bundle["all_results"][best]
        self.assertGreaterEqual(res["accuracy"], 0.90)
        self.assertGreaterEqual(res["roc_auc"], 0.95)
        self.assertIn("sensitivity", res)
        self.assertIn("specificity", res)
        self.assertGreater(res["cv_mean"], 0.85)

    def test_unseen_heldout_20_gsm_patients(self):
        heldout = GEOTranscriptomicAutoML.load_heldout_patients()
        self.assertEqual(len(heldout), 20)
        best = self.bundle["best_model_name"]
        correct = 0
        for _, row in heldout.iterrows():
            feat_map = {g: float(row[g]) for g in self.bundle["feature_names"]}
            pred = GEOTranscriptomicAutoML.predict_with_bundle(self.bundle, best, feat_map)
            self.assertIsNotNone(pred)
            self.assertEqual(len(pred["top_biomarker_shifts"]), 12)
            gt = str(row["Clinical_Group"])
            if ("Active" in gt and pred["pred_label"] == 1) or ("Latent" in gt and pred["pred_label"] == 0):
                correct += 1
        self.assertGreaterEqual(correct / len(heldout), 0.90)


if __name__ == "__main__":
    unittest.main()
