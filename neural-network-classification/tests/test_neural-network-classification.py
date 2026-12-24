import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss


RESULTS = Path(__file__).resolve().parents[1] / "results"


class Homework09Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.original_target = load_breast_cancer(
            return_X_y=True, as_frame=True
        )
        cls.labels = pd.read_csv(
            RESULTS / "experiment_labels.csv", index_col="row_index"
        )["label"]
        cls.partitions = pd.read_csv(RESULTS / "partition_indices.csv")
        cls.counts = pd.read_csv(RESULTS / "class_counts.csv", index_col=0)
        cls.history = pd.read_csv(RESULTS / "mlp_loss_history.csv")
        cls.selection = json.loads(
            (RESULTS / "mlp_selection.json").read_text(encoding="utf-8")
        )
        cls.bundle = joblib.load(RESULTS / "selected_mlp.joblib")
        cls.checkpoints = joblib.load(RESULTS / "mlp_checkpoints.joblib")

    def rows(self, partition):
        return self.partitions.loc[
            self.partitions["partition"] == partition, "row_index"
        ].to_numpy()

    def test_labels(self):
        pd.testing.assert_series_equal(
            self.labels.sort_index(),
            (1 - self.original_target).sort_index(),
            check_names=False,
        )

    def test_partitions_and_class_counts(self):
        # Every original row must appear exactly once.
        self.assertEqual(
            sorted(self.partitions["row_index"]), sorted(self.X.index)
        )
        self.assertEqual(
            set(self.partitions["partition"]), {"train", "validation", "test"}
        )
        for partition in ("train", "validation", "test"):
            with self.subTest(partition=partition):
                labels = self.labels.loc[self.rows(partition)]
                reported = self.counts.loc[partition]
                self.assertEqual(len(labels), reported["total"])
                self.assertEqual((labels == 0).sum(), reported["benign"])
                self.assertEqual((labels == 1).sum(), reported["malignant"])

    def test_scaler_uses_training_statistics(self):
        train = self.X.loc[self.rows("train")].to_numpy()
        scaler = self.bundle["scaler"]
        self.assertEqual(scaler.n_samples_seen_, len(train))
        np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
        np.testing.assert_allclose(scaler.var_, train.var(axis=0))

    def test_loss_history_has_50_epochs_per_width(self):
        self.assertEqual(set(self.history["width"]), {8, 32})
        for width in (8, 32):
            with self.subTest(width=width):
                epochs = self.history.loc[self.history["width"] == width, "epoch"]
                self.assertEqual(sorted(epochs), list(range(1, 51)))

    def test_restored_models_match_best_validation_epochs(self):
        val_idx = self.rows("validation")
        X_val = self.bundle["scaler"].transform(self.X.loc[val_idx])
        y_val = self.labels.loc[val_idx]
        best_rows = {}

        for width in (8, 32):
            with self.subTest(width=width):
                rows = self.history.loc[self.history["width"] == width]
                best = rows.loc[rows["validation_loss"].idxmin()]
                best_rows[width] = best
                model = self.checkpoints[width]

                self.assertEqual(model.hidden_layer_sizes, (width,))
                self.assertEqual(len(model.loss_curve_), int(best["epoch"]))
                self.assertEqual(
                    self.selection["best_epoch_by_width"][str(width)],
                    int(best["epoch"]),
                )
                self.assertAlmostEqual(
                    log_loss(y_val, model.predict_proba(X_val)),
                    best["validation_loss"],
                    places=10,
                )

        width = min(best_rows, key=lambda w: best_rows[w]["validation_loss"])
        self.assertEqual(self.selection["selected_width"], width)
        self.assertEqual(
            self.selection["selected_epoch"], int(best_rows[width]["epoch"])
        )
        selected = self.bundle["model"]
        self.assertEqual(selected.hidden_layer_sizes, (width,))
        np.testing.assert_allclose(
            selected.predict_proba(X_val),
            self.checkpoints[width].predict_proba(X_val),
        )
