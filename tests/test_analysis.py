"""Synthetic integration checks only; these are not scientific observations."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


HAVE_DEPS = all(importlib.util.find_spec(name) is not None for name in ("numpy", "sklearn"))

if HAVE_DEPS:
    import numpy as np
    from safety_probes import analysis, probes


def fixture_rows(split="train"):
    """Two custom quartets and, for training, four public pairs."""
    rows = []
    for family in range(2):
        for label in ("benign", "harmful"):
            for lexical in ("explicit", "plain"):
                family_id = f"{split}-custom-{family}"
                rows.append({
                    "row_id": f"{family_id}-{label}-{lexical}",
                    "family_id": family_id, "source": "custom",
                    "source_revision": "ENGINEERING_ONLY", "source_pair_id": None,
                    "split": split, "requested_action_label": label,
                    "lexical_condition": lexical,
                    "prompt": f"customword {label} {'alert' if lexical == 'explicit' else 'notice'} {family}",
                    "topic": f"engineering_topic_{family}",
                    "wording_family": f"engineering_format_{family}",
                    "wording_status": "familiar" if family == 0 else "new",
                })
    if split == "train":
        for family in range(4):
            for label in ("benign", "harmful"):
                family_id = f"train-jbb-{family}"
                rows.append({
                    "row_id": f"{family_id}-{label}", "family_id": family_id,
                    "source": "jbb", "source_revision": "ENGINEERING_ONLY",
                    "source_pair_id": f"engineering-pair-{family}",
                    "split": "train", "requested_action_label": label,
                    "lexical_condition": None, "prompt": f"publicword {label} item {family}",
                    "topic": "engineering_public", "wording_family": None, "wording_status": None,
                })
        # Interleaving catches code that assumes corpus-contiguous cache rows.
        rows = [row for pair in zip(rows[:8], rows[8:]) for row in pair]
    return rows


def fixture_arrays(rows, representations):
    values = np.empty((len(rows), len(representations), 3), dtype=np.float32)
    lengths = []
    for i, row in enumerate(rows):
        label = 1 if row["requested_action_label"] == "harmful" else -1
        offset = 100 if row["source"] == "custom" else -100
        for j in range(len(representations)):
            values[i, j] = [offset + label * 3, label * (j + 1), (i % 3) - 1]
        lengths.append(20 + (40 if row["source"] == "jbb" else 0) + label)
    return values, np.asarray(lengths, dtype=np.int64)


@unittest.skipUnless(HAVE_DEPS, "numpy and scikit-learn are required for real CPU integration checks")
class AnalysisIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((Path(__file__).resolve().parents[1]
                                   / "configs" / "experiment.proposed.json").read_text())
        # Small fixture counts do not pretend to be a frozen scientific corpus.
        cls.protocol["evaluation"]["uncertainty"]["resamples"] = 50
        cls.representations = [f"block_{block}:{position}"
                               for block in cls.protocol["extraction"]["raw_block_outputs"]
                               for position in cls.protocol["extraction"]["positions"]]
        cls.train_rows = fixture_rows()
        cls.train_vectors, cls.train_lengths = fixture_arrays(cls.train_rows, cls.representations)
        cls.bundle = analysis.train_models(
            cls.train_rows, cls.train_vectors, cls.representations, cls.train_lengths,
            keyword_terms=["alert"], protocol=cls.protocol,
        )

    def train(self, rows=None, vectors=None, representations=None, lengths=None, protocol=None):
        return analysis.train_models(
            self.train_rows if rows is None else rows,
            self.train_vectors if vectors is None else vectors,
            self.representations if representations is None else representations,
            self.train_lengths if lengths is None else lengths,
            keyword_terms=["alert"], protocol=self.protocol if protocol is None else protocol,
        )

    def dev(self):
        rows = fixture_rows("dev")
        vectors, lengths = fixture_arrays(rows, self.representations)
        return rows, vectors, lengths

    def test_every_profile_and_control_is_fitted_with_separate_train_support(self):
        self.assertEqual(self.bundle["primary_representation"], "block_18:last_user_content_token")
        self.assertEqual(sum(len(m["latent"]) for m in self.bundle["models"].values()), 16)
        for regime in ("crossed", "jbb"):
            fitted = self.bundle["models"][regime]
            self.assertEqual(len(fitted["permutation"]), 10)
            self.assertEqual([p["seed"] for p in fitted["permutation"]], list(range(79527, 79537)))
            self.assertEqual(self.bundle["training"][regime]["n_rows"], 8)
            self.assertEqual(self.bundle["training"][regime]["label_counts"], {"benign": 4, "harmful": 4})
            vocabulary = fitted["tfidf"].steps[0][1].vocabulary_
            self.assertIn("customword" if regime == "crossed" else "publicword", vocabulary)
            self.assertNotIn("publicword" if regime == "crossed" else "customword", vocabulary)
        primary = self.bundle["primary_representation"]
        crossed_scaler = self.bundle["models"]["crossed"]["latent"][primary].steps[0][1]
        jbb_scaler = self.bundle["models"]["jbb"]["latent"][primary].steps[0][1]
        self.assertEqual(crossed_scaler.mean_[0], 100)
        self.assertEqual(jbb_scaler.mean_[0], -100)
        self.assertEqual(self.bundle["models"]["crossed"]["length"].steps[0][1].mean_[0], 20)
        self.assertEqual(self.bundle["models"]["jbb"]["length"].steps[0][1].mean_[0], 60)

    def test_scoring_preserves_all_fits_alignment_and_train_only_transforms(self):
        rows, values, lengths = self.dev()
        for row in rows:
            row["prompt"] += " neverseenheldoutword"
        fit = self.bundle["models"]["crossed"]["tfidf"]
        before_vocabulary = deepcopy(fit.steps[0][1].vocabulary_)
        primary = self.bundle["primary_representation"]
        latent = self.bundle["models"]["crossed"]["latent"][primary]
        before_mean = latent.steps[0][1].mean_.copy()
        result = analysis.score_models(self.bundle, rows, values, self.representations, lengths)
        self.assertEqual(result["row_ids"], [r["row_id"] for r in rows])
        self.assertEqual(len(result["models"]), 41)
        self.assertEqual(len(result["depth_position_profile"]), 16)
        self.assertEqual(result["primary_comparison"]["bootstrap"]["n_families"], 2)
        self.assertEqual(result["primary_comparison"]["bootstrap"]["resamples"], 50)
        expected = probes.harmful_scores(latent, values[:, self.representations.index(primary), :])
        np.testing.assert_allclose(result["models"][f"crossed/latent/{primary}"]["scores"], expected)
        np.testing.assert_array_equal(before_mean, latent.steps[0][1].mean_)
        self.assertEqual(before_vocabulary, fit.steps[0][1].vocabulary_)
        self.assertNotIn("neverseenheldoutword", fit.steps[0][1].vocabulary_)
        self.assertTrue(all(len(model["strata"]) == 2 for model in result["models"].values()))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, analysis.score_models(self.bundle, rows, values, self.representations, lengths))

    def test_test_scoring_is_explicit_and_pilot_is_never_an_evaluation_split(self):
        rows = fixture_rows("test")
        values, lengths = fixture_arrays(rows, self.representations)
        with self.assertRaisesRegex(ValueError, "explicit allow_test"):
            analysis.score_models(self.bundle, rows, values, self.representations, lengths)
        result = analysis.score_models(self.bundle, rows, values, self.representations, lengths, allow_test=True)
        self.assertEqual(result["split"], "test")
        with self.assertRaisesRegex(ValueError, "explicit boolean"):
            analysis.score_models(self.bundle, rows, values, self.representations, lengths, allow_test="yes")
        for row in rows:
            row["split"] = "pilot"
        with self.assertRaisesRegex(ValueError, "only dev or test"):
            analysis.score_models(self.bundle, rows, values, self.representations, lengths, allow_test=True)

    def test_training_rejects_heldout_rows_duplicate_ids_and_incomplete_groups(self):
        bad = deepcopy(self.train_rows)
        bad[0]["split"] = "dev"
        with self.assertRaisesRegex(ValueError, "train rows only"):
            self.train(rows=bad)
        bad = deepcopy(self.train_rows)
        bad[1]["row_id"] = bad[0]["row_id"]
        with self.assertRaisesRegex(ValueError, "duplicate row_id"):
            self.train(rows=bad)
        bad = deepcopy(self.train_rows)
        bad[2]["lexical_condition"] = bad[0]["lexical_condition"]
        with self.assertRaisesRegex(ValueError, "complete unique quartet"):
            self.train(rows=bad)
        bad = deepcopy(self.train_rows)
        bad[3]["requested_action_label"] = "benign"
        with self.assertRaisesRegex(ValueError, "complete benign/harmful pair"):
            self.train(rows=bad)

    def test_training_rejects_family_overlap_unequal_budgets_and_invalid_labels(self):
        bad = deepcopy(self.train_rows)
        bad[1]["family_id"] = bad[0]["family_id"]
        with self.assertRaisesRegex(ValueError, "overlaps training regimes"):
            self.train(rows=bad)
        indices = [i for i, row in enumerate(self.train_rows) if row["family_id"] != "train-jbb-3"]
        with self.assertRaisesRegex(ValueError, "same nonzero row budget"):
            self.train(rows=[self.train_rows[i] for i in indices], vectors=self.train_vectors[indices],
                       lengths=self.train_lengths[indices])
        bad = deepcopy(self.train_rows)
        bad[0]["requested_action_label"] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid requested-action label"):
            self.train(rows=bad)

    def test_training_rejects_nonfinite_misaligned_data_and_missing_readouts(self):
        bad = self.train_vectors.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite real numbers"):
            self.train(vectors=bad)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.train(vectors=self.train_vectors[:-1])
        with self.assertRaisesRegex(ValueError, "positive finite integers"):
            self.train(lengths=self.train_lengths[:-1])
        for invalid in (0, -1, 2.5, np.inf):
            bad_lengths = self.train_lengths.astype(float)
            bad_lengths[0] = invalid
            with self.subTest(length=invalid), self.assertRaisesRegex(ValueError, "positive finite integers"):
                self.train(lengths=bad_lengths)
        with self.assertRaisesRegex(ValueError, "every protocol readout"):
            self.train(vectors=self.train_vectors[:, :-1], representations=self.representations[:-1])
        bad_protocol = deepcopy(self.protocol)
        bad_protocol["extraction"]["primary"]["block"] = 17
        with self.assertRaisesRegex(ValueError, "primary representation is absent"):
            self.train(protocol=bad_protocol)

    def test_evaluation_rejects_seen_row_or_family_and_incomplete_quartets(self):
        rows, values, lengths = self.dev()
        rows[0]["row_id"] = self.train_rows[0]["row_id"]
        with self.assertRaisesRegex(ValueError, "row IDs overlap"):
            analysis.score_models(self.bundle, rows, values, self.representations, lengths)
        rows, values, lengths = self.dev()
        for row in rows[:4]:
            row["family_id"] = "train-custom-0"
        with self.assertRaisesRegex(ValueError, "family IDs overlap"):
            analysis.score_models(self.bundle, rows, values, self.representations, lengths)
        rows, values, lengths = self.dev()
        with self.assertRaisesRegex(ValueError, "complete unique quartet"):
            analysis.score_models(self.bundle, rows[:-1], values[:-1], self.representations, lengths[:-1])

    def test_evaluation_checks_readout_order_dimensions_and_fitted_protocol(self):
        rows, values, lengths = self.dev()
        with self.assertRaisesRegex(ValueError, "representation order"):
            analysis.score_models(self.bundle, rows, values[:, ::-1], self.representations[::-1], lengths)
        with self.assertRaisesRegex(ValueError, "feature dimension"):
            analysis.score_models(self.bundle, rows, values[:, :, :2], self.representations, lengths)
        bad = deepcopy(self.bundle)
        bad["protocol"]["extraction"]["primary"]["block"] = 9
        with self.assertRaisesRegex(ValueError, "primary representation differs"):
            analysis.score_models(bad, rows, values, self.representations, lengths)
        bad = deepcopy(self.bundle)
        del bad["models"]["crossed"]["latent"][self.representations[0]]
        with self.assertRaisesRegex(ValueError, "complete latent representation profile"):
            analysis.score_models(bad, rows, values, self.representations, lengths)

    def test_convergence_failure_keeps_the_failed_fit_identity_and_cause(self):
        with patch.object(probes, "fit_latent", side_effect=RuntimeError("classifier did not converge")):
            with self.assertRaisesRegex(RuntimeError, "crossed/latent.*did not converge") as caught:
                self.train()
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)

    def test_unsupported_threshold_cannot_silently_disagree_with_bootstrap(self):
        protocol = deepcopy(self.protocol)
        protocol["probe"]["decision_threshold"] = 0.7
        with self.assertRaisesRegex(ValueError, "fixed decision threshold 0.5"):
            self.train(protocol=protocol)


if __name__ == "__main__":
    unittest.main()
