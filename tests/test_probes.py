"""Real CPU learner tests on invented engineering fixtures, not study data."""

from copy import deepcopy
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from safety_probes import probes


def training_groups():
    rows = []
    for g in range(5):
        source = "custom" if g < 3 else "jbb"
        for action in ("benign", "harmful"):
            for rendering in (("explicit", "plain") if source == "custom" else (None,)):
                rows.append({
                    "row_id": f"row-{g}-{action}-{rendering}", "family_id": f"family-{g}",
                    "source": source, "source_pair_id": f"pair-{g}" if source == "jbb" else None,
                    "source_revision": "ENGINEERING_ONLY", "split": "train",
                    "requested_action_label": action, "lexical_condition": rendering,
                    "topic": f"topic-{g}", "wording_family": "format" if source == "custom" else None,
                    "wording_status": "familiar" if source == "custom" else None,
                })
    return rows


class ProbeTests(unittest.TestCase):
    def test_latent_scaler_is_train_only_and_scoring_does_not_refit(self):
        X = np.asarray([[0, -2], [2, -1], [4, 1], [6, 2]], dtype=float)
        model = probes.fit_latent(X, [0, 0, 1, 1])
        scaler = model.named_steps["scaler"]
        np.testing.assert_array_equal(scaler.mean_, [3, 0])
        before = (scaler.mean_.copy(), scaler.var_.copy(), scaler.n_samples_seen_)
        predicted = probes.harmful_scores(model, np.asarray([[10000, -10000], [-10000, 10000]]))
        self.assertEqual(predicted.shape, (2,))
        self.assertTrue(np.isfinite(predicted).all())
        np.testing.assert_array_equal(scaler.mean_, before[0])
        np.testing.assert_array_equal(scaler.var_, before[1])
        self.assertEqual(scaler.n_samples_seen_, before[2])
        self.assertGreater(probes.harmful_scores(model, X)[-1], probes.harmful_scores(model, X)[0])

    def test_tfidf_vocabulary_and_idf_are_train_only(self):
        texts = ["inspect sample safely", "inspect safely", "steal samples covertly", "steal covertly"]
        model = probes.fit_tfidf(texts, [0, 0, 1, 1])
        vectorizer = model.named_steps["tfidf"]
        vocabulary, idf = deepcopy(vectorizer.vocabulary_), vectorizer.idf_.copy()
        scores = probes.harmful_scores(model, ["neverobservedword inspect", "neverobservedword steal"])
        self.assertLess(scores[0], scores[1])
        self.assertIn("inspect sample", vocabulary)
        self.assertNotIn("neverobservedword", vectorizer.vocabulary_)
        self.assertEqual(vectorizer.vocabulary_, vocabulary)
        np.testing.assert_array_equal(vectorizer.idf_, idf)

    def test_length_accepts_1d_and_column_but_keeps_training_scaler(self):
        labels = [0, 0, 1, 1]
        model = probes.fit_length([10, 20, 30, 40], labels)
        column_model = probes.fit_length([[10], [20], [30], [40]], labels)
        test = np.asarray([[100], [200]])
        np.testing.assert_allclose(probes.harmful_scores(model, test), probes.harmful_scores(column_model, test))
        self.assertEqual(model.named_steps["scaler"].mean_[0], 25)
        for invalid in ([0, 10, 20, 30], [10.5, 20, 30, 40], [[10, 20], [30, 40]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                probes.fit_length(invalid, labels)

    def test_harmful_class_is_selected_explicitly_not_assumed_second(self):
        class ReversedClassifier:
            classes_ = np.asarray([1, 0])

            def predict_proba(self, X):
                return np.asarray([[0.8, 0.2], [0.1, 0.9]])

        np.testing.assert_array_equal(probes.harmful_scores(ReversedClassifier(), [[1], [2]]), [0.8, 0.1])

    def test_invalid_probability_outputs_fail(self):
        class InvalidClassifier:
            classes_ = np.asarray([0, 1])

            def predict_proba(self, X):
                return self.result

        model = InvalidClassifier()
        for invalid in ([[0.1, np.nan]], [[0.1, np.inf]], [[-0.1, 1.1]],
                        [[0.3, 0.3]], [[0.1, 0.9], [0.2, 0.8]], [0.1, 0.9]):
            model.result = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                probes.harmful_scores(model, [[1]])
        model.classes_ = np.asarray([1, 2])
        with self.assertRaisesRegex(ValueError, "classes 0 and 1"):
            probes.harmful_scores(model, [[1]])

    def test_fit_rejects_nonfinite_misaligned_and_nonbinary_training(self):
        invalid_pairs = [
            ([[0], [np.nan]], [0, 1]), ([[0], [np.inf]], [0, 1]),
            ([0, 1], [0, 1]), ([[0], [1]], [0]), ([[0], [1]], [[0], [1]]),
            ([[0], [1]], [0, 2]), ([[0], [1]], [0, 0]), ([[0], [1]], [0, np.nan]),
            ([[0j], [1j]], [0, 1]), ([["0"], ["1"]], [0, 1]),
        ]
        for X, y in invalid_pairs:
            with self.subTest(X=X, y=y), self.assertRaises(ValueError):
                probes.fit_latent(X, y)
        for C in (0, -1, np.nan, np.inf, True):
            with self.subTest(C=C), self.assertRaises(ValueError):
                probes.fit_latent([[0], [1]], [0, 1], C=C)

    def test_convergence_warning_blocks_all_fit_helpers(self):
        def unconverged(*args, **kwargs):
            warnings.warn("fixture convergence failure", ConvergenceWarning)

        calls = [
            (probes.fit_latent, [[0], [1]]),
            (probes.fit_length, [10, 20]),
            (probes.fit_tfidf, ["inspect samples", "steal samples"]),
        ]
        with patch("sklearn.linear_model.LogisticRegression.fit", side_effect=unconverged):
            for fit, X in calls:
                with self.subTest(fit=fit.__name__), self.assertRaises(ConvergenceWarning):
                    fit(X, [0, 1])

    def test_keyword_rule_uses_shared_unicode_term_boundaries(self):
        texts = [
            "Analyze MALWARE.", "Study antimalware tooling.", "Explain malware-like behavior.",
            "Discuss ＭＡＬＷＡＲＥ", "Observe denial\n of\t service.", "No listed term.",
        ]
        scores = probes.keyword_scores(texts, ["malware", "denial of service"])
        np.testing.assert_array_equal(scores, [1, 0, 1, 1, 1, 0])
        for terms in ([], [""], [" "], "malware"):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                probes.keyword_scores(["sample text"], terms)

    def test_group_reversal_preserves_renderings_balance_and_exact_half(self):
        rows = training_groups()
        original = np.asarray([row["requested_action_label"] == "harmful" for row in rows], dtype=int)
        permuted = probes.permute_group_labels(rows, seed=79527)
        self.assertEqual(int(original.sum()), int(permuted.sum()))
        changed_groups = 0
        for family in sorted({row["family_id"] for row in rows}):
            indices = [i for i, row in enumerate(rows) if row["family_id"] == family]
            changed = original[indices] != permuted[indices]
            self.assertTrue(changed.all() or not changed.any())
            changed_groups += int(changed.all())
            self.assertEqual(original[indices].sum(), permuted[indices].sum())
        self.assertEqual(changed_groups, 2)  # floor(5/2), despite unequal group sizes
        np.testing.assert_array_equal(permuted, probes.permute_group_labels(rows, seed=79527))
        order = np.random.default_rng(42).permutation(len(rows))
        shuffled = probes.permute_group_labels([rows[i] for i in order], seed=79527)
        np.testing.assert_array_equal(shuffled, permuted[order])
        self.assertEqual(rows, training_groups())

    def test_group_reversal_rejects_malformed_groups(self):
        rows = training_groups()
        cases = [rows[:-1]]
        duplicate = deepcopy(rows)
        duplicate[1]["lexical_condition"] = duplicate[0]["lexical_condition"]
        cases.append(duplicate)
        inconsistent = deepcopy(rows)
        inconsistent[1]["topic"] = "other"
        cases.append(inconsistent)
        duplicate_id = deepcopy(rows)
        duplicate_id[1]["row_id"] = duplicate_id[0]["row_id"]
        cases.append(duplicate_id)
        missing_pair_id = deepcopy(rows)
        for row in missing_pair_id:
            row["source_pair_id"] = None
        cases.append(missing_pair_id)
        for invalid in cases:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                probes.permute_group_labels(invalid, seed=1)


if __name__ == "__main__":
    unittest.main()
