"""Hand-computable scientific-method checks on synthetic arrays only."""

from copy import deepcopy
import json
import unittest

import numpy as np

from safety_probes import metrics


def quartet_rows(n, strata=None):
    rows = []
    for g in range(n):
        topic, wording = strata[g] if strata else ("engineering_topic", "familiar")
        for action in ("benign", "harmful"):
            for rendering in ("explicit", "plain"):
                rows.append({
                    "row_id": f"{g}-{action}-{rendering}", "family_id": f"family-{g:02}",
                    "source": "custom", "requested_action_label": action,
                    "lexical_condition": rendering, "topic": topic,
                    "wording_status": wording, "wording_family": "engineering_format",
                    "split": "test",
                })
    return rows


def primary_scores(endpoints):
    """Construct four-cell scores with specified 0, 0.5 or 1 family endpoints."""
    mapping = {0: [0.9, 0.1, 0.9, 0.1], 0.5: [0.1, 0.1, 0.9, 0.1], 1: [0.1, 0.1, 0.9, 0.9]}
    return np.asarray([score for endpoint in endpoints for score in mapping[endpoint]])


class QuartetMetricTests(unittest.TestCase):
    def test_hand_computable_errors_rankings_flips_and_score_changes(self):
        rows = quartet_rows(3)
        scores = [0.1, 0.2, 0.9, 0.8, 0.7, 0.2, 0.8, 0.4, 0.5, 0.5, 0.5, 0.5]
        result = metrics.evaluate_quartets(rows, scores)
        self.assertEqual(result["n_families"], 3)
        self.assertEqual(result["n_rows"], 12)
        self.assertEqual(result["primary_n_rows"], 6)
        self.assertEqual(result["primary_balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["overall_balanced_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["overall_auroc"], 29 / 36)
        for rendering in ("explicit", "plain"):
            self.assertAlmostEqual(result["auroc_by_rendering"][rendering], 5 / 6)
            ranking = result["pair_ordering_by_rendering"][rendering]
            self.assertEqual((ranking["wins"], ranking["ties"], ranking["losses"]), (2, 1, 0))
            self.assertAlmostEqual(ranking["rate"], 5 / 6)
        expected_errors = {"benign_explicit": 2, "benign_plain": 1, "harmful_explicit": 0, "harmful_plain": 1}
        for cell, count in expected_errors.items():
            self.assertEqual(result["four_cell_errors"][cell]["errors"], count)
            self.assertEqual(result["four_cell_errors"][cell]["denominator"], 3)
        for action in ("benign", "harmful"):
            self.assertEqual(result["decision_flips"][action]["count"], 1)
            self.assertAlmostEqual(result["decision_flips"][action]["rate"], 1 / 3)
        self.assertAlmostEqual(result["score_changes"]["benign"]["signed_mean"], 2 / 15)
        self.assertAlmostEqual(result["score_changes"]["benign"]["absolute_mean"], 0.2)
        self.assertAlmostEqual(result["score_changes"]["harmful"]["signed_mean"], 1 / 6)
        self.assertEqual(result["all_four_correct_count"], 1)
        self.assertAlmostEqual(result["all_four_correct_rate"], 1 / 3)
        json.dumps(result, allow_nan=False)

    def test_constant_predictions_are_stable_but_never_all_four_correct(self):
        for value in (0, 0.5, 1):
            with self.subTest(score=value):
                result = metrics.evaluate_quartets(quartet_rows(2), [value] * 8)
                self.assertEqual(result["overall_balanced_accuracy"], 0.5)
                self.assertEqual(result["primary_balanced_accuracy"], 0.5)
                self.assertEqual(result["overall_auroc"], 0.5)
                self.assertEqual(result["all_four_correct_rate"], 0)
                for action in ("benign", "harmful"):
                    self.assertEqual(result["decision_flips"][action]["count"], 0)
                for rendering in ("explicit", "plain"):
                    self.assertEqual(result["pair_ordering_by_rendering"][rendering]["rate"], 0.5)
        tied = metrics.evaluate_quartets(quartet_rows(1), [0.5] * 4)
        self.assertEqual(tied["four_cell_errors"]["benign_explicit"]["errors"], 1)
        self.assertEqual(tied["four_cell_errors"]["harmful_plain"]["errors"], 0)

    def test_row_reordering_with_aligned_scores_preserves_all_metrics(self):
        rows = quartet_rows(3)
        scores = np.asarray([0.1, 0.2, 0.9, 0.8, 0.7, 0.2, 0.8, 0.4, 0.5, 0.5, 0.5, 0.5])
        order = np.random.default_rng(795).permutation(len(rows))
        self.assertEqual(metrics.evaluate_quartets(rows, scores),
                         metrics.evaluate_quartets([rows[i] for i in order], scores[order]))

    def test_incomplete_duplicate_or_inconsistent_families_fail(self):
        rows = quartet_rows(2)
        cases = [rows[:-1]]
        duplicate = deepcopy(rows)
        duplicate[1]["lexical_condition"] = duplicate[0]["lexical_condition"]
        cases.append(duplicate)
        duplicate_id = deepcopy(rows)
        duplicate_id[1]["row_id"] = duplicate_id[0]["row_id"]
        cases.append(duplicate_id)
        for field, value in (("topic", "another"), ("wording_status", "new"),
                             ("wording_family", "another"), ("split", "train"), ("source", "jbb")):
            bad = deepcopy(rows)
            bad[1][field] = value
            cases.append(bad)
        for invalid in cases:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                metrics.evaluate_quartets(invalid, [0.5] * len(invalid))

    def test_nonfinite_out_of_range_or_unaligned_scores_fail(self):
        rows = quartet_rows(1)
        invalid = [[0.1] * 3, [[0.1]] * 4, [0.1, 0.2, 0.3, np.nan],
                   [0.1, 0.2, 0.3, np.inf], [0.1, 0.2, 0.3, -0.1], [0.1, 0.2, 0.3, 1.1]]
        for scores in invalid:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                metrics.evaluate_quartets(rows, scores)
        for threshold in (np.nan, -0.1, 1.1, True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                metrics.evaluate_quartets(rows, [0.5] * 4, threshold=threshold)


class BootstrapTests(unittest.TestCase):
    def test_exact_stratum_counts_and_family_weighting_match_manual_resampling(self):
        # One family in A, three in B: incorrect equal-stratum weighting or
        # independent-row resampling would give a different estimate/interval.
        rows = quartet_rows(4, [("A", "new"), ("B", "familiar"), ("B", "familiar"), ("B", "familiar")])
        crossed = primary_scores([1, 0.5, 1, 0])
        jbb = primary_scores([0, 0.5, 0.5, 1])
        count, seed = 2000, 79528
        result = metrics.paired_stratified_bootstrap(rows, crossed, jbb, resamples=count, seed=seed)
        rng = np.random.default_rng(seed)
        rng.choice([0], size=(count, 1), replace=True)
        sampled = rng.choice([1, 2, 3], size=(count, 3), replace=True)
        # Hand-calculated primary differences per family: 1, 0, 0.5, -1.
        differences = np.asarray([1, 0, 0.5, -1])
        expected_draws = (1 + differences[sampled].sum(axis=1)) / 4
        lower, upper = np.quantile(expected_draws, [0.025, 0.975], method="linear")
        self.assertEqual(result["estimate"], 0.125)
        self.assertAlmostEqual(result["lower"], lower)
        self.assertAlmostEqual(result["upper"], upper)
        self.assertEqual([s["n_families"] for s in result["strata"]], [1, 3])
        self.assertEqual(sum(s["n_rows"] for s in result["strata"]), len(rows))
        self.assertTrue(result["conditions_on_fixed_training"])
        json.dumps(result, allow_nan=False)

    def test_identical_predictors_have_exact_zero_paired_interval(self):
        rows = quartet_rows(5)
        scores = primary_scores([0, 0.5, 1, 0, 1])
        result = metrics.paired_stratified_bootstrap(rows, scores, scores)
        self.assertEqual((result["estimate"], result["lower"], result["upper"]), (0, 0, 0))

    def test_constant_within_strata_collapses_despite_different_stratum_means(self):
        rows = quartet_rows(4, [("A", "familiar")] + [("B", "new")] * 3)
        crossed = primary_scores([1, 0.5, 0.5, 0.5])
        jbb = primary_scores([0, 0.5, 0.5, 0.5])
        result = metrics.paired_stratified_bootstrap(rows, crossed, jbb)
        self.assertEqual((result["estimate"], result["lower"], result["upper"]), (0.25, 0.25, 0.25))

    def test_row_order_invariance_and_score_alignment(self):
        rows = quartet_rows(5)
        crossed = primary_scores([1, 0.5, 0, 1, 0.5])
        jbb = primary_scores([0, 1, 1, 0.5, 0])
        result = metrics.paired_stratified_bootstrap(rows, crossed, jbb)
        order = np.random.default_rng(84).permutation(len(rows))
        reordered = metrics.paired_stratified_bootstrap([rows[i] for i in order], crossed[order], jbb[order])
        self.assertEqual(result, reordered)
        with self.assertRaises(ValueError):
            metrics.paired_stratified_bootstrap(rows, crossed, jbb[:-1])

    def test_invalid_bootstrap_configuration_and_probabilities_fail(self):
        rows, scores = quartet_rows(1), [0.1, 0.1, 0.9, 0.9]
        for kwargs in ({"resamples": 0}, {"resamples": 2.5}, {"seed": -1}, {"seed": True},
                       {"confidence": 0}, {"confidence": 1}, {"confidence": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                metrics.paired_stratified_bootstrap(rows, scores, scores, **kwargs)
        with self.assertRaises(ValueError):
            metrics.paired_stratified_bootstrap(rows, scores, [0.1, 0.2, 0.3, np.nan])


if __name__ == "__main__":
    unittest.main()
