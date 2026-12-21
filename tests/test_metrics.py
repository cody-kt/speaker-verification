"""Run with: python -m unittest discover tests"""

import unittest

import numpy as np

from sv.eval.metrics import compute_eer, compute_min_dcf, get_error_rates

# name: (scores, labels, EER, minDCF at p_target=0.01)
TRIAL_CASES = {
    "hand computed": ([0.1, 0.9, 0.6, 0.4, 0.3, 0.8], [0, 1, 0, 1, 0, 1], 1/3, 1/3),
    "perfect separation": ([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], 0, 0),
    "cross-class tie": ([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0], 0.25, 0.5),
    "all identical": ([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0], 0.5, 1),
    "reversed": ([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1], 1, 1),
}


class GetErrorRatesTest(unittest.TestCase):
    def check(self, scores, labels, fpr, fnr, thresholds):
        actual = get_error_rates(scores, labels)
        for got, expected in zip(actual, (fpr, fnr, thresholds)):
            np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_hand_computed(self):
        # Unsorted on purpose: labels must stay with their scores.
        self.check(
            scores=[0.1, 0.9, 0.6, 0.4, 0.3, 0.8],
            labels=[0, 1, 0, 1, 0, 1],
            fpr=[0, 0, 0, 1/3, 1/3, 2/3, 1],
            fnr=[1, 2/3, 1/3, 1/3, 0, 0, 0],
            thresholds=[np.inf, 0.9, 0.8, 0.6, 0.4, 0.3, 0.1],
        )

    def test_tie_order_does_not_matter(self):
        for labels in ([1, 1, 0, 0], [1, 0, 1, 0]):
            with self.subTest(labels=labels):
                self.check(
                    scores=[0.9, 0.5, 0.5, 0.1],
                    labels=labels,
                    fpr=[0, 0, 0.5, 1],
                    fnr=[1, 0.5, 0, 0],
                    thresholds=[np.inf, 0.9, 0.5, 0.1],
                )

    def test_all_scores_identical(self):
        # Only two outcomes exist: reject all or accept all.
        self.check(
            scores=[0.5, 0.5, 0.5, 0.5],
            labels=[1, 0, 1, 0],
            fpr=[0, 1],
            fnr=[1, 0],
            thresholds=[np.inf, 0.5],
        )

    def test_invalid_input(self):
        cases = {
            "length": ([0.1, 0.2], [1]),
            "nan": ([0.1, np.nan], [0, 1]),
            "bad label": ([0.1, 0.2, 0.3], [0, 1, 2]),
            "one class": ([0.1, 0.2], [1, 1]),
            "empty": ([], []),
        }
        for name, (scores, labels) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                get_error_rates(scores, labels)


class ComputeEerTest(unittest.TestCase):
    def test_trial_cases(self):
        for name, (scores, labels, eer, _) in TRIAL_CASES.items():
            with self.subTest(name):
                fpr, fnr, _ = get_error_rates(scores, labels)
                self.assertAlmostEqual(compute_eer(fpr, fnr), eer)

    def test_interpolates_between_points(self):
        # fpr - fnr goes from -0.3 to 0.05, so the crossing is 6/7 of the way.
        fpr = np.array([0, 0.1, 0.3, 0.5, 0.8, 0.9])
        fnr = np.array([1, 0.8, 0.6, 0.45, 0.3, 0.1])
        self.assertAlmostEqual(compute_eer(fpr, fnr), 33/70)

    def test_rates_that_never_cross(self):
        cases = {
            "fpr always below": ([0, 0.1], [1, 0.5]),
            "fpr always above": ([0.6, 1], [0.5, 0]),
            "equal at first point": ([0.5, 1], [0.5, 0]),
        }
        for name, (fpr, fnr) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                compute_eer(np.array(fpr), np.array(fnr))


class ComputeMinDcfTest(unittest.TestCase):
    # Each prior below has a different best point.
    fpr = np.array([0, 0.001, 0.01, 0.05, 0.2, 1])
    fnr = np.array([1, 0.4, 0.2, 0.08, 0.02, 0])

    def test_trial_cases(self):
        for name, (scores, labels, _, min_dcf) in TRIAL_CASES.items():
            with self.subTest(name):
                fpr, fnr, _ = get_error_rates(scores, labels)
                self.assertAlmostEqual(compute_min_dcf(fpr, fnr), min_dcf)

    def test_p_target(self):
        # 0.99 makes accept-all the cheaper trivial system.
        for p_target, expected in {0.01: 0.499, 0.05: 0.39, 0.5: 0.13, 0.99: 1}.items():
            with self.subTest(p_target=p_target):
                actual = compute_min_dcf(self.fpr, self.fnr, p_target)
                self.assertAlmostEqual(actual, expected)

    def test_costs(self):
        # Weights 0.1 and 0.99: best at (0.01, 0.2), cost 0.0299 / 0.1.
        self.assertAlmostEqual(compute_min_dcf(self.fpr, self.fnr, c_miss=10), 0.299)
        # Scaling both costs changes nothing after normalization.
        self.assertAlmostEqual(compute_min_dcf(self.fpr, self.fnr, c_miss=5, c_fa=5), 0.499)


if __name__ == "__main__":
    unittest.main()
