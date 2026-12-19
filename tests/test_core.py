import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopdelta_lab.core import (allocations, choose_by_proxy,
                                equal_allocation, estimate_sens,
                                evaluate_methods, fit_scales,
                                greedy_by_proxy, independent_kl,
                                make_problem, oracle, quantize, spearman,
                                tables)


class TestQuantize(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.standard_normal((200, 16)) * np.exp(rng.standard_normal(16))
        self.lo, self.hi = fit_scales(self.x)

    def test_zero_bits_is_zeros(self):
        self.assertTrue(np.all(quantize(self.x, 0, self.lo, self.hi) == 0))

    def test_error_decreases_with_bits(self):
        errs = [np.mean((quantize(self.x, b, self.lo, self.hi) - self.x) ** 2)
                for b in (1, 2, 3, 4, 6)]
        self.assertTrue(all(a > b for a, b in zip(errs, errs[1:])))

    def test_reconstruction_inside_range(self):
        q = quantize(self.x, 2, self.lo, self.hi)
        self.assertTrue(np.all(q >= self.lo - 1e-9))
        self.assertTrue(np.all(q <= self.hi + 1e-9))

    def test_clipping_out_of_range(self):
        x2 = self.x * 5
        q = quantize(x2, 3, self.lo, self.hi)
        self.assertTrue(np.all(q <= self.hi + 1e-9))

    def test_tensor_granularity_worse_with_outliers(self):
        lo_t, hi_t = fit_scales(self.x, "tensor")
        e_chan = np.mean((quantize(self.x, 3, self.lo, self.hi) - self.x) ** 2)
        e_tens = np.mean((quantize(self.x, 3, lo_t, hi_t) - self.x) ** 2)
        self.assertGreater(e_tens, e_chan)


class TestAllocations(unittest.TestCase):
    def test_sum_and_cap(self):
        for a in allocations(10, 5, 6):
            self.assertEqual(sum(a), 10)
            self.assertTrue(all(0 <= b <= 6 for b in a))

    def test_count(self):
        # C(14,4) - 5*C(7,4) = 1001 - 175
        self.assertEqual(len(list(allocations(10, 5, 6))), 826)

    def test_equal_allocation(self):
        self.assertEqual(equal_allocation(10, 5), (2, 2, 2, 2, 2))
        self.assertEqual(sum(equal_allocation(11, 5)), 11)

    def test_spearman_extremes(self):
        a = np.arange(10.0)
        self.assertAlmostEqual(spearman(a, a), 1.0)
        self.assertAlmostEqual(spearman(a, a[::-1]), -1.0)


class TestProblem(unittest.TestCase):
    def test_deterministic_seed(self):
        p1, p2 = make_problem(seed=3), make_problem(seed=3)
        self.assertTrue(np.allclose(p1.X_eval[0], p2.X_eval[0]))

    def test_anchor_first_is_loop0(self):
        p = make_problem(seed=0, anchor_kind="first")
        self.assertTrue(np.allclose(p.anchor(p.X_cal), p.X_cal[0]))

    def test_anchor_mean(self):
        p = make_problem(seed=0)
        self.assertTrue(np.allclose(p.anchor(p.X_cal),
                                    np.mean(p.X_cal, axis=0)))

    def test_rel_error_decreases_in_residual_bits(self):
        cal = tables(make_problem(seed=0), "cal")
        for l in range(4):
            row = cal.rel[l, 3, :]
            self.assertTrue(all(a >= b for a, b in zip(row, row[1:])))

    def test_anchor_bits_help_at_zero_residual_bits(self):
        cal = tables(make_problem(seed=0), "cal")
        col = cal.rel[:, :, 0].mean(axis=0)
        self.assertTrue(all(a > b for a, b in zip(col, col[1:])))

    def test_high_bits_near_zero_kl(self):
        p = make_problem(seed=0)
        ev = tables(p, "eval")
        self.assertLess(ev.kl((6, 6, 6, 6, 6)), 1e-3)
        self.assertGreater(ev.kl((0, 0, 0, 0, 0)), 0.1)


class TestAllocators(unittest.TestCase):
    def setUp(self):
        self.p = make_problem(seed=0)
        self.r = evaluate_methods(self.p, 10)

    def test_all_allocations_respect_budget(self):
        for name, v in self.r.items():
            if name.startswith("_") or name == "independent":
                continue
            self.assertEqual(sum(v["alloc"]), 10, name)
        self.assertEqual(sum(self.r["independent"]["alloc"]), 10)

    def test_oracle_is_lower_bound(self):
        best = self.r["oracle_eval"]["kl"]
        for name, v in self.r.items():
            if not name.startswith("_"):
                self.assertGreaterEqual(v["kl"] + 1e-12, best, name)

    def test_loopdelta_beats_equal_and_unweighted(self):
        self.assertLess(self.r["loopdelta"]["kl"], self.r["equal"]["kl"])
        self.assertLess(self.r["loopdelta"]["kl"],
                        self.r["unweighted_rel"]["kl"])

    def test_anchor_codec_beats_independent(self):
        self.assertLess(self.r["loopdelta"]["kl"],
                        self.r["independent"]["kl"])

    def test_sens_estimate_recovers_order_and_scale(self):
        est = estimate_sens(self.p, n_tokens=256, draws=4)
        self.assertTrue(np.all(np.diff(est) < 0))
        self.assertTrue(np.allclose(est, self.p.sens, rtol=0.25))

    def test_zero_sensitivity_loop_gets_no_residual_bits(self):
        p = make_problem(seed=0, sens=(4.0, 2.0, 1.0, 0.0))
        a = choose_by_proxy(p, 10, p.sens, "rel")
        self.assertEqual(a[4], 0)

    def test_greedy_respects_budget(self):
        a = greedy_by_proxy(self.p, 10, self.p.sens, "rel")
        self.assertEqual(sum(a), 10)

    def test_oracle_cal_close_to_oracle_eval(self):
        self.assertLess(self.r["oracle_cal"]["kl"],
                        1.5 * self.r["oracle_eval"]["kl"])

    def test_independent_equal_bits(self):
        alloc, kl = independent_kl(self.p, 8, None)
        self.assertEqual(alloc, (2, 2, 2, 2))
        self.assertGreater(kl, 0)


if __name__ == "__main__":
    unittest.main()
