"""Day 9 unit tests for FedLoRA-Fair weighting and LoRA combining.

Covers all 9 items from `docs/intern11/day5_weighting_and_combining.md` §5
plus `qffl_lora` and EMA smoothing checks. Runs with pure stdlib `unittest`.
"""

from __future__ import annotations

import random
import unittest
import warnings

from src.federation import (
    aggregate_adapters,
    combine_lora_ab,
    combine_lora_b_only,
    combine_lora_product_residual,
    compute_client_weights,
    compute_loss_weighted,
    qfedavg_step,
)
from src.federation.combining import frobenius_norm_diff, matmul_2d, max_abs_diff, true_weighted_delta_w, weighted_sum_tensors


def _rand_matrix(rng: random.Random, rows: int, cols: int, scale: float = 0.2):
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


class TestFederationWeighting(unittest.TestCase):
    def test_1_normalization_all_modes(self):
        losses = [0.18, 0.21, 0.34, 0.26, 0.42, 0.39]
        counts = [27, 44, 49, 14, 14, 11]

        for method, params in [
            ("fedavg_lora", {"scheme": "uniform"}),
            ("fedavg_lora", {"scheme": "size"}),
            ("ffa_lora", {}),
            ("qffl_lora", {"q": 2.0}),
            ("loss_weighted", {"scheme": "power", "gamma": 1.0, "w_max": 0.5}),
            ("loss_weighted", {"scheme": "softmax", "beta": 5.0, "w_max": 0.5}),
        ]:
            w, _ = compute_client_weights(method, num_sites=6, losses=losses, sample_counts=counts, weighting_params=params)
            self.assertEqual(len(w), 6)
            self.assertAlmostEqual(sum(w), 1.0, delta=1e-6)
            for wi in w:
                self.assertGreaterEqual(wi, 0.0)

    def test_2_gamma_zero_recovers_uniform(self):
        losses = [0.12, 0.45, 0.89, 0.05, 1.23, 0.33]
        w, _ = compute_loss_weighted(losses, scheme="power", gamma=0.0, w_max=0.5)
        for wi in w:
            self.assertAlmostEqual(wi, 1.0 / 6.0, delta=1e-6)

    def test_3_water_filling_cap_enforcement(self):
        extreme = [0.01, 0.01, 0.01, 0.01, 0.01, 10.0]
        w, _ = compute_loss_weighted(extreme, scheme="power", gamma=2.0, w_max=0.50)
        self.assertAlmostEqual(sum(w), 1.0, delta=1e-12)
        self.assertLessEqual(max(w), 0.50 + 1e-12)
        self.assertAlmostEqual(w[-1], 0.50, delta=1e-12)

    def test_4_edge_case_rejection_and_zero_fallback(self):
        for bad in ([0.1, float("nan"), 0.2], [0.1, float("inf"), 0.2], [0.1, -0.05, 0.2]):
            with self.assertRaises(ValueError):
                compute_loss_weighted(bad)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w, _ = compute_loss_weighted([0.0, 0.0, 0.0, 0.0])
            self.assertTrue(any(issubclass(c.category, RuntimeWarning) for c in caught))
            for wi in w:
                self.assertAlmostEqual(wi, 0.25, delta=1e-12)

    def test_ema_and_qfedavg_step(self):
        w, ema1 = compute_loss_weighted([0.2, 0.4], ema_lambda=0.5, prev_ema=[0.4, 0.2], w_max=0.8)
        self.assertAlmostEqual(ema1[0], 0.3, delta=1e-12)
        self.assertAlmostEqual(ema1[1], 0.3, delta=1e-12)
        self.assertAlmostEqual(w[0], 0.5, delta=1e-9)

        step = qfedavg_step([0.2, 0.8], [[0.1, -0.2], [0.3, 0.4]], q=2.0, lipschitz=1.0)
        self.assertEqual(len(step), 2)
        self.assertTrue(all(abs(x) < 10.0 for x in step))


class TestFederationCombining(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)
        self.weights = [0.10, 0.12, 0.18, 0.15, 0.25, 0.20]
        self.scaling = 1.0  # alpha=4, r=4 -> s=1.0
        self.a_list = [_rand_matrix(self.rng, 4, 8) for _ in range(6)]
        self.b_list = [_rand_matrix(self.rng, 12, 4) for _ in range(6)]
        self.w0 = _rand_matrix(self.rng, 12, 8)

    def test_5_b_only_zero_cross_term(self):
        a0 = self.a_list[0]
        _, _, dw_b_only = combine_lora_b_only(a0, self.b_list, self.weights, scaling=self.scaling)
        dw_true = true_weighted_delta_w([a0] * 6, self.b_list, self.weights, scaling=self.scaling)
        self.assertLess(max_abs_diff(dw_b_only, dw_true), 1e-6)

    def test_6_ab_nonzero_cross_term_matches_analytical_residual(self):
        a_bar, b_bar, dw_ab = combine_lora_ab(self.a_list, self.b_list, self.weights, scaling=self.scaling)
        dw_true = true_weighted_delta_w(self.a_list, self.b_list, self.weights, scaling=self.scaling)
        frob = frobenius_norm_diff(dw_true, dw_ab)
        self.assertGreater(frob, 1e-4)

        # Analytical E_cross = s * sum_k sum_{j != k} w_k w_j (B_k A_k - B_k A_j)
        e_cross = [[0.0] * 8 for _ in range(12)]
        for k in range(6):
            for j in range(6):
                if k == j:
                    continue
                bk_ak = matmul_2d(self.b_list[k], self.a_list[k])
                bk_aj = matmul_2d(self.b_list[k], self.a_list[j])
                term = weighted_sum_tensors([bk_ak, bk_aj], [1.0, -1.0])
                e_cross = weighted_sum_tensors([e_cross, term], [1.0, self.scaling * self.weights[k] * self.weights[j]])
        actual_diff = weighted_sum_tensors([dw_true, dw_ab], [1.0, -1.0])
        self.assertLess(max_abs_diff(actual_diff, e_cross), 1e-12)

    def test_7_product_residual_exactness(self):
        w0_next, a_bar, b_bar, _ = combine_lora_product_residual(
            self.w0, self.a_list, self.b_list, self.weights, scaling=self.scaling
        )
        dw_ab = weighted_sum_tensors([matmul_2d(b_bar, a_bar)], [self.scaling])
        effective = weighted_sum_tensors([w0_next, dw_ab], [1.0, 1.0])

        dw_true = true_weighted_delta_w(self.a_list, self.b_list, self.weights, scaling=self.scaling)
        expected = weighted_sum_tensors([self.w0, dw_true], [1.0, 1.0])
        self.assertLess(max_abs_diff(effective, expected), 1e-6)

    def test_8_determinism_identical_inputs(self):
        res1 = combine_lora_ab(self.a_list, self.b_list, self.weights, scaling=self.scaling)
        res2 = combine_lora_ab(self.a_list, self.b_list, self.weights, scaling=self.scaling)
        self.assertEqual(res1[0], res2[0])
        self.assertEqual(res1[1], res2[1])
        self.assertEqual(res1[2], res2[2])

    def test_9_non_lora_layers_identical_across_modes(self):
        client_lora = [
            {
                "blocks.11.attn.qkv.lora_A.default.weight": self.a_list[0] if i == 0 else self.a_list[i],
                "blocks.11.attn.qkv.lora_B.default.weight": self.b_list[i],
            }
            for i in range(6)
        ]
        client_dec = [{"mask_decoder.out.weight": _rand_matrix(self.rng, 4, 4)} for _ in range(6)]
        base = {"blocks.11.attn.qkv.weight": self.w0}

        out_ab = aggregate_adapters("ab", client_lora, self.weights, base_weights=base, client_non_lora_states=client_dec)
        out_b = aggregate_adapters("b_only", client_lora, self.weights, base_weights=base, client_non_lora_states=client_dec)
        out_prod = aggregate_adapters("product", client_lora, self.weights, base_weights=base, client_non_lora_states=client_dec)

        self.assertLess(max_abs_diff(out_ab["non_lora"]["mask_decoder.out.weight"], out_b["non_lora"]["mask_decoder.out.weight"]), 1e-12)
        self.assertLess(max_abs_diff(out_ab["non_lora"]["mask_decoder.out.weight"], out_prod["non_lora"]["mask_decoder.out.weight"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
