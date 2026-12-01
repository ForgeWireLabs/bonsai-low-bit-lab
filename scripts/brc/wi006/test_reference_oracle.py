"""Reference-only tests; these do NOT prove the Rust crate compiles or passes."""
import math
import unittest

from reference_oracle import evaluate, evaluate_sequence, independent_single_pass


class ReferenceOracleTests(unittest.TestCase):
    def test_k1_independent_oracle(self):
        self.assertEqual(evaluate((2., 1.), 1)[0], independent_single_pass((2., 1.)))

    def test_k2_known_exact(self):
        logits, outputs, states = evaluate((2., 1.), 2, .5)
        self.assertEqual(logits, (9., 3.))
        self.assertEqual(outputs, ((3., 3.), (6., 3.)))
        self.assertEqual(len(states), 2)

    def test_k3_known_exact(self):
        logits, outputs, _ = evaluate((2., 1.), 3, .5)
        self.assertEqual(logits, (10.5, 4.5))
        self.assertEqual(outputs[-1], (7.5, 4.5))

    def test_disabled_vs_active_zero_numerically_equal(self):
        self.assertEqual(evaluate((2., 1.), 3, None), evaluate((2., 1.), 3, 0.))

    def test_states_separate_across_passes(self):
        _, _, states = evaluate((2., 1.), 3, .5)
        self.assertEqual(len(set(states)), 3)

    def test_second_token_uses_own_previous_pass(self):
        _, _, states = evaluate((2., 1.), 2, .5)
        next_result, _, next_states = evaluate((1., 2.), 2, .5, states)
        self.assertTrue(all(math.isfinite(x) for x in next_result))
        self.assertNotEqual(next_states[0], next_states[1])

    def test_full_sequence_is_deterministic(self):
        xs = ((2., 1.), (1., 2.), (3., -1.))
        self.assertEqual(evaluate_sequence(xs, 3, .5), evaluate_sequence(xs, 3, .5))

    def test_replay_after_failed_candidate_uses_same_state(self):
        _, _, previous = evaluate((2., 1.), 2, .5)
        original = evaluate((1., 2.), 2, .5, previous)
        with self.assertRaises(ValueError):
            evaluate((math.nan, 2.), 2, .5, previous)
        self.assertEqual(original, evaluate((1., 2.), 2, .5, previous))

    def test_reject_missing_pass_history(self):
        with self.assertRaises(ValueError):
            evaluate((1., 2.), 2, .5, ((1., 2., 3., 4.),))

    def test_reject_non_finite_gate(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate((1., 2.), 2, bad)

    def test_reject_invalid_pass_count(self):
        for bad in (0, 4, -1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate((1., 2.), bad)

    def test_reject_invalid_token(self):
        with self.assertRaises(ValueError):
            evaluate((1., math.nan), 2)

    def test_no_side_effect_on_previous(self):
        previous = ((1., 2., 3., 4.), (5., 6., 7., 8.))
        _ = evaluate((1., 2.), 2, .5, previous)
        self.assertEqual(previous, ((1., 2., 3., 4.), (5., 6., 7., 8.)))


if __name__ == "__main__":
    unittest.main()
